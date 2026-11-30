//! xfsrv: XeFlash 用の薄い OpenAI 互換サーバ（upstream 非改変・別クレート）
//!
//! 対応: GET /v1/models, POST /v1/chat/completions (stream 可), GET /healthz
//! 生成は greedy 固定（temperature/top_p は無視）。--mtp K (0..=15) で投機デコード。

use std::env;
use std::io::Read;
use std::path::PathBuf;
use std::sync::mpsc::{channel, Receiver};
use std::time::{SystemTime, UNIX_EPOCH};

use tiny_http::{Header, Request, Response, Server};
use tokenizers::Tokenizer;
use xeflash_core::Result;
use xeflash_model::Container;
use xeflash_runtime::engine::Engine;
use xeflash_runtime::Device;

const DEFAULT_SYSTEM: &str = "You are a helpful assistant.";

struct Cfg {
    model: PathBuf,
    tokenizer: PathBuf,
    ctx: usize,
    mtp: usize,
    port: u16,
    api_key: Option<String>,
    model_name: String,
}

fn opt(args: &[String], flag: &str) -> Option<String> {
    args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).cloned()
}

fn now_ts() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

fn main() -> Result<()> {
    let args: Vec<String> = env::args().skip(1).collect();
    let cfg = Cfg {
        model: PathBuf::from(opt(&args, "--model").unwrap_or_else(|| "/data/models/model-s4.xfm".into())),
        tokenizer: PathBuf::from(
            opt(&args, "--tokenizer").unwrap_or_else(|| "/data/models/Qwen3.8-27B/tokenizer.json".into()),
        ),
        ctx: opt(&args, "--ctx").and_then(|v| v.parse().ok()).unwrap_or(8192),
        mtp: opt(&args, "--mtp").and_then(|v| v.parse().ok()).unwrap_or(6).min(15),
        port: opt(&args, "--port").and_then(|v| v.parse().ok()).unwrap_or(8096),
        api_key: opt(&args, "--api-key").or_else(|| env::var("XF_API_KEY").ok()),
        model_name: opt(&args, "--model-name").unwrap_or_else(|| "xeflash-qwen3.8-27b".into()),
    };

    let dev = Device::open()?;
    let xfm = Container::open(&cfg.model)?;
    let mut engine = Engine::load_with_mtp(&dev, &xfm, None, cfg.ctx)?;
    let has_mtp = engine.has_mtp();
    let tk = Tokenizer::from_file(&cfg.tokenizer)
        .map_err(|e| xeflash_core::Error::Invalid(format!("tokenizer: {e}")))?;

    // 停止は <|im_end|> のみ。<|endoftext|> は通常語彙と衝突しうるため使わない。
    let mut stops: Vec<u32> = Vec::new();
    if let Some(id) = tk.token_to_id("<|im_end|>") {
        stops.push(id);
    }

    for id in &stops {
        eprintln!(
            "stop id {id} -> {:?}",
            tk.id_to_token(*id).unwrap_or_else(|| "<unknown>".into())
        );
    }
    eprintln!(
        "xfsrv: model={} ctx={} mtp={}{} model_name={} port={} stops={:?} auth={}",
        cfg.model.display(),
        cfg.ctx,
        cfg.mtp,
        if has_mtp { "" } else { " (MTP 無し→通常デコード)" },
        cfg.model_name,
        cfg.port,
        stops,
        if cfg.api_key.is_some() { "on" } else { "off" }
    );

    let server = Server::http(("0.0.0.0", cfg.port))
        .map_err(|e| xeflash_core::Error::Invalid(format!("listen: {e}")))?;
    let k = if has_mtp { cfg.mtp } else { 0 };

    for req in server.incoming_requests() {
        handle(req, &dev, &mut engine, &tk, &cfg, &stops, k);
    }
    Ok(())
}

fn authorized(req: &Request, cfg: &Cfg) -> bool {
    match &cfg.api_key {
        None => true,
        Some(key) => req
            .headers()
            .iter()
            .find(|h| h.field.equiv("Authorization"))
            .map(|h| h.value.as_str().trim() == format!("Bearer {key}"))
            .unwrap_or(false),
    }
}

fn json_header() -> Header {
    Header::from_bytes(&b"Content-Type"[..], &b"application/json"[..]).unwrap()
}

fn sse_header() -> Header {
    Header::from_bytes(&b"Content-Type"[..], &b"text/event-stream"[..]).unwrap()
}

fn handle(mut req: Request, dev: &Device, e: &mut Engine, tk: &Tokenizer, cfg: &Cfg, stops: &[u32], k: usize) {
    let t_req = std::time::Instant::now();
    let url = req.url().to_string();
    let path = url.split('?').next().unwrap_or("").to_string();

    if path == "/healthz" {
        let body = format!("{{\"status\":\"ok\",\"model\":\"{}\",\"mtp\":{k}}}", cfg.model_name);
        let _ = req.respond(Response::from_string(body).with_header(json_header()));
        return;
    }
    if !authorized(&req, cfg) {
        let _ = req.respond(
            Response::from_string("{\"error\":{\"message\":\"unauthorized\",\"type\":\"auth\"}}")
                .with_header(json_header())
                .with_status_code(401),
        );
        return;
    }
    if path == "/v1/models" {
        let body = format!(
            "{{\"object\":\"list\",\"data\":[{{\"id\":\"{}\",\"object\":\"model\",\"owned_by\":\"xeflash\"}}]}}",
            cfg.model_name
        );
        let _ = req.respond(Response::from_string(body).with_header(json_header()));
        return;
    }
    if path != "/v1/chat/completions" {
        let _ = req.respond(
            Response::from_string("{\"error\":{\"message\":\"not found\",\"type\":\"invalid_request_error\"}}")
                .with_header(json_header())
                .with_status_code(404),
        );
        return;
    }

    let mut body = String::new();
    {
        let r = req.as_reader();
        if r.read_to_string(&mut body).is_err() {
            let _ = req.respond(Response::from_string("{\"error\":{\"message\":\"bad body\"}}").with_status_code(400));
            return;
        }
    }
    let v: serde_json::Value = match serde_json::from_str(&body) {
        Ok(v) => v,
        Err(err) => {
            let msg = format!("{{\"error\":{{\"message\":\"bad json: {}\"}}}}", err.to_string().replace('"', "'"));
            let _ = req.respond(Response::from_string(msg).with_header(json_header()).with_status_code(400));
            return;
        }
    };

    let stream = v.get("stream").and_then(|s| s.as_bool()).unwrap_or(false);
    let max_tokens = v
        .get("max_tokens")
        .or_else(|| v.get("max_completion_tokens"))
        .and_then(|m| m.as_u64())
        .unwrap_or(512) as usize;
    let think = v
        .get("enable_thinking")
        .and_then(|b| b.as_bool())
        .or_else(|| {
            v.get("chat_template_kwargs")
                .and_then(|k| k.get("enable_thinking"))
                .and_then(|b| b.as_bool())
        })
        .unwrap_or(false);
    let tools: Vec<String> = v
        .get("tools")
        .and_then(|t| t.as_array())
        .map(|a| a.iter().map(|t| t.to_string()).collect())
        .unwrap_or_default();
    let prompt_text = build_prompt(&v, think, &tools);
    if std::env::var("XF_DEBUG_PROMPT").is_ok() {
        let tail: String = prompt_text
            .chars()
            .rev()
            .take(800)
            .collect::<String>()
            .chars()
            .rev()
            .collect();
        eprintln!("PROMPT_TAIL>>>\n{tail}\n<<<PROMPT_TAIL");
    }
    let enc = match tk.encode(prompt_text.as_str(), false) {
        Ok(e) => e,
        Err(err) => {
            let msg = format!("{{\"error\":{{\"message\":\"tokenize: {}\"}}}}", err.to_string().replace('"', "'"));
            let _ = req.respond(Response::from_string(msg).with_header(json_header()).with_status_code(500));
            return;
        }
    };
    let ids: Vec<u32> = enc.get_ids().to_vec();
    if ids.is_empty() {
        let _ = req.respond(
            Response::from_string("{\"error\":{\"message\":\"empty prompt\"}}")
                .with_header(json_header())
                .with_status_code(400),
        );
        return;
    }
    let room = cfg.ctx.saturating_sub(ids.len());
    let n_new = max_tokens.min(room).max(1);

    let id = format!("chatcmpl-{}", now_ts());
    let created = now_ts();

    if stream {
        let mut headers = vec![sse_header()];
        headers.push(Header::from_bytes(&b"Cache-Control"[..], &b"no-cache"[..]).unwrap());
        let (tx, rx) = channel::<Vec<u8>>();
        // 書き込み役だけをスレッドへ（Engine は本スレッドに残す）
        let writer = std::thread::spawn(move || {
            let reader = ChannelReader { rx, buf: Vec::new(), pos: 0 };
            let resp = Response::new(200.into(), headers, reader, None, None);
            let _ = req.respond(resp);
        });

        let head = format!(
            "data: {{\"id\":\"{id}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"content\":\"\"}},\"finish_reason\":null}}]}}\n\n",
            cfg.model_name
        );
        let _ = tx.send(head.into_bytes());

        let mut gen_out: Vec<u32> = Vec::new();
        let mut prev_text = String::new();
        let mut tool_mode = false;
        let mut tool_text = String::new();
        let name = cfg.model_name.clone();
        let res = generate(dev, e, &ids, n_new, k, stops, |tok| {
            gen_out.push(tok);
            let text = tk.decode(&gen_out, true).unwrap_or_default();
            if !tool_mode && text.contains("<tool_call>") {
                tool_mode = true;
            }
            if tool_mode {
                tool_text = text;
                return !tool_text.contains("</tool_call>");
            }
            if text.len() > prev_text.len() {
                let mut cut = prev_text.len().min(text.len());
                while cut > 0 && !text.is_char_boundary(cut) {
                    cut -= 1;
                }
                let delta = text[cut..].to_string();
                prev_text = text;
                let chunk = format!(
                    "data: {{\"id\":\"{id}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{name}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":{}}},\"finish_reason\":null}}]}}\n\n",
                    serde_json::to_string(&delta).unwrap_or_else(|_| "\"\"".into())
                );
                let _ = tx.send(chunk.into_bytes());
            }
            true
        });
        let finish = match res {
            Ok(stopped) => {
                if tool_mode {
                    let (_, calls) = parse_tool_calls(&tool_text);
                    if !calls.is_empty() {
                        let chunk = format!(
                            "data: {{\"id\":\"{id}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{name}\",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":{}}},\"finish_reason\":null}}]}}\n\n",
                            tool_calls_json(&calls)
                        );
                        let _ = tx.send(chunk.into_bytes());
                    }
                    "tool_calls"
                } else if stopped {
                    "stop"
                } else {
                    "length"
                }
            }
            Err(err) => {
                let msg = format!(
                    "data: {{\"error\":{{\"message\":\"generate: {}\"}}}}\n\n",
                    err.to_string().replace('"', "'")
                );
                let _ = tx.send(msg.into_bytes());
                "error"
            }
        };
        let tail = format!(
            "data: {{\"id\":\"{id}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{finish}\"}}]}}\n\ndata: [DONE]\n\n",
            cfg.model_name
        );
        let _ = tx.send(tail.into_bytes());
        drop(tx);
        let _ = writer.join();
        eprintln!(
            "req: stream={stream} prompt={} gen={} total={:.1}s",
            ids.len(),
            gen_out.len(),
            t_req.elapsed().as_secs_f64()
        );
        return;
    }

    let mut out: Vec<u32> = Vec::new();
    let mut acc = String::new();
    let gen_res = generate(dev, e, &ids, n_new, k, stops, |tok| {
        out.push(tok);
        acc = tk.decode(&out, true).unwrap_or_default();
        !acc.contains("</tool_call>")
    });
    let (text, finish) = match gen_res {
        Ok(stopped) => {
            let mut t = acc.clone();
            let head = t.trim_start().to_string();
            if let Some(r) = head.strip_prefix("<") {
                if let Some(r2) = r.strip_prefix("/think>") {
                    t = r2.trim_start_matches(['\n', '\u{200b}']).to_string();
                }
            }
            (t, if stopped { "stop" } else { "length" })
        }
        Err(err) => {
            let msg = format!("{{\"error\":{{\"message\":\"generate: {}\"}}}}", err.to_string().replace('"', "'"));
            let _ = req.respond(Response::from_string(msg).with_header(json_header()).with_status_code(500));
            return;
        }
    };

    let (content_text, calls) = parse_tool_calls(&text);
    let (message_json, finish) = if calls.is_empty() {
        (
            format!(
                "{{\"role\":\"assistant\",\"content\":{}}}",
                serde_json::to_string(&text).unwrap_or_else(|_| "\"\"".into())
            ),
            finish,
        )
    } else {
        let content = if content_text.trim().is_empty() {
            "null".to_string()
        } else {
            serde_json::to_string(&content_text).unwrap_or_else(|_| "null".into())
        };
        (
            format!(
                "{{\"role\":\"assistant\",\"content\":{content},\"tool_calls\":{}}}",
                tool_calls_json(&calls)
            ),
            "tool_calls",
        )
    };
    let payload = format!(
        "{{\"id\":\"{id}\",\"object\":\"chat.completion\",\"created\":{created},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"message\":{message_json},\"finish_reason\":\"{finish}\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}",
        cfg.model_name,
        ids.len(),
        out.len(),
        ids.len() + out.len()
    );
    eprintln!(
        "req: stream={stream} prompt={} gen={} total={:.1}s",
        ids.len(),
        out.len(),
        t_req.elapsed().as_secs_f64()
    );
    let _ = req.respond(Response::from_string(payload).with_header(json_header()));
}

/// ChatML で messages を連結する（content が配列の場合は text 要素を結合）。
fn tools_block(tools: &[String]) -> String {
    let mut s = String::new();
    s.push_str("# Tools\n\nYou have access to the following functions:\n\n<tools>\n");
    for t in tools {
        s.push_str(t);
        s.push('\n');
    }
    s.push_str("</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>");
    s
}

fn msg_text(m: &serde_json::Value) -> String {
    match m.get("content") {
        Some(serde_json::Value::String(t)) => t.clone(),
        Some(serde_json::Value::Array(parts)) => parts
            .iter()
            .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
            .collect::<Vec<_>>()
            .join(""),
        _ => String::new(),
    }
}

/// Qwen の chat template（tools 版 ChatML）でプロンプトを組む。
fn build_prompt(v: &serde_json::Value, think: bool, tools: &[String]) -> String {
    let msgs = v.get("messages").and_then(|m| m.as_array());
    let mut system_text = String::new();
    let mut has_system = false;
    if let Some(msgs) = msgs {
        for m in msgs {
            if m.get("role").and_then(|r| r.as_str()) == Some("system") {
                system_text = msg_text(m);
                has_system = true;
                break;
            }
        }
    }
    let sys = if has_system && !system_text.trim().is_empty() {
        system_text.trim().to_string()
    } else {
        DEFAULT_SYSTEM.to_string()
    };

    let mut s = String::new();
    s.push_str("<|im_start|>system\n");
    if tools.is_empty() {
        s.push_str(&sys);
    } else {
        s.push_str(&tools_block(tools));
        s.push_str("\n\n");
        s.push_str(&sys);
    }
    s.push_str("<|im_end|>\n");

    if let Some(msgs) = msgs {
        for m in msgs {
            let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("user");
            if role == "system" {
                continue;
            }
            let content = msg_text(m);
            if role == "tool" {
                s.push_str("<|im_start|>user\n<tool_response>\n");
                s.push_str(&content);
                s.push_str("\n</tool_response><|im_end|>\n");
            } else if role == "assistant" {
                s.push_str("<|im_start|>assistant\n");
                if !content.trim().is_empty() {
                    s.push_str(&content);
                }
                if let Some(tcs) = m.get("tool_calls").and_then(|t| t.as_array()) {
                    for tc in tcs {
                        let f = tc.get("function").unwrap_or(tc);
                        let name = f.get("name").and_then(|n| n.as_str()).unwrap_or("");
                        s.push_str("<tool_call>\n<function=");
                        s.push_str(name);
                        s.push_str(">\n");
                        let av: serde_json::Value = match f.get("arguments") {
                            Some(serde_json::Value::String(t)) => {
                                serde_json::from_str(t).unwrap_or(serde_json::json!({}))
                            }
                            Some(o) => o.clone(),
                            None => serde_json::json!({}),
                        };
                        if let Some(map) = av.as_object() {
                            for (k, val) in map {
                                let vs = match val {
                                    serde_json::Value::String(x) => x.clone(),
                                    o => o.to_string(),
                                };
                                s.push_str("<parameter=");
                                s.push_str(k);
                                s.push_str(">\n");
                                s.push_str(&vs);
                                s.push_str("\n</parameter>\n");
                            }
                        }
                        s.push_str("</function>\n</tool_call>\n");
                    }
                }
                s.push_str("<|im_end|>\n");
            } else {
                s.push_str("<|im_start|>");
                s.push_str(role);
                s.push_str("\n");
                s.push_str(&content);
                s.push_str("<|im_end|>\n");
            }
        }
    }
    s.push_str("<|im_start|>assistant\n");
    if !think {
        s.push_str("<");
        s.push_str("think>\n\n<");
        s.push_str("/think>\n\n");
    }
    s
}

struct ToolCall {
    name: String,
    args: Vec<(String, serde_json::Value)>,
}

/// 出力から <tool_call> ブロックを取り出し、(本文, 呼び出し) を返す。
fn parse_tool_calls(text: &str) -> (String, Vec<ToolCall>) {
    let open = "<tool_call>";
    let close = "</tool_call>";
    let mut calls: Vec<ToolCall> = Vec::new();
    let mut cut = text.len();
    let mut rest = text;
    let mut consumed = 0usize;
    while let Some(i) = rest.find(open) {
        let abs = consumed + i;
        if cut == text.len() {
            cut = abs;
        }
        let after = &rest[i + open.len()..];
        let Some(j) = after.find(close) else { break };
        let body = &after[..j];
        if let Some(k) = body.find("<function=") {
            let nb = &body[k + 10..];
            if let Some(e) = nb.find('>') {
                let name = nb[..e].trim().to_string();
                let mut args: Vec<(String, serde_json::Value)> = Vec::new();
                let mut p = &nb[e + 1..];
                while let Some(pi) = p.find("<parameter=") {
                    let pn = &p[pi + 11..];
                    let Some(gt) = pn.find('>') else { break };
                    let key = pn[..gt].trim().to_string();
                    let vt = &pn[gt + 1..];
                    let Some(endp) = vt.find("</parameter>") else { break };
                    let raw = vt[..endp].trim();
                    let val = serde_json::from_str::<serde_json::Value>(raw)
                        .unwrap_or_else(|_| serde_json::Value::String(raw.to_string()));
                    args.push((key, val));
                    p = &vt[endp + 12..];
                }
                calls.push(ToolCall { name, args });
            }
        }
        consumed = abs + open.len() + j + close.len();
        rest = &after[j + close.len()..];
    }
    (text[..cut.min(text.len())].to_string(), calls)
}

/// 呼び出しを OpenAI 形式の tool_calls JSON 配列へ。
fn tool_calls_json(calls: &[ToolCall]) -> String {
    let parts: Vec<String> = calls
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let mut m = serde_json::Map::new();
            for (k, v) in &c.args {
                m.insert(k.clone(), v.clone());
            }
            let args = serde_json::to_string(&serde_json::Value::Object(m)).unwrap_or_else(|_| "{}".into());
            format!(
                "{{\"id\":\"call_{i}\",\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":{}}}}}",
                serde_json::to_string(&c.name).unwrap_or_else(|_| "\"\"".into()),
                serde_json::to_string(&args).unwrap_or_else(|_| "\"{}\"".into())
            )
        })
        .collect();
    format!("[{}]", parts.join(","))
}

/// greedy（k>0 なら MTP 投機）で n_new トークン生成し、確定したトークンを on_tok に渡す。
fn generate(
    dev: &Device,
    e: &mut Engine,
    prompt: &[u32],
    n_new: usize,
    k: usize,
    stops: &[u32],
    mut on_tok: impl FnMut(u32) -> bool,
) -> Result<bool> {
    // prefill のチャンク幅（環境変数 XF_PREFILL_CHUNK で 1..=64）
    let pchunk: usize = std::env::var("XF_PREFILL_CHUNK")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(16)
        .clamp(1, 64);
    e.reset()?;
    if k > 0 {
        e.mtp_pass(&prompt[..1], 0, None, None)?;
    }
    let mut next = 0u32;
    let mut fill: Vec<u32> = Vec::new();
    let nchunks = prompt.len().div_ceil(pchunk);
    for (ci, c) in prompt.chunks(pchunk).enumerate() {
        next = e.forward(c, None)?.last().unwrap().0;
        e.commit(c.len())?;
        let start = ci * pchunk;
        fill = (0..c.len()).map(|i| *prompt.get(start + i + 1).unwrap_or(&next)).collect();
        if k > 0 && ci + 1 < nchunks {
            e.spec_draft(&fill, next, 1, None)?;
        }
    }
    dev.wait()?;

    let mut emitted = 0usize;
    let mut stopped = false;
    while emitted < n_new {
        let (drafts, g) = if k > 0 {
            e.spec_cycle(&fill, next, k)?
        } else {
            let g = e.forward(&[next], None)?;
            (vec![next], g)
        };
        let mut n = 1usize;
        while n < drafts.len() && g[n - 1].0 == drafts[n] {
            n += 1;
        }
        e.commit(n)?;
        for i in 0..n {
            let tok = drafts[i];
            if stops.contains(&tok) {
                eprintln!("stop: token id {tok} at {emitted}");
                stopped = true;
                break;
            }
            if !on_tok(tok) {
                eprintln!("stop: client/reasoning boundary at {emitted}");
                stopped = true;
                break;
            }
            emitted += 1;
            if emitted >= n_new {
                break;
            }
        }
        if stopped {
            break;
        }
        next = g[n - 1].0;
        fill = (0..n).map(|i| if i + 1 < n { drafts[i + 1] } else { next }).collect();
    }
    dev.wait()?;
    Ok(stopped)
}

/// mpsc を Read として見せる（tiny_http のストリーミング応答用）
struct ChannelReader {
    rx: Receiver<Vec<u8>>,
    buf: Vec<u8>,
    pos: usize,
}

impl Read for ChannelReader {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        if self.pos >= self.buf.len() {
            match self.rx.recv() {
                Ok(chunk) => {
                    self.buf = chunk;
                    self.pos = 0;
                }
                Err(_) => return Ok(0),
            }
        }
        let n = (self.buf.len() - self.pos).min(out.len());
        out[..n].copy_from_slice(&self.buf[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
}
