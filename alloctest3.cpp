// mmap 領域から「多数の小さなコピー」をデバイスへ行うテスト（XeFlash のロード手順の再現）
// build: icpx -fsycl alloctest3.cpp -o alloctest3
// run  : ./alloctest3 /data/models/model-s4.xfm [回数]
#include <sycl/sycl.hpp>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
#include <random>

int main(int argc, char** argv) {
  const char* path = argc > 1 ? argv[1] : "/data/models/model-s4.xfm";
  int iters = argc > 2 ? atoi(argv[2]) : 2000;

  int fd = open(path, O_RDONLY);
  if (fd < 0) { perror("open"); return 1; }
  struct stat st{};
  fstat(fd, &st);
  void* map = mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
  if (map == MAP_FAILED) { perror("mmap"); return 1; }
  printf("mmap ok: %.2f GiB, copies=%d\n", st.st_size / 1073741824.0, iters);
  fflush(stdout);

  sycl::queue q{sycl::gpu_selector_v};
  printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
  fflush(stdout);

  std::mt19937 rng(1234);
  std::uniform_int_distribution<size_t> sz(4096, 8ull << 20);
  std::uniform_int_distribution<size_t> off(0, (size_t)st.st_size - (32ull << 20));
  size_t total = 0;
  std::vector<void*> live;

  for (int i = 0; i < iters; ++i) {
    size_t bytes = sz(rng) & ~4095ull;
    size_t o = off(rng) & ~4095ull;
    const char* src = static_cast<const char*>(map) + o;
    void* dst = nullptr;
    try { dst = sycl::aligned_alloc_device(4096, bytes, q); }
    catch (const std::exception& e) { printf("#%d alloc FAILED: %s\n", i + 1, e.what()); break; }
    try { q.memcpy(dst, src, bytes).wait_and_throw(); }
    catch (const std::exception& e) {
      printf("#%d memcpy FAILED (bytes=%zu off=%zu): %s\n", i + 1, bytes, o, e.what());
      break;
    }
    total += bytes;
    // 一定数は解放せず保持して、累積確保も同時に試す
    if (live.size() < 64) live.push_back(dst); else sycl::free(dst, q);
    if ((i + 1) % 200 == 0) {
      printf("#%d ok  copied=%.2f GiB  live_buffers=%zu\n", i + 1, total / 1073741824.0, live.size());
      fflush(stdout);
    }
  }
  for (void* p : live) sycl::free(p, q);
  printf("done: total copied %.2f GiB over %d copies\n", total / 1073741824.0, iters);
  return 0;
}
