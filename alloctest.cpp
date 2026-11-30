// 16 GiB 級のデバイス確保と memcpy 書き込みを段階的に試す最小テスト
// build: icpx -fsycl alloctest.cpp -o alloctest
// run  : ./alloctest
#include <sycl/sycl.hpp>
#include <cstdio>
#include <vector>
#include <cstdlib>

int main() {
  sycl::queue q{sycl::gpu_selector_v};
  auto dev = q.get_device();
  auto info = dev.get_info<sycl::info::device::global_mem_size>();
  printf("device: %s\n", dev.get_info<sycl::info::device::name>().c_str());
  printf("global_mem_size: %.2f GiB\n", info / 1073741824.0);

  const size_t block = 1ull << 30;          // 1 GiB
  const int nmax = 20;
  std::vector<void*> ptrs;
  std::vector<char> host(block, 0x5a);      // 1 GiB host buffer

  for (int i = 0; i < nmax; ++i) {
    void* p = nullptr;
    try {
      p = sycl::aligned_alloc_device(4096, block, q);
    } catch (const std::exception& e) {
      printf("alloc #%d FAILED: %s\n", i + 1, e.what());
      break;
    }
    if (!p) { printf("alloc #%d returned null\n", i + 1); break; }
    ptrs.push_back(p);
    try {
      q.memcpy(p, host.data(), block).wait_and_throw();
    } catch (const std::exception& e) {
      printf("memcpy #%d FAILED: %s\n", i + 1, e.what());
      break;
    }
    printf("block #%d ok  (total %.1f GiB written)\n", i + 1, (i + 1) * 1.0);
    fflush(stdout);
  }
  for (void* p : ptrs) sycl::free(p, q);
  printf("done\n");
  return 0;
}
