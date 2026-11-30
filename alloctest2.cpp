// mmap したファイル領域からデバイスへコピーする経路の最小テスト
// build: icpx -fsycl alloctest2.cpp -o alloctest2
// run  : ./alloctest2 /data/models/model-s4.xfm
#include <sycl/sycl.hpp>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

int main(int argc, char** argv) {
  const char* path = argc > 1 ? argv[1] : "/data/models/model-s4.xfm";
  int fd = open(path, O_RDONLY);
  if (fd < 0) { perror("open"); return 1; }
  struct stat st{};
  fstat(fd, &st);
  printf("file: %s  %.2f GiB\n", path, st.st_size / 1073741824.0);

  void* map = mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
  if (map == MAP_FAILED) { perror("mmap"); return 1; }
  printf("mmap ok\n"); fflush(stdout);

  sycl::queue q{sycl::gpu_selector_v};
  printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());

  const size_t block = 1ull << 30;   // 1 GiB
  for (int i = 0; i < 8; ++i) {
    const char* src = static_cast<const char*>(map) + (size_t)i * block;
    void* dst = nullptr;
    try { dst = sycl::aligned_alloc_device(4096, block, q); }
    catch (const std::exception& e) { printf("alloc #%d FAILED: %s\n", i + 1, e.what()); break; }
    try { q.memcpy(dst, src, block).wait_and_throw(); }
    catch (const std::exception& e) { printf("memcpy(file->dev) #%d FAILED: %s\n", i + 1, e.what()); break; }
    printf("copy #%d from mmap ok\n", i + 1); fflush(stdout);
    sycl::free(dst, q);
  }
  printf("done\n");
  return 0;
}
