// Read-only L2 flush: after the 32 MiB memset, read a second 32 MiB buffer so L2 holds clean lines only (a memset leaves
// ~2.25 MB of dirty lines whose write-back would land inside the next measured kernel). kbench drops "ruby_flush" kernels.
#include <cuda_runtime.h>
__global__ void ruby_flush_read(const int4* p, size_t n, int* sink) {
    int4 acc = {0, 0, 0, 0};
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const int4 v = __ldcg(p + i); acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w;
    }
    if ((acc.x ^ acc.y ^ acc.z ^ acc.w) == 0x7f3a9b1c) *sink = 1;
}
void ruby_flush_read_launch(const void* p, size_t bytes, int* sink) {
    ruby_flush_read<<<28 * 8, 256>>>((const int4*) p, bytes / 16, sink);
}
