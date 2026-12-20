// Shared-memory throughput on one sm_120 SM, in bytes per SM clock:
//   width   conflict-free 32-, 64- and 128-bit loads (each warp reads one contiguous run)
//   stride  32-bit loads where lane l reads word l*stride: the bank-conflict cost (32 banks x 4 bytes)
// One block on one SM, timed in SM cycles inside the kernel. Loads are ld.volatile.shared: the same addresses repeat
// every iteration, and plain ld.shared lets ptxas drop the repeats (it then reports ~500 B/clk, 4x the hardware).
#include "mb_common.cuh"

static const int WORDS = 8192;  // 32 KiB of shared memory

template <int VEC>  // bytes per load: 4, 8 or 16
__device__ __forceinline__ unsigned lds(unsigned addr) {
  unsigned a = 0, b = 0, c = 0, d = 0;
  if constexpr (VEC == 4) asm volatile("ld.volatile.shared.u32 %0, [%1];" : "=r"(a) : "r"(addr));
  else if constexpr (VEC == 8) asm volatile("ld.volatile.shared.v2.u32 {%0,%1}, [%2];" : "=r"(a), "=r"(b) : "r"(addr));
  else asm volatile("ld.volatile.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(addr));
  return a ^ b ^ c ^ d;
}

// word index of this thread's load: contiguous per warp when stride == 1 (in units of VEC), strided otherwise
template <int VEC>
__global__ void k_lds(int iters, int stride, unsigned long long* cycles, unsigned* sink) {
  __shared__ __align__(16) unsigned s[WORDS];
  for (int i = threadIdx.x; i < WORDS; i += blockDim.x) s[i] = i * 2654435761u;
  __syncthreads();
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int per = VEC / 4;  // words per load
  const unsigned base = (unsigned)__cvta_generic_to_shared(s);
  // 4 different addresses per thread so consecutive loads are independent
  unsigned addr[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int word = ((lane * stride + (warp * 4 + k) * 32) * per) & (WORDS - 1);
    addr[k] = base + word * 4;
  }
  unsigned acc = 0;
  __syncthreads();
  const long long c0 = clock64();
  for (int it = 0; it < iters; ++it) {
#pragma unroll
    for (int k = 0; k < 4; ++k) acc ^= lds<VEC>(addr[k]);
  }
  __syncthreads();
  const long long c1 = clock64();
  if (threadIdx.x == 0) *cycles = (unsigned long long)(c1 - c0);
  if (acc == 0x9E3779B9u) *sink = acc;
}

int main() {
  print_device_line("smem");
  unsigned long long* dcyc;
  unsigned* sink;
  CK(cudaMalloc(&dcyc, 8));
  CK(cudaMalloc(&sink, 4));
  const int iters = 4096;
  auto run = [&](auto kernel, int vec, int threads, int stride, const char* sweep) {
    kernel<<<1, threads>>>(iters, stride, dcyc, sink);  // warm
    kernel<<<1, threads>>>(iters, stride, dcyc, sink);
    CK(cudaGetLastError());
    unsigned long long cyc;
    CK(cudaMemcpy(&cyc, dcyc, 8, cudaMemcpyDeviceToHost));
    const double loads = (double)threads * iters * 4;  // per-thread loads
    const double warp_loads = loads / 32;
    std::printf(
        "{\"bench\":\"smem\",\"sweep\":\"%s\",\"vec_bytes\":%d,\"threads\":%d,\"stride_words\":%d,\"cycles\":%llu,"
        "\"bytes_per_clk_per_sm\":%.2f,\"cycles_per_warp_load\":%.3f}\n",
        sweep, vec, threads, stride, cyc, loads * vec / cyc, (double)cyc / warp_loads);
    std::fflush(stdout);
  };
  for (int threads : {256, 512, 1024}) {
    run(k_lds<4>, 4, threads, 1, "width");
    run(k_lds<8>, 8, threads, 1, "width");
    run(k_lds<16>, 16, threads, 1, "width");
  }
  for (int stride : {1, 2, 3, 4, 8, 16, 17, 32, 33}) run(k_lds<4>, 4, 1024, stride, "stride");
  CK(cudaFree(dcyc));
  CK(cudaFree(sink));
  print_end_line("smem");
  return 0;
}
