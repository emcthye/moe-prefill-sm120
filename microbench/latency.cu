// Load-to-use latency on sm_120 by pointer chase: one thread, each load's address is the previous load's value.
// Working sets from 8 KiB to 1 GiB; one pointer per 128-byte line, lines visited in one random cycle (Sattolo),
// so neither prefetch nor coalescing can hide latency. ld.global.ca may keep lines in L1; ld.global.cg stops at L2.
// A warm-up pass over the whole set runs inside the same kernel (L1 does not survive across launches). Sets over
// 256 MiB are not warmed (it would take seconds); L2 is flushed before each of their runs instead, otherwise the
// second run re-walks the lines the first one just pulled into L2.
#include <random>

#include "mb_common.cuh"

template <bool CA>
__device__ __forceinline__ unsigned long long ld_ptr(unsigned long long p) {
  unsigned long long v;
  if constexpr (CA) asm volatile("ld.global.ca.u64 %0, [%1];" : "=l"(v) : "l"(p));
  else asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(v) : "l"(p));
  return v;
}

template <bool CA>
__global__ void k_chase(unsigned long long start, long long warm, long long steps, unsigned long long* out) {
  unsigned long long p = start;
  for (long long s = 0; s < warm; ++s) p = ld_ptr<CA>(p);
  const long long c0 = clock64();
  const unsigned long long t0 = globaltimer_ns();
#pragma unroll 8
  for (long long s = 0; s < steps; ++s) p = ld_ptr<CA>(p);
  const long long c1 = clock64();
  const unsigned long long t1 = globaltimer_ns();
  out[0] = (unsigned long long)(c1 - c0);
  out[1] = t1 - t0;
  out[2] = p;
}

// line i holds the absolute address of line next[i]
__global__ void k_link(unsigned long long* base, const unsigned* next, size_t lines) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < lines; i += (size_t)gridDim.x * blockDim.x)
    base[i * 16] = (unsigned long long)(base + (size_t)next[i] * 16);
}

int main() {
  print_device_line("latency");
  const size_t MAXB = 1ull << 30;
  unsigned long long *buf, *out;
  unsigned* dnext;
  char* flush;
  const size_t FLUSH = 512ull << 20;  // 4x the L2
  CK(cudaMalloc(&flush, FLUSH));
  CK(cudaMalloc(&buf, MAXB));
  CK(cudaMalloc(&out, 3 * sizeof(unsigned long long)));
  CK(cudaMalloc(&dnext, (MAXB / 128) * sizeof(unsigned)));
  CK(cudaFuncSetAttribute(k_chase<true>, cudaFuncAttributePreferredSharedMemoryCarveout, 0));  // largest L1
  CK(cudaFuncSetAttribute(k_chase<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 0));
  std::mt19937_64 rng(12345);
  const long long KiB = 1024, MiB = 1024 * KiB;
  const long long sizes[] = {8 * KiB,   16 * KiB,  32 * KiB,  48 * KiB,  64 * KiB,  96 * KiB,  128 * KiB, 192 * KiB,
                             256 * KiB, 512 * KiB, 1 * MiB,   2 * MiB,   4 * MiB,   8 * MiB,   16 * MiB,  32 * MiB,
                             48 * MiB,  64 * MiB,  80 * MiB,  96 * MiB,  112 * MiB, 128 * MiB, 160 * MiB, 192 * MiB,
                             256 * MiB, 512 * MiB, 1024 * MiB};
  const long long steps = 200000;
  for (long long size : sizes) {
    const size_t lines = size / 128;
    std::vector<unsigned> next(lines);
    for (size_t i = 0; i < lines; ++i) next[i] = (unsigned)i;
    for (size_t i = lines - 1; i > 0; --i) {  // Sattolo: a single cycle through every line
      std::uniform_int_distribution<size_t> d(0, i - 1);
      std::swap(next[i], next[d(rng)]);
    }
    CK(cudaMemcpy(dnext, next.data(), lines * sizeof(unsigned), cudaMemcpyHostToDevice));
    k_link<<<1024, 256>>>(buf, dnext, lines);
    CK(cudaDeviceSynchronize());
    const long long warm = size <= 256 * MiB ? (long long)lines : 0;
    for (int ca = 1; ca >= 0; --ca) {
      unsigned long long h[3];
      if (warm == 0) {
        CK(cudaMemset(flush, ca, FLUSH));
        CK(cudaDeviceSynchronize());
      }
      if (ca) k_chase<true><<<1, 1>>>((unsigned long long)buf, warm, steps, out);
      else k_chase<false><<<1, 1>>>((unsigned long long)buf, warm, steps, out);
      CK(cudaGetLastError());
      CK(cudaMemcpy(h, out, sizeof h, cudaMemcpyDeviceToHost));
      std::printf(
          "{\"bench\":\"latency\",\"ld\":\"%s\",\"working_set_bytes\":%lld,\"steps\":%lld,\"warm\":%lld,"
          "\"cycles_per_load\":%.1f,\"ns_per_load\":%.1f}\n",
          ca ? "ld.global.ca" : "ld.global.cg", size, steps, warm, (double)h[0] / steps, (double)h[1] / steps);
      std::fflush(stdout);
    }
  }
  CK(cudaFree(buf));
  CK(cudaFree(out));
  CK(cudaFree(dnext));
  CK(cudaFree(flush));
  print_end_line("latency");
  return 0;
}
