// Tensor-core and FP32 throughput on sm_120 with the instructions a BF16 decode kernel can use.
//   latency     one warp, a chain of dependent mma.sync m16n8k16: cycles per instruction
//   throughput  all SMs, warps per SM x independent accumulators per warp: dense TFLOP/s
// Kinds: bf16 x bf16 -> f32, f16 x f16 -> f32, f16 x f16 -> f16. Also FFMA (FP32 CUDA cores) for comparison.
#include "mb_common.cuh"

enum { BF16_F32 = 0, F16_F32 = 1, F16_F16 = 2 };
static const char* kind_name(int k) { return k == BF16_F32 ? "bf16.f32" : k == F16_F32 ? "f16.f32" : "f16.f16"; }

template <int KIND>
__device__ __forceinline__ void mma(float (&d)[4], const unsigned (&a)[4], const unsigned (&b)[2]) {
  if constexpr (KIND == BF16_F32)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
  else if constexpr (KIND == F16_F32)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
  else {
    unsigned* h = reinterpret_cast<unsigned*>(d);  // f16 accumulator uses 2 registers
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                 : "+r"(h[0]), "+r"(h[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
  }
}

template <int KIND, int ILP>
__global__ void k_mma(int iters, float* out, unsigned long long* cycles) {
  unsigned a[4], b[2];
#pragma unroll
  for (int i = 0; i < 4; ++i) a[i] = 0x3C003C00u ^ (threadIdx.x << i);  // small finite values
  b[0] = 0x3C003C00u;
  b[1] = 0x3800B800u;
  float d[ILP][4] = {};
  const long long c0 = clock64();
  for (int it = 0; it < iters; ++it) {
#pragma unroll
    for (int k = 0; k < ILP; ++k) mma<KIND>(d[k], a, b);
  }
  const long long c1 = clock64();
  float s = 0;
#pragma unroll
  for (int k = 0; k < ILP; ++k) s += d[k][0] + d[k][1] + d[k][2] + d[k][3];
  out[blockIdx.x * blockDim.x + threadIdx.x] = s;
  if (blockIdx.x == 0 && threadIdx.x == 0) *cycles = (unsigned long long)(c1 - c0);
}

template <int ILP>
__global__ void k_ffma(int iters, float* out, unsigned long long* cycles) {
  float x[ILP];
#pragma unroll
  for (int k = 0; k < ILP; ++k) x[k] = threadIdx.x * 1e-3f + k;
  const float m = 0.999f, c = 1e-3f;
  const long long c0 = clock64();
  for (int it = 0; it < iters; ++it) {
#pragma unroll
    for (int k = 0; k < ILP; ++k) asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(x[k]) : "f"(m), "f"(c));
  }
  const long long c1 = clock64();
  float s = 0;
#pragma unroll
  for (int k = 0; k < ILP; ++k) s += x[k];
  out[blockIdx.x * blockDim.x + threadIdx.x] = s;
  if (blockIdx.x == 0 && threadIdx.x == 0) *cycles = (unsigned long long)(c1 - c0);
}

using K = void (*)(int, float*, unsigned long long*);
template <int KIND>
static K mma_k(int ilp) {
  switch (ilp) {
    case 1: return k_mma<KIND, 1>;
    case 2: return k_mma<KIND, 2>;
    case 4: return k_mma<KIND, 4>;
    case 8: return k_mma<KIND, 8>;
  }
  return nullptr;
}
static K pick_mma(int kind, int ilp) {
  return kind == BF16_F32 ? mma_k<BF16_F32>(ilp) : kind == F16_F32 ? mma_k<F16_F32>(ilp) : mma_k<F16_F16>(ilp);
}
static K pick_ffma(int ilp) {
  switch (ilp) {
    case 1: return k_ffma<1>;
    case 2: return k_ffma<2>;
    case 4: return k_ffma<4>;
    case 8: return k_ffma<8>;
  }
  return nullptr;
}

int main() {
  print_device_line("mma");
  const int sms = num_sms();
  float* out;
  unsigned long long* dcyc;
  CK(cudaMalloc(&out, (size_t)sms * 8 * 1024 * sizeof(float)));
  CK(cudaMalloc(&dcyc, 8));
  const double mma_flops = 2.0 * 16 * 8 * 16;

  // latency: one warp, dependent chain
  for (int kind : {BF16_F32, F16_F32, F16_F16}) {
    const int iters = 1 << 14;
    K k = pick_mma(kind, 1);
    k<<<1, 32>>>(iters, out, dcyc);
    k<<<1, 32>>>(iters, out, dcyc);
    CK(cudaGetLastError());
    unsigned long long cyc;
    CK(cudaMemcpy(&cyc, dcyc, 8, cudaMemcpyDeviceToHost));
    std::printf("{\"bench\":\"mma\",\"sweep\":\"latency\",\"kind\":\"%s\",\"cycles_per_mma\":%.2f}\n", kind_name(kind),
                (double)cyc / iters);
  }
  // throughput
  for (int kind : {BF16_F32, F16_F32, F16_F16})
    for (int warps : {4, 8, 16, 32})
      for (int ilp : {1, 2, 4, 8}) {
        const int iters = 1 << 14, threads = warps * 32;
        K k = pick_mma(kind, ilp);
        double ms = median_ms([&] { k<<<sms, threads>>>(iters, out, dcyc); }, 7, 1);
        const double flops = (double)sms * warps * iters * ilp * mma_flops;
        std::printf(
            "{\"bench\":\"mma\",\"sweep\":\"throughput\",\"kind\":\"%s\",\"warps_per_sm\":%d,\"ilp\":%d,\"ms\":%.4f,"
            "\"tflops\":%.1f}\n",
            kind_name(kind), warps, ilp, ms, flops / (ms * 1e-3) / 1e12);
        std::fflush(stdout);
      }
  for (int warps : {8, 16, 32, 48})
    for (int ilp : {1, 2, 4, 8}) {
      const int iters = 1 << 16, threads = warps * 32;
      K k = pick_ffma(ilp);
      int occ, regs;
      kernel_fit(k, threads, 0, &occ, &regs);
      if (occ == 0) continue;
      double ms = median_ms([&] { k<<<sms, threads>>>(iters, out, dcyc); }, 7, 1);
      const double flops = 2.0 * sms * threads * (double)iters * ilp;
      std::printf(
          "{\"bench\":\"mma\",\"sweep\":\"ffma\",\"kind\":\"ffma.f32\",\"warps_per_sm\":%d,\"ilp\":%d,\"ms\":%.4f,"
          "\"tflops\":%.1f}\n",
          warps, ilp, ms, flops / (ms * 1e-3) / 1e12);
      std::fflush(stdout);
    }
  CK(cudaFree(out));
  CK(cudaFree(dcyc));
  print_end_line("mma");
  return 0;
}
