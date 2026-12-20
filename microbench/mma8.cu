// FP8 and block-scaled tensor-core throughput on sm_120a (for reference; this project is BF16).
//   e4m3       mma.sync m16n8k32 e4m3 x e4m3 -> f32 (the indexer's FP8 logits)
//   f8f6f4     mma.sync m16n8k32 kind::f8f6f4 e4m3 x e2m1 -> f32 (FP4 weights, FP8 activations, no scales)
//   mx_e4m3    kind::mxf8f6f4 block_scale ue8m0, e4m3 x e4m3 (MXFP8 x MXFP8)
//   mx_e2m1    kind::mxf8f6f4 block_scale ue8m0, e4m3 x e2m1 (MXFP8 activations x MXFP4 weights: W4A8)
// latency: one warp, dependent chain. throughput: all SMs, warps per SM x independent accumulators.
#include "mb_common.cuh"

enum { E4M3 = 0, F8F6F4 = 1, MX_E4M3 = 2, MX_E2M1 = 3 };
static const char* kind_name(int k) {
  return k == E4M3 ? "e4m3.f32" : k == F8F6F4 ? "f8f6f4.e4m3xe2m1.f32" : k == MX_E4M3 ? "mxf8f6f4.e4m3xe4m3.f32" : "mxf8f6f4.e4m3xe2m1.f32";
}

template <int KIND>
__device__ __forceinline__ void mma(float (&d)[4], const unsigned (&a)[4], const unsigned (&b)[2], unsigned sa, unsigned sb) {
  if constexpr (KIND == E4M3)
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
  else if constexpr (KIND == F8F6F4)
    asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::f8f6f4.f32.e4m3.e2m1.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
  else if constexpr (KIND == MX_E4M3)
    asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sa), "r"(sb));
  else
    asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sa), "r"(sb));
}

template <int KIND, int ILP>
__global__ void k_mma(int iters, float* out, unsigned long long* cycles) {
  unsigned a[4], b[2];
#pragma unroll
  for (int i = 0; i < 4; ++i) a[i] = 0x30303030u ^ ((threadIdx.x & 7) << (i * 8));  // small finite e4m3
  b[0] = 0x30303030u;
  b[1] = 0x22222222u;  // finite in both e4m3 and e2m1 containers
  const unsigned sa = 0x7F7F7F7Fu, sb = 0x7F7F7F7Fu;  // ue8m0 127 = scale 1.0
  float d[ILP][4] = {};
  const long long c0 = clock64();
  for (int it = 0; it < iters; ++it) {
#pragma unroll
    for (int k = 0; k < ILP; ++k) mma<KIND>(d[k], a, b, sa, sb);
  }
  const long long c1 = clock64();
  float s = 0;
#pragma unroll
  for (int k = 0; k < ILP; ++k) s += d[k][0] + d[k][1] + d[k][2] + d[k][3];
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
static K pick(int kind, int ilp) {
  return kind == E4M3 ? mma_k<E4M3>(ilp) : kind == F8F6F4 ? mma_k<F8F6F4>(ilp) : kind == MX_E4M3 ? mma_k<MX_E4M3>(ilp) : mma_k<MX_E2M1>(ilp);
}

int main() {
  print_device_line("mma8");
  const int sms = num_sms();
  float* out;
  unsigned long long* dcyc;
  CK(cudaMalloc(&out, (size_t)sms * 8 * 1024 * sizeof(float)));
  CK(cudaMalloc(&dcyc, 8));
  const double mma_flops = 2.0 * 16 * 8 * 32;
  for (int kind : {E4M3, F8F6F4, MX_E4M3, MX_E2M1}) {
    const int iters = 1 << 14;
    K k = pick(kind, 1);
    k<<<1, 32>>>(iters, out, dcyc);
    k<<<1, 32>>>(iters, out, dcyc);
    CK(cudaGetLastError());
    unsigned long long cyc;
    CK(cudaMemcpy(&cyc, dcyc, 8, cudaMemcpyDeviceToHost));
    std::printf("{\"bench\":\"mma8\",\"sweep\":\"latency\",\"kind\":\"%s\",\"cycles_per_mma\":%.2f}\n", kind_name(kind), (double)cyc / iters);
  }
  for (int kind : {E4M3, F8F6F4, MX_E4M3, MX_E2M1})
    for (int warps : {4, 8, 16, 32})
      for (int ilp : {1, 2, 4, 8}) {
        const int iters = 1 << 14, threads = warps * 32;
        K k = pick(kind, ilp);
        double ms = median_ms([&] { k<<<sms, threads>>>(iters, out, dcyc); }, 7, 1);
        const double flops = (double)sms * warps * iters * ilp * mma_flops;
        std::printf("{\"bench\":\"mma8\",\"sweep\":\"throughput\",\"kind\":\"%s\",\"warps_per_sm\":%d,\"ilp\":%d,\"ms\":%.4f,\"tflops\":%.1f}\n",
                    kind_name(kind), warps, ilp, ms, flops / (ms * 1e-3) / 1e12);
        std::fflush(stdout);
      }
  CK(cudaFree(out));
  CK(cudaFree(dcyc));
  print_end_line("mma8");
  return 0;
}
