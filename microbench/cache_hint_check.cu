// Which L2 cache-hint (createpolicy) load forms run on sm_120? One tiny kernel per form, each copying 16 bytes per
// thread with an L2::evict_first policy, then checking the data. A form either runs and copies correctly, or the
// launch fails (the error string is printed). Run each form in its own process: a faulting launch kills the context.
// Usage: cache_hint_check <form>   form = cpasync | cpasync_srcsize | ldg | bulk | cpasync_nohint
// Built and run by microbench/sm120_checks.sh.
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>

__device__ __forceinline__ uint64_t evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}

template <int FORM>
__global__ void k(const uint4* __restrict__ src, uint4* dst) {
  __shared__ __align__(128) uint4 buf[128];
  __shared__ __align__(8) uint64_t bar;
  const int t = threadIdx.x;
  const unsigned s = (unsigned)__cvta_generic_to_shared(&buf[t]);
  const uint64_t pol = evict_first();
  if (FORM == 0) {
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" ::"r"(s), "l"(src + t), "l"(pol));
    asm volatile("cp.async.wait_all;" ::: "memory");
  } else if (FORM == 1) {
    uint4 v;
    asm volatile("ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(src + t), "l"(pol));
    buf[t] = v;
  } else if (FORM == 2) {
    const unsigned mb = (unsigned)__cvta_generic_to_shared(&bar);
    if (t == 0) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(mb));
      asm volatile("fence.proxy.async.shared::cta;");
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 2048;" ::"r"(mb));
      asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], 2048, [%2], %3;"
                   ::"r"((unsigned)__cvta_generic_to_shared(buf)), "l"(src), "r"(mb), "l"(pol) : "memory");
      asm volatile("{ .reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0; @!p bra W; }" ::"r"(mb)
                   : "memory");
    }
  } else if (FORM == 4) {  // with the src-size operand (zero-fill form), as a GEMM's predicated row loads use it
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;" ::"r"(s), "l"(src + t),
                 "r"(t < 1000 ? 16 : 0), "l"(pol));
    asm volatile("cp.async.wait_all;" ::: "memory");
  } else {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(s), "l"(src + t));
    asm volatile("cp.async.wait_all;" ::: "memory");
  }
  __syncthreads();
  dst[t] = buf[t];
}

int main(int argc, char** argv) {
  const char* form = argc > 1 ? argv[1] : "cpasync";
  uint4 h[128], o[128];
  for (int i = 0; i < 128; ++i) h[i] = make_uint4(i, i + 1, i + 2, i + 3);
  uint4 *src, *dst;
  cudaMalloc(&src, sizeof h);
  cudaMalloc(&dst, sizeof h);
  cudaMemcpy(src, h, sizeof h, cudaMemcpyHostToDevice);
  cudaMemset(dst, 0, sizeof h);
  if (!strcmp(form, "cpasync")) k<0><<<1, 128>>>(src, dst);
  else if (!strcmp(form, "ldg")) k<1><<<1, 128>>>(src, dst);
  else if (!strcmp(form, "bulk")) k<2><<<1, 128>>>(src, dst);
  else if (!strcmp(form, "cpasync_srcsize")) k<4><<<1, 128>>>(src, dst);
  else k<3><<<1, 128>>>(src, dst);
  cudaError_t e = cudaDeviceSynchronize();
  int ok = 0;
  if (e == cudaSuccess) {
    cudaMemcpy(o, dst, sizeof o, cudaMemcpyDeviceToHost);
    for (int i = 0; i < 128; ++i) ok += !memcmp(&o[i], &h[i], 16);
  }
  printf("{\"bench\":\"cache_hint\",\"form\":\"%s\",\"launch\":\"%s\",\"vectors_ok\":%d}\n", form, cudaGetErrorString(e), ok);
  return e != cudaSuccess || ok != 128;
}
