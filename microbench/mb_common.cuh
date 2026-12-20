// Shared helpers for the sm_120 microbenchmarks.
// Every binary prints JSON lines on stdout: a "device" line first, one line per measurement, an "end" line last.
#pragma once
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(x)                                                                                        \
  do {                                                                                               \
    cudaError_t e_ = (x);                                                                            \
    if (e_ != cudaSuccess) {                                                                         \
      std::fprintf(stderr, "%s:%d %s -> %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));      \
      std::exit(1);                                                                                  \
    }                                                                                                \
  } while (0)

// Median time in ms of launch(): `warm` untimed calls, then `reps` calls each timed by its own event pair.
template <class F>
double median_ms(F&& launch, int reps = 15, int warm = 2) {
  cudaEvent_t a, b;
  CK(cudaEventCreate(&a));
  CK(cudaEventCreate(&b));
  for (int i = 0; i < warm; ++i) launch();
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());
  std::vector<float> t(reps);
  for (int i = 0; i < reps; ++i) {
    CK(cudaEventRecord(a));
    launch();
    CK(cudaEventRecord(b));
    CK(cudaEventSynchronize(b));
    CK(cudaEventElapsedTime(&t[i], a, b));
  }
  CK(cudaGetLastError());
  CK(cudaEventDestroy(a));
  CK(cudaEventDestroy(b));
  std::sort(t.begin(), t.end());
  return reps % 2 ? t[reps / 2] : 0.5 * (t[reps / 2 - 1] + t[reps / 2]);
}

__device__ __forceinline__ unsigned long long globaltimer_ns() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

// One thread spins for spin_ns of global time and counts SM cycles meanwhile.
__global__ void mb_clock_probe(unsigned long long* out, unsigned long long spin_ns) {
  const long long c0 = clock64();
  const unsigned long long t0 = globaltimer_ns();
  unsigned long long t1;
  do {
    t1 = globaltimer_ns();
  } while (t1 - t0 < spin_ns);
  const long long c1 = clock64();
  out[0] = (unsigned long long)(c1 - c0);
  out[1] = t1 - t0;
}

// SM clock in MHz as the device itself counts it (cycles per global nanosecond), not what the driver reports.
inline double measured_sm_mhz() {
  unsigned long long* d;
  unsigned long long h[2];
  CK(cudaMalloc(&d, sizeof h));
  mb_clock_probe<<<1, 1>>>(d, 20000000ull);
  CK(cudaGetLastError());
  CK(cudaMemcpy(h, d, sizeof h, cudaMemcpyDeviceToHost));
  CK(cudaFree(d));
  return (double)h[0] / (double)h[1] * 1e3;
}

inline int dev_attr(cudaDeviceAttr a) {
  int dev, v;
  CK(cudaGetDevice(&dev));
  CK(cudaDeviceGetAttribute(&v, a, dev));
  return v;
}

inline int num_sms() { return dev_attr(cudaDevAttrMultiProcessorCount); }

inline void print_device_line(const char* bench) {
  int dev, drv, rt;
  CK(cudaGetDevice(&dev));
  cudaDeviceProp p;
  CK(cudaGetDeviceProperties(&p, dev));
  CK(cudaDriverGetVersion(&drv));
  CK(cudaRuntimeGetVersion(&rt));
  std::printf(
      "{\"bench\":\"%s\",\"kind\":\"device\",\"name\":\"%s\",\"cc\":\"%d.%d\",\"sms\":%d,\"l2_bytes\":%d,"
      "\"smem_per_sm\":%d,\"smem_per_block_optin\":%d,\"regs_per_sm\":%d,\"bus_bits\":%d,\"driver\":%d,"
      "\"runtime\":%d,\"sm_mhz_measured\":%.1f}\n",
      bench, p.name, p.major, p.minor, num_sms(), dev_attr(cudaDevAttrL2CacheSize),
      dev_attr(cudaDevAttrMaxSharedMemoryPerMultiprocessor), dev_attr(cudaDevAttrMaxSharedMemoryPerBlockOptin),
      dev_attr(cudaDevAttrMaxRegistersPerMultiprocessor), dev_attr(cudaDevAttrGlobalMemoryBusWidth), drv, rt,
      measured_sm_mhz());
  std::fflush(stdout);
}

inline void print_end_line(const char* bench) {
  std::printf("{\"bench\":\"%s\",\"kind\":\"end\",\"sm_mhz_measured\":%.1f}\n", bench, measured_sm_mhz());
  std::fflush(stdout);
}

// Resident blocks per SM and registers per thread for a kernel at a given block size and dynamic smem.
template <class K>
inline void kernel_fit(K kernel, int block, size_t dsmem, int* blocks_per_sm, int* regs) {
  cudaFuncAttributes fa;
  CK(cudaFuncGetAttributes(&fa, kernel));
  *regs = fa.numRegs;
  if (block > fa.maxThreadsPerBlock) {
    *blocks_per_sm = 0;
    return;
  }
  CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(blocks_per_sm, kernel, block, dsmem));
}
