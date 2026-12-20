// L2 bandwidth against working set on sm_120: every SM re-reads a buffer of S bytes many times with
// ld.global.cg (L1 bypassed), after one untimed warm-up launch. While S fits in L2 the rate is L2 bandwidth;
// past the L2 size it falls toward DRAM bandwidth. The knee shows how much of the 128 MiB is usable.
#include "mb_common.cuh"

// Each thread takes U vectors per step (stride = all threads) with out-of-range lanes predicated off, so every
// load is .cg and keeps U in flight even when the buffer is smaller than U x all threads.
template <int U>
__global__ void k_reread(const char* __restrict__ buf, size_t n, int passes, unsigned* sink) {
  const size_t T = (size_t)gridDim.x * blockDim.x;
  unsigned acc = 0;
  for (int pass = 0; pass < passes; ++pass) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)U * T) {
      uint4 v[U];
#pragma unroll
      for (int u = 0; u < U; ++u) {
        v[u] = make_uint4(0, 0, 0, 0);
        const size_t j = i + (size_t)u * T;
        if (j < n)
          asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                       : "=r"(v[u].x), "=r"(v[u].y), "=r"(v[u].z), "=r"(v[u].w)
                       : "l"(buf + j * 16));
      }
#pragma unroll
      for (int u = 0; u < U; ++u) acc ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
    }
  }
  if (acc == 0x9E3779B9u) *sink = acc;
}

int main() {
  print_device_line("l2");
  const int sms = num_sms();
  const double mhz = measured_sm_mhz();
  const size_t MiB = 1ull << 20, MAXB = 512 * MiB;
  char* buf;
  unsigned* sink;
  CK(cudaMalloc(&buf, MAXB));
  CK(cudaMalloc(&sink, 4));
  CK(cudaMemset(buf, 1, MAXB));
  struct C { int block, bpsm, u; };
  for (C c : {C{512, 3, 4}, C{256, 6, 8}}) {
    auto k = c.u == 4 ? k_reread<4> : k_reread<8>;
    for (size_t mib : {8, 16, 24, 32, 48, 64, 80, 96, 104, 112, 120, 128, 144, 160, 192, 256, 512}) {
      const size_t S = mib * MiB, n = S / 16;
      const int passes = (int)std::max<size_t>(1, (4096 * MiB) / S);
      const int grid = c.bpsm * sms;
      double ms = median_ms([&] { k<<<grid, c.block>>>(buf, n, passes, sink); }, 9, 1);
      const double bytes = (double)S * passes;
      std::printf(
          "{\"bench\":\"l2\",\"block\":%d,\"blocks_per_sm\":%d,\"u\":%d,\"working_set_bytes\":%zu,\"passes\":%d,"
          "\"bytes\":%.0f,\"ms\":%.4f,\"gbps\":%.1f,\"bytes_per_clk_per_sm\":%.2f}\n",
          c.block, c.bpsm, c.u, S, passes, bytes, ms, bytes / (ms * 1e-3) / 1e9,
          bytes / (ms * 1e-3) / (mhz * 1e6) / sms);
      std::fflush(stdout);
    }
  }
  CK(cudaFree(buf));
  CK(cudaFree(sink));
  print_end_line("l2");
  return 0;
}
