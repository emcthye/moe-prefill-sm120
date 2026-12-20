// Dead-hidden-unit premise of the decode MoE: when only a share p of an expert's 384 B second-matrix rows must be
// read (the rows of hidden units that are non-zero after the activation), does the card deliver those rows at the
// streaming DRAM rate, i.e. does the read time fall in proportion to the bytes skipped?
// (rowgather.cu covers uniform random rows held in L2; this is the decode pattern: every row is read once, cold from
// DRAM, the live rows of an expert are ascending with gaps, and the experts hit are scattered over the layer.)
//
// Buffer = one layer's second matrix, 512 experts x 4,096 rows x 384 B (805 MB). 128 experts are "hit" (seeded
// choice); each of their rows is live with probability p (seeded), kept in ascending order. Kernel: persistent, a warp
// takes U consecutive list entries per pass; lanes 0..23 each load 16 B of a row with ld.global.cg (U rows in flight
// per warp). Before every timed launch a read-only pass over a separate 512 MiB buffer empties L2.
// Output: one JSON line per (p, U): GB/s of row bytes delivered, the share of the 1,537 GB/s streaming peak, and the
// time against reading all rows (p = 1) with the same kernel.
// Usage: sparserows
#include <random>
#include "mb_common.cuh"

constexpr int ROWB = 384, ROWS = 4096, EXPERTS = 512, HIT = 128;

__global__ void k_flush(const unsigned long long* __restrict__ b, size_t n, unsigned* sink) {
  unsigned long long acc = 0;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) acc ^= b[i];
  if (acc == 0x9e3779b97f4a7c15ull) sink[0] = 1;
}

template <int U>
__global__ void k_sparserows(const char* __restrict__ buf, const unsigned* __restrict__ idx, size_t nidx,
                             unsigned* sink) {
  const int lane = threadIdx.x & 31;
  const size_t warp = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const size_t nwarps = ((size_t)gridDim.x * blockDim.x) >> 5;
  unsigned acc = 0;
  for (size_t base = warp * (size_t)U; base < nidx; base += nwarps * (size_t)U) {
    uint4 v[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const size_t j = base + u;
      v[u] = make_uint4(0, 0, 0, 0);
      if (j < nidx && lane < ROWB / 16) {
        const unsigned r = __ldg(idx + j);
        asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v[u].x), "=r"(v[u].y), "=r"(v[u].z), "=r"(v[u].w)
                     : "l"(buf + (size_t)r * ROWB + (size_t)lane * 16));
      }
    }
#pragma unroll
    for (int u = 0; u < U; ++u) acc ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
  }
  if (acc == 0x9e3779b9u) sink[0] = acc;
}

template <int U>
double run(const char* buf, const unsigned* d_idx, size_t nidx, const unsigned long long* fl, size_t nfl,
           unsigned* sink, int sms, int* bps_out) {
  const int block = 256;
  int bps, regs;
  kernel_fit(k_sparserows<U>, block, 0, &bps, &regs);
  *bps_out = bps;
  cudaEvent_t a, b;
  CK(cudaEventCreate(&a));
  CK(cudaEventCreate(&b));
  std::vector<float> t(11);
  for (int i = -2; i < (int)t.size(); ++i) {
    k_flush<<<sms * 4, 256>>>(fl, nfl, sink);
    CK(cudaEventRecord(a));
    k_sparserows<U><<<sms * bps, block>>>(buf, d_idx, nidx, sink);
    CK(cudaEventRecord(b));
    CK(cudaEventSynchronize(b));
    float ms;
    CK(cudaEventElapsedTime(&ms, a, b));
    if (i >= 0) t[i] = ms;
  }
  CK(cudaGetLastError());
  std::sort(t.begin(), t.end());
  return t[t.size() / 2];
}

int main() {
  print_device_line("sparserows");
  const int sms = num_sms();
  const size_t bytes = (size_t)EXPERTS * ROWS * ROWB;
  char* buf;
  CK(cudaMalloc(&buf, bytes));
  CK(cudaMemset(buf, 1, bytes));
  const size_t nfl = (512ull << 20) / 8;
  unsigned long long* fl;
  CK(cudaMalloc(&fl, nfl * 8));
  CK(cudaMemset(fl, 2, nfl * 8));
  unsigned *sink, *d_idx;
  CK(cudaMalloc(&sink, 4));
  CK(cudaMalloc(&d_idx, (size_t)HIT * ROWS * 4));
  std::mt19937_64 g(20261218);
  std::vector<int> ex(EXPERTS);
  for (int i = 0; i < EXPERTS; ++i) ex[i] = i;
  std::shuffle(ex.begin(), ex.end(), g);
  std::sort(ex.begin(), ex.begin() + HIT);
  const double ps[] = {1.0, 0.50, 0.36, 0.29, 0.15};
  double full_ms[3] = {0, 0, 0};
  for (double p : ps) {
    std::vector<unsigned> h;
    std::bernoulli_distribution live(p);
    for (int e = 0; e < HIT; ++e)
      for (int r = 0; r < ROWS; ++r)
        if (p >= 1.0 || live(g)) h.push_back((unsigned)(ex[e] * ROWS + r));
    CK(cudaMemcpy(d_idx, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
    const double mb = (double)h.size() * ROWB / 1e6;
    int k = 0;
    auto line = [&](int U, double ms, int bps) {
      if (p >= 1.0) full_ms[k] = ms;
      std::printf("{\"bench\":\"sparserows\",\"live_share\":%.2f,\"rows\":%zu,\"row_mb\":%.1f,\"rows_in_flight_per_warp\":%d,"
                  "\"blocks_per_sm\":%d,\"us\":%.1f,\"gbps\":%.1f,\"pct_of_stream_peak\":%.1f,\"time_vs_all_rows\":%.3f}\n",
                  p, h.size(), mb, U, bps, ms * 1e3, mb / ms, mb / ms / 1537.0 * 100, ms / full_ms[k]);
      std::fflush(stdout);
      ++k;
    };
    int bps;
    { double ms = run<2>(buf, d_idx, h.size(), fl, nfl, sink, sms, &bps); line(2, ms, bps); }
    { double ms = run<4>(buf, d_idx, h.size(), fl, nfl, sink, sms, &bps); line(4, ms, bps); }
    { double ms = run<8>(buf, d_idx, h.size(), fl, nfl, sink, sms, &bps); line(8, ms, bps); }
  }
  print_end_line("sparserows");
  return 0;
}
