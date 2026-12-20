// Sparse attention premise: how fast can the card read scattered rows (one row = one token's K or K+V for one KV
// head) when the rows sit in L2, and how does that fall as the working set grows past the 128 MiB L2?
// The streaming L2 figure (l2.cu, ~7 TB/s) assumes long contiguous runs; a sparse attention kernel instead loads
// 512 B (K only) or 1024 B (K+V) rows picked by index. This sets the read ceiling of its roofline.
//
// Kernel: persistent, one warp walks its share of a random row-index list; each lane loads 16 B of a row with
// ld.global.cg (L1 bypassed, as a kernel that never re-reads a row on the same SM would see) and U rows are in
// flight per warp. Rows are uniform random over the working set, seeded; one untimed warm-up launch fills L2.
// Output: one JSON line per (row bytes, working set, U): GB/s of row bytes delivered.
// Usage: rowgather            (full sweep)
#include <random>
#include "mb_common.cuh"

template <int ROWB, int U>
__global__ void k_rowgather(const char* __restrict__ buf, const unsigned* __restrict__ idx, size_t nidx,
                            unsigned* sink) {
  constexpr int LPR = ROWB / 16;                     // 16 B lanes per row
  constexpr int RPW = LPR >= 32 ? 1 : 32 / LPR;      // rows per warp-instruction when a row is < 512 B
  constexpr int CHUNKS = LPR > 32 ? LPR / 32 : 1;    // 16 B loads per lane per row when a row is > 512 B
  const int lane = threadIdx.x & 31;
  const size_t warp = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const size_t nwarps = ((size_t)gridDim.x * blockDim.x) >> 5;
  const int sub = LPR >= 32 ? 0 : lane / LPR;        // which row of the group this lane serves
  const int col = LPR >= 32 ? lane : lane % LPR;
  unsigned acc = 0;
  for (size_t base = warp * (size_t)(U * RPW); base < nidx; base += nwarps * (size_t)(U * RPW)) {
    uint4 v[U][CHUNKS];
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const size_t j = base + (size_t)u * RPW + sub;
      const unsigned r = j < nidx ? __ldg(idx + j) : 0u;
#pragma unroll
      for (int c = 0; c < CHUNKS; ++c) {
        v[u][c] = make_uint4(0, 0, 0, 0);
        if (j < nidx)
          asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                       : "=r"(v[u][c].x), "=r"(v[u][c].y), "=r"(v[u][c].z), "=r"(v[u][c].w)
                       : "l"(buf + (size_t)r * ROWB + (size_t)(c * 32 + col) * 16));
      }
    }
#pragma unroll
    for (int u = 0; u < U; ++u)
#pragma unroll
      for (int c = 0; c < CHUNKS; ++c) acc ^= v[u][c].x ^ v[u][c].y ^ v[u][c].z ^ v[u][c].w;
  }
  if (acc == 0x9e3779b9u) sink[0] = acc;
}

template <int ROWB, int U>
void run(const char* buf, unsigned* d_idx, std::vector<unsigned>& h_idx, size_t ws, unsigned* sink, int sms) {
  const size_t rows = ws / ROWB;
  const size_t nidx = h_idx.size();
  std::mt19937_64 g(1234 + ROWB + ws);
  std::uniform_int_distribution<unsigned> d(0, (unsigned)(rows - 1));
  for (auto& x : h_idx) x = d(g);
  CK(cudaMemcpy(d_idx, h_idx.data(), nidx * 4, cudaMemcpyHostToDevice));
  const int block = 256;
  int bps, regs;
  kernel_fit(k_rowgather<ROWB, U>, block, 0, &bps, &regs);
  auto launch = [&] { k_rowgather<ROWB, U><<<sms * bps, block>>>(buf, d_idx, nidx, sink); };
  launch();  // warm L2 with this working set
  const double ms = median_ms(launch, 9, 1);
  const double bytes = (double)nidx * ROWB;
  std::printf("{\"bench\":\"rowgather\",\"row_bytes\":%d,\"working_set_mib\":%.0f,\"rows_in_flight_per_warp\":%d,"
              "\"blocks_per_sm\":%d,\"regs\":%d,\"ms\":%.4f,\"gbps\":%.1f}\n",
              ROWB, ws / 1048576.0, U, bps, regs, ms, bytes / ms / 1e6);
  std::fflush(stdout);
}

int main() {
  print_device_line("rowgather");
  const int sms = num_sms();
  const size_t max_ws = 512ull << 20;
  char* buf;
  CK(cudaMalloc(&buf, max_ws));
  CK(cudaMemset(buf, 1, max_ws));
  unsigned* sink;
  CK(cudaMalloc(&sink, 4));
  const size_t traffic = 2ull << 30;  // 2 GiB of row bytes per launch
  const size_t sets_mib[] = {16, 32, 64, 96, 112, 128, 160, 192, 256, 512};
  for (size_t mib : sets_mib) {
    const size_t ws = mib << 20;
    unsigned* d;
    CK(cudaMalloc(&d, traffic / 256 * 4));
    { std::vector<unsigned> h(traffic / 512);  run<512, 4>(buf, d, h, ws, sink, sms); run<512, 8>(buf, d, h, ws, sink, sms); }
    { std::vector<unsigned> h(traffic / 256);  run<256, 8>(buf, d, h, ws, sink, sms); }
    { std::vector<unsigned> h(traffic / 1024); run<1024, 4>(buf, d, h, ws, sink, sms); }
    { std::vector<unsigned> h(traffic / 2048); run<2048, 2>(buf, d, h, ws, sink, sms); }
    CK(cudaFree(d));
  }
  print_end_line("rowgather");
  return 0;
}
