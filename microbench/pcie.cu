// Host -> device bandwidth over PCIe on this host (the floor for any kernel that reads KV rows from host memory).
// vLLM's HiSparse KV gather in config P reads 2048-byte KV rows (2 KV heads x 256 x bf16 x K and V) that miss the
// GPU hot buffer from a pinned host pool, and writes them compact into device memory. Sweeps:
//   memcpy   cudaMemcpyAsync H2D of one contiguous block (the copy engine; reference ceiling)
//   stream   a kernel reads a contiguous pinned buffer through its mapped pointer (zero-copy) and writes device
//   gather   a kernel reads N random rows of R bytes from an 8 GiB pinned buffer (zero-copy) and writes them compact
//            into device memory; rows per warp in flight and blocks per SM swept, one warp per row
//   gather_grid  the same gather of 2048-byte rows at the HiSparse gather kernel's own launch shape: 512 threads per
//            block and a fixed grid of 64 blocks (decode, one per request slot) or 30 blocks (as seen in the prefill
//            phase), against 188 and 376 blocks; does that grid size alone cap the bandwidth?
// Output: JSON lines (see mb_common.cuh).
#include "mb_common.cuh"

#include <cstring>
#include <random>

static const size_t HOST_BYTES = 8ull << 30;  // 8 GiB pinned: far larger than the GPU L2, so no row is cached
static const size_t MOVE_BYTES = 1ull << 30;  // bytes moved per measurement

// Each warp copies rows rows_per_warp at a time: all their 16-byte loads are issued before any store.
template <int RPW>
__global__ void gather_rows(const uint4* __restrict__ host, uint4* __restrict__ dst, const long long* __restrict__ idx,
                            long long nrows, int row_vec) {
  const int lane = threadIdx.x & 31;
  const long long warp = (blockIdx.x * (long long)blockDim.x + threadIdx.x) >> 5;
  const long long nwarps = ((long long)gridDim.x * blockDim.x) >> 5;
  for (long long r0 = warp * RPW; r0 < nrows; r0 += nwarps * RPW) {
    for (int v0 = 0; v0 < row_vec; v0 += 32 * 4) {  // up to 4 loads per lane per row in flight
      uint4 buf[RPW][4];
#pragma unroll
      for (int r = 0; r < RPW; ++r)
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const int v = v0 + u * 32 + lane;
          if (r0 + r < nrows && v < row_vec) buf[r][u] = host[idx[r0 + r] * row_vec + v];
        }
#pragma unroll
      for (int r = 0; r < RPW; ++r)
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const int v = v0 + u * 32 + lane;
          if (r0 + r < nrows && v < row_vec) dst[(r0 + r) * row_vec + v] = buf[r][u];
        }
    }
  }
}

__global__ void stream_read(const uint4* __restrict__ host, uint4* __restrict__ dst, long long n) {
  const long long stride = (long long)gridDim.x * blockDim.x;
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n; i += 4 * stride) {
    uint4 a[4];
#pragma unroll
    for (int u = 0; u < 4; ++u)
      if (i + u * stride < n) a[u] = host[i + u * stride];
#pragma unroll
    for (int u = 0; u < 4; ++u)
      if (i + u * stride < n) dst[i + u * stride] = a[u];
  }
}

int main() {
  print_device_line("pcie");
  const int sms = num_sms();
  char *hbuf, *hdev, *dbuf;
  CK(cudaHostAlloc(&hbuf, HOST_BYTES, cudaHostAllocMapped | cudaHostAllocPortable));
  std::memset(hbuf, 1, HOST_BYTES);
  CK(cudaHostGetDevicePointer((void**)&hdev, hbuf, 0));
  CK(cudaMalloc(&dbuf, MOVE_BYTES));

  auto emit = [&](const char* sweep, int row_bytes, int rpw, int block, int bpsm, double bytes, double ms, int grid = 0) {
    std::printf("{\"bench\":\"pcie\",\"sweep\":\"%s\",\"row_bytes\":%d,\"rows_per_warp\":%d,\"block\":%d,"
                "\"blocks_per_sm\":%d,\"grid\":%d,\"bytes\":%.0f,\"ms\":%.4f,\"gbps\":%.2f}\n",
                sweep, row_bytes, rpw, block, bpsm, grid, bytes, ms, bytes / (ms * 1e-3) / 1e9);
    std::fflush(stdout);
  };

  // copy engine, contiguous
  for (size_t b : {64ull << 20, 256ull << 20, 1ull << 30}) {
    double ms = median_ms([&] { CK(cudaMemcpyAsync(dbuf, hbuf, b, cudaMemcpyHostToDevice)); }, 9, 1);
    emit("memcpy", 0, 0, 0, 0, (double)b, ms);
  }
  // zero-copy contiguous read
  for (int bpsm : {1, 2, 4, 8}) {
    const int block = 256;
    double ms = median_ms([&] {
      stream_read<<<sms * bpsm, block>>>((const uint4*)hdev, (uint4*)dbuf, (long long)(MOVE_BYTES / 16));
    }, 9, 1);
    emit("stream", 0, 0, block, bpsm, (double)MOVE_BYTES, ms);
  }
  // zero-copy gather of random rows
  long long* didx;
  const long long max_rows = MOVE_BYTES / 256;
  CK(cudaMalloc(&didx, max_rows * sizeof(long long)));
  std::mt19937_64 rng(1234);
  std::vector<long long> idx(max_rows);
  for (int row_bytes : {256, 512, 1024, 2048, 4096, 16384}) {
    const long long nrows = MOVE_BYTES / row_bytes, slots = HOST_BYTES / row_bytes;
    for (auto& v : idx) v = (long long)(rng() % slots);
    CK(cudaMemcpy(didx, idx.data(), nrows * sizeof(long long), cudaMemcpyHostToDevice));
    const int row_vec = row_bytes / 16;
    for (int rpw : {1, 2, 4})
      for (int bpsm : {1, 2, 4, 8}) {
        const int block = 256;
        auto run = [&] {
          if (rpw == 1) gather_rows<1><<<sms * bpsm, block>>>((const uint4*)hdev, (uint4*)dbuf, didx, nrows, row_vec);
          if (rpw == 2) gather_rows<2><<<sms * bpsm, block>>>((const uint4*)hdev, (uint4*)dbuf, didx, nrows, row_vec);
          if (rpw == 4) gather_rows<4><<<sms * bpsm, block>>>((const uint4*)hdev, (uint4*)dbuf, didx, nrows, row_vec);
        };
        emit("gather", row_bytes, rpw, block, bpsm, (double)nrows * row_bytes, median_ms(run, 7, 1), sms * bpsm);
      }
  }
  {  // HiSparse gather launch shape (idx still holds the last sweep's rows; redraw for 2048-byte rows)
    const int row_bytes = 2048, row_vec = row_bytes / 16, block = 512;
    const long long nrows = MOVE_BYTES / row_bytes, slots = HOST_BYTES / row_bytes;
    for (auto& v : idx) v = (long long)(rng() % slots);
    CK(cudaMemcpy(didx, idx.data(), nrows * sizeof(long long), cudaMemcpyHostToDevice));
    for (int grid : {30, 64, 188, 376})
      for (int rpw : {1, 2, 4}) {
        auto run = [&] {
          if (rpw == 1) gather_rows<1><<<grid, block>>>((const uint4*)hdev, (uint4*)dbuf, didx, nrows, row_vec);
          if (rpw == 2) gather_rows<2><<<grid, block>>>((const uint4*)hdev, (uint4*)dbuf, didx, nrows, row_vec);
          if (rpw == 4) gather_rows<4><<<grid, block>>>((const uint4*)hdev, (uint4*)dbuf, didx, nrows, row_vec);
        };
        emit("gather_grid", row_bytes, rpw, block, 0, (double)nrows * row_bytes, median_ms(run, 7, 1), grid);
      }
  }
  print_end_line("pcie");
  return 0;
}
