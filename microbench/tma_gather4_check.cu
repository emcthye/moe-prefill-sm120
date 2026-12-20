// Does sm_120 run the TMA row gather (cp.async.bulk.tensor .tile::gather4)? x is a 64 x 2048 bf16 matrix whose
// element (r, c) holds r * 4096 + c (as 32-bit words over pairs of bf16 slots). One instruction asks for 4 rows
// (5, 17, 3, 60) x 64 columns at column offset 128; the kernel checks every byte that lands in shared memory.
// Output: one JSON line: compiled for, launched (error string if not), and how many of 4 x 128 bytes matched.
// Built and run by microbench/sm120_checks.sh.
#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <vector>

static const int ROWS = 64, COLS = 2048, BOX_COLS = 64, COL0 = 128;

__global__ void k_gather4(const __grid_constant__ CUtensorMap tmap, int4 rows, uint32_t* out) {
  __shared__ __align__(128) uint32_t buf[4 * BOX_COLS / 2];
  __shared__ __align__(8) uint64_t bar;
  const unsigned dst = (unsigned)__cvta_generic_to_shared(buf);
  const unsigned mb = (unsigned)__cvta_generic_to_shared(&bar);
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(mb));
    asm volatile("fence.proxy.async.shared::cta;");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(mb), "n"(4 * BOX_COLS * 2));
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes"
        " [%0], [%1, {%2, %3, %4, %5, %6}], [%7];" ::"r"(dst),
        "l"(&tmap), "r"(COL0), "r"(rows.x), "r"(rows.y), "r"(rows.z), "r"(rows.w), "r"(mb)
        : "memory");
    asm volatile(
        "{ .reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0; @!p bra W; }" ::"r"(mb)
        : "memory");
  }
  __syncthreads();
  for (int i = threadIdx.x; i < 4 * BOX_COLS / 2; i += blockDim.x) out[i] = buf[i];
}

int main() {
  std::vector<uint32_t> h(ROWS * COLS / 2);
  for (int r = 0; r < ROWS; ++r)
    for (int c = 0; c < COLS / 2; ++c) h[r * COLS / 2 + c] = r * 4096 + c;
  void* x;
  uint32_t* out;
  cudaMalloc(&x, h.size() * 4);
  cudaMalloc(&out, 4 * BOX_COLS * 2);
  cudaMemcpy(x, h.data(), h.size() * 4, cudaMemcpyHostToDevice);
  cudaMemset(out, 0xff, 4 * BOX_COLS * 2);
  CUtensorMap tm;
  cuuint64_t dims[2] = {COLS, ROWS}, strides[1] = {COLS * 2};
  cuuint32_t box[2] = {BOX_COLS, 1}, es[2] = {1, 1};
  CUresult cr = cuTensorMapEncodeTiled(&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x, dims, strides, box, es,
                                       CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                                       CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  const int4 rows = make_int4(5, 17, 3, 60);
  k_gather4<<<1, 128>>>(tm, rows, out);
  cudaError_t e = cudaDeviceSynchronize();
  std::vector<uint32_t> o(4 * BOX_COLS / 2);
  int match = 0;
  if (e == cudaSuccess) {
    cudaMemcpy(o.data(), out, o.size() * 4, cudaMemcpyDeviceToHost);
    const int rr[4] = {rows.x, rows.y, rows.z, rows.w};
    for (int j = 0; j < 4; ++j)
      for (int c = 0; c < BOX_COLS / 2; ++c) match += o[j * BOX_COLS / 2 + c] == (uint32_t)(rr[j] * 4096 + COL0 / 2 + c);
  }
  std::printf("{\"bench\":\"tma_gather4\",\"encode\":%d,\"launch\":\"%s\",\"words_matched\":%d,\"words\":%d,"
              "\"first_words\":[%u,%u,%u]}\n",
              (int)cr, cudaGetErrorString(e), match, 4 * BOX_COLS / 2, o[0], o[BOX_COLS / 2], o[BOX_COLS]);
  return !(e == cudaSuccess && match == 4 * BOX_COLS / 2);
}
