// DRAM -> shared-memory streaming on sm_120 with the three copy paths a decode kernel can use:
//   cpasync  cp.async.cg 16 B per thread, Ampere-style multistage ring (wait_group)
//   bulk     cp.async.bulk 1-D (TMA without a tensor map), one producer thread, mbarrier full/empty ring
//   tensor   cp.async.bulk.tensor 2-D (TMA with a tensor map, 128-byte swizzle), same ring
// One CTA per SM on all SMs, persistent over a 2 GiB buffer, S stages of C bytes. Consumers read their part of
// every stage, so the ring really waits for the data. Output: GB/s against bytes in flight per SM.
// All bulk copies use the .shared::cta destination: the .shared::cluster form with a CTA-local address makes
// the compiler emit a driver syscall (see the ELF check in run.sh).
#include <cuda.h>

#include "mb_common.cuh"

static const size_t BYTES = 2ull << 30;

__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }

// ---------------- cp.async ----------------
template <int S>
__global__ void k_cpasync(const char* __restrict__ src, size_t nchunks, int C, unsigned* sink) {
  extern __shared__ __align__(128) char sm[];
  const int tid = threadIdx.x, nt = blockDim.x, per_thread = C / (16 * nt);
  const size_t first = blockIdx.x, step = gridDim.x;
  const size_t mine = first < nchunks ? (nchunks - first + step - 1) / step : 0;
  auto issue = [&](size_t k) {
    const char* g = src + (first + k * step) * (size_t)C;
    const unsigned s = smem_u32(sm + (k % S) * C);
    for (int r = 0; r < per_thread; ++r) {
      const int off = (r * nt + tid) * 16;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(s + off), "l"(g + off) : "memory");
    }
  };
  for (int k = 0; k < S - 1; ++k) {
    if ((size_t)k < mine) issue(k);
    asm volatile("cp.async.commit_group;" ::: "memory");
  }
  unsigned acc = 0;
  for (size_t k = 0; k < mine; ++k) {
    if (k + S - 1 < mine) issue(k + S - 1);
    asm volatile("cp.async.commit_group;" ::: "memory");
    asm volatile("cp.async.wait_group %0;" ::"n"(S - 1) : "memory");
    __syncthreads();
    const uint4* st = (const uint4*)(sm + (k % S) * C);
    for (int r = tid; r < C / 16; r += nt) acc ^= st[r].x;
    __syncthreads();
  }
  if (acc == 0x9E3779B9u) *sink = acc;
}

// ---------------- mbarrier helpers ----------------
__device__ __forceinline__ void mbar_init(unsigned bar, unsigned count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(unsigned bar, unsigned bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(unsigned bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(unsigned bar, unsigned parity) {
  asm volatile(
      "{\n"
      ".reg .pred P1;\n"
      "LAB_WAIT:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
      "@P1 bra.uni DONE;\n"
      "bra.uni LAB_WAIT;\n"
      "DONE:\n"
      "}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
}

// ---------------- 1-D bulk and 2-D tensor TMA share one ring ----------------
// Warp 0 lane 0 produces; warps 1..CW consume. full[s]: producer arrive + tx bytes. empty[s]: one arrive per
// consumer warp.
template <bool TENSOR>
__global__ void k_tma(const char* __restrict__ src, const __grid_constant__ CUtensorMap tmap, size_t nchunks, int C,
                      int S, int box_rows, unsigned* sink) {
  extern __shared__ __align__(128) char sm_raw[];
  __shared__ __align__(8) unsigned long long full[8], empty[8];
  const unsigned base = (smem_u32(sm_raw) + 1023u) & ~1023u;  // 1 KiB alignment for the 128-byte swizzle
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, cw = blockDim.x / 32 - 1;
  if (threadIdx.x == 0) {
    for (int s = 0; s < S; ++s) {
      mbar_init(smem_u32(&full[s]), 1);
      mbar_init(smem_u32(&empty[s]), cw);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const size_t first = blockIdx.x, step = gridDim.x;
  const size_t mine = first < nchunks ? (nchunks - first + step - 1) / step : 0;
  unsigned acc = 0;
  if (warp == 0) {
    if (lane == 0) {
      for (size_t k = 0; k < mine; ++k) {
        const int s = (int)(k % S);
        const unsigned ph = (unsigned)((k / S) & 1);
        if (k >= (size_t)S) mbar_wait(smem_u32(&empty[s]), ph ^ 1);
        const unsigned dst = base + s * C, fb = smem_u32(&full[s]);
        mbar_expect_tx(fb, C);
        const size_t chunk = first + k * step;
        if constexpr (TENSOR) {
          // matrix view: rows x 2048 bf16; tiles of box_rows x 64 columns, row-major tile order
          const int cb = (int)(chunk % 32), rb = (int)(chunk / 32);
          asm volatile(
              "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], "
              "[%4];" ::"r"(dst),
              "l"(reinterpret_cast<unsigned long long>(&tmap)), "r"(cb * 64), "r"(rb * box_rows), "r"(fb)
              : "memory");
        } else {
          asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(
                           dst),
                       "l"(src + chunk * (size_t)C), "r"(C), "r"(fb)
                       : "memory");
        }
      }
    }
  } else {
    const int ct = (warp - 1) * 32 + lane, nct = cw * 32;
    for (size_t k = 0; k < mine; ++k) {
      const int s = (int)(k % S);
      mbar_wait(smem_u32(&full[s]), (unsigned)((k / S) & 1));
      const unsigned st = base + s * C;
      for (int r = ct; r < C / 16; r += nct) {
        unsigned v;
        asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(st + r * 16));
        acc ^= v;
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(smem_u32(&empty[s]));
    }
  }
  if (acc == 0x9E3779B9u) *sink = acc;
}

using CpK = void (*)(const char*, size_t, int, unsigned*);
static CpK pick_cp(int s) {
  switch (s) {
    case 2: return k_cpasync<2>;
    case 3: return k_cpasync<3>;
    case 4: return k_cpasync<4>;
    case 6: return k_cpasync<6>;
    case 8: return k_cpasync<8>;
  }
  return nullptr;
}

int main() {
  print_device_line("async");
  const int sms = num_sms();
  const int MAXS = dev_attr(cudaDevAttrMaxSharedMemoryPerBlockOptin) - 2048;  // room for barriers + alignment
  char* buf;
  unsigned* sink;
  CK(cudaMalloc(&buf, BYTES));
  CK(cudaMalloc(&sink, 4));
  CK(cudaMemset(buf, 1, BYTES));
  for (int s : {2, 3, 4, 6, 8})
    CK(cudaFuncSetAttribute(pick_cp(s), cudaFuncAttributeMaxDynamicSharedMemorySize, MAXS + 1024));
  CK(cudaFuncSetAttribute(k_tma<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, MAXS + 1024));
  CK(cudaFuncSetAttribute(k_tma<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, MAXS + 1024));

  auto emit = [&](const char* path, int threads, int S, int C, double ms) {
    std::printf(
        "{\"bench\":\"async\",\"path\":\"%s\",\"threads\":%d,\"stages\":%d,\"stage_bytes\":%d,\"ring_bytes\":%d,"
        "\"bytes_in_flight_per_sm\":%d,\"bytes\":%zu,\"ms\":%.4f,\"gbps\":%.1f}\n",
        path, threads, S, C, S * C, (S - 1) * C, BYTES, ms, BYTES / (ms * 1e-3) / 1e9);
    std::fflush(stdout);
  };

  // cp.async: 256 threads, C = 256 x 16 x {1,2,4,8}
  for (int C : {4096, 8192, 16384, 32768})
    for (int S : {2, 3, 4, 6, 8}) {
      if (S * C > MAXS) continue;
      CpK k = pick_cp(S);
      const size_t n = BYTES / C;
      double ms = median_ms([&] { k<<<sms, 256, S * C>>>(buf, n, C, sink); }, 7, 1);
      emit("cp.async.cg", 256, S, C, ms);
    }

  // 2-D tensor map over the buffer as [rows, 2048] bf16
  CUtensorMap tm[4];
  const int box_rows_of[4] = {32, 64, 128, 256};
  for (int i = 0; i < 4; ++i) {
    const cuuint64_t dims[2] = {2048, BYTES / 4096};
    const cuuint64_t strides[1] = {4096};
    const cuuint32_t box[2] = {64, (cuuint32_t)box_rows_of[i]};
    const cuuint32_t estr[2] = {1, 1};
    CUresult r = cuTensorMapEncodeTiled(&tm[i], CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, buf, dims, strides, box, estr,
                                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                        CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r != CUDA_SUCCESS) {
      std::fprintf(stderr, "cuTensorMapEncodeTiled failed: %d\n", (int)r);
      return 1;
    }
  }
  for (int consumers : {1, 4})
    for (int i = 0; i < 4; ++i) {
      const int C = 128 * box_rows_of[i];  // 4, 8, 16, 32 KiB
      for (int S : {2, 3, 4, 6, 8}) {
        if (S * C > MAXS) continue;
        const size_t n = BYTES / C;
        const int threads = 32 * (1 + consumers);
        double ms = median_ms(
            [&] { k_tma<false><<<sms, threads, S * C + 1024>>>(buf, tm[i], n, C, S, box_rows_of[i], sink); }, 7, 1);
        emit("cp.async.bulk", threads, S, C, ms);
        ms = median_ms(
            [&] { k_tma<true><<<sms, threads, S * C + 1024>>>(buf, tm[i], n, C, S, box_rows_of[i], sink); }, 7, 1);
        emit("cp.async.bulk.tensor.2d", threads, S, C, ms);
      }
    }
  CK(cudaFree(buf));
  CK(cudaFree(sink));
  print_end_line("async");
  return 0;
}
