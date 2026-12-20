// DRAM bandwidth on sm_120. Four sweeps over a 2 GiB buffer (16x the L2, so every pass comes from DRAM):
//   grid      read / write / copy kernels over load width, loads in flight per thread, block size, blocks per SM
//   modifier  16-byte reads with ld.global vs ld.global.nc.L1::no_allocate vs ld.global.cs
//   sms       one block per SM on 1..all SMs: how many SMs a kernel needs to saturate DRAM
//   inflight  one block per SM on all SMs, warps x loads in flight: bandwidth against bytes in flight per SM
#include "mb_common.cuh"

enum { LD_DEF = 0, LD_NC_NA = 1, LD_CS = 2 };
static const char* ld_name(int m) {
  return m == LD_DEF ? "ld.global" : m == LD_NC_NA ? "ld.global.nc.L1::no_allocate" : "ld.global.cs";
}

// One W-byte load (W = 4, 8, 16) with cache modifier M; unused lanes of the result are zero.
template <int W, int M>
__device__ __forceinline__ uint4 ldw(const char* p) {
  uint4 v = make_uint4(0, 0, 0, 0);
  if constexpr (W == 4) {
    if constexpr (M == LD_DEF) asm volatile("ld.global.u32 %0, [%1];" : "=r"(v.x) : "l"(p));
    else if constexpr (M == LD_NC_NA) asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v.x) : "l"(p));
    else asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v.x) : "l"(p));
  } else if constexpr (W == 8) {
    if constexpr (M == LD_DEF) asm volatile("ld.global.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    else if constexpr (M == LD_NC_NA)
      asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    else asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  } else {
    if constexpr (M == LD_DEF)
      asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    else if constexpr (M == LD_NC_NA)
      asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    else
      asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  }
  return v;
}

template <int W>
__device__ __forceinline__ void stw(char* p, unsigned x) {
  if constexpr (W == 4) asm volatile("st.global.u32 [%0], %1;" ::"l"(p), "r"(x) : "memory");
  else if constexpr (W == 8) asm volatile("st.global.v2.u32 [%0], {%1,%1};" ::"l"(p), "r"(x) : "memory");
  else asm volatile("st.global.v4.u32 [%0], {%1,%1,%1,%1};" ::"l"(p), "r"(x) : "memory");
}

// Each thread issues U independent W-byte loads (stride = all threads, so each warp load is contiguous),
// then consumes them. U is the loads-in-flight knob.
template <int W, int U, int M>
__global__ void k_read(const char* __restrict__ buf, size_t n, unsigned* sink) {
  const size_t T = (size_t)gridDim.x * blockDim.x;
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  unsigned acc = 0;
  for (; i + (size_t)(U - 1) * T < n; i += (size_t)U * T) {
    uint4 v[U];
#pragma unroll
    for (int u = 0; u < U; ++u) v[u] = ldw<W, M>(buf + (i + (size_t)u * T) * W);
#pragma unroll
    for (int u = 0; u < U; ++u) acc ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
  }
  for (; i < n; i += T) {
    const uint4 v = ldw<W, M>(buf + i * W);
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (acc == 0x9E3779B9u) *sink = acc;  // never true in practice; keeps the loads alive
}

template <int W, int U>
__global__ void k_write(char* __restrict__ buf, size_t n) {
  const size_t T = (size_t)gridDim.x * blockDim.x;
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  for (; i + (size_t)(U - 1) * T < n; i += (size_t)U * T) {
#pragma unroll
    for (int u = 0; u < U; ++u) stw<W>(buf + (i + (size_t)u * T) * W, (unsigned)i);
  }
  for (; i < n; i += T) stw<W>(buf + i * W, (unsigned)i);
}

template <int U>
__global__ void k_copy(const char* __restrict__ src, char* __restrict__ dst, size_t n) {
  const size_t T = (size_t)gridDim.x * blockDim.x;
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  for (; i + (size_t)(U - 1) * T < n; i += (size_t)U * T) {
    uint4 v[U];
#pragma unroll
    for (int u = 0; u < U; ++u) v[u] = ldw<16, LD_DEF>(src + (i + (size_t)u * T) * 16);
#pragma unroll
    for (int u = 0; u < U; ++u)
      asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(dst + (i + (size_t)u * T) * 16), "r"(v[u].x),
                   "r"(v[u].y), "r"(v[u].z), "r"(v[u].w)
                   : "memory");
  }
  for (; i < n; i += T) *(uint4*)(dst + i * 16) = *(const uint4*)(src + i * 16);
}

using ReadK = void (*)(const char*, size_t, unsigned*);
using WriteK = void (*)(char*, size_t);
using CopyK = void (*)(const char*, char*, size_t);

template <int W, int M>
static ReadK read_u(int u) {
  switch (u) {
    case 1: return k_read<W, 1, M>;
    case 2: return k_read<W, 2, M>;
    case 4: return k_read<W, 4, M>;
    case 8: return k_read<W, 8, M>;
    case 16: return k_read<W, 16, M>;
  }
  return nullptr;
}
template <int W>
static ReadK read_m(int m, int u) {
  return m == LD_DEF ? read_u<W, LD_DEF>(u) : m == LD_NC_NA ? read_u<W, LD_NC_NA>(u) : read_u<W, LD_CS>(u);
}
static ReadK pick_read(int w, int m, int u) {
  return w == 4 ? read_m<4>(m, u) : w == 8 ? read_m<8>(m, u) : read_m<16>(m, u);
}
template <int W>
static WriteK write_u(int u) {
  switch (u) {
    case 1: return k_write<W, 1>;
    case 2: return k_write<W, 2>;
    case 4: return k_write<W, 4>;
    case 8: return k_write<W, 8>;
  }
  return nullptr;
}
static WriteK pick_write(int w, int u) { return w == 4 ? write_u<4>(u) : w == 8 ? write_u<8>(u) : write_u<16>(u); }
static CopyK pick_copy(int u) {
  switch (u) {
    case 1: return k_copy<1>;
    case 2: return k_copy<2>;
    case 4: return k_copy<4>;
    case 8: return k_copy<8>;
  }
  return nullptr;
}

static const size_t BYTES = 2ull << 30;
static const int SM_FORCE_ONE = 60 * 1024;  // dynamic smem that lets only one block live on an SM (2 x 61 KB > 100 KB)

struct Cfg {
  int block, bpsm;  // bpsm 0 = "one pass": enough blocks that each thread touches U vectors once
};

int main() {
  print_device_line("dram");
  const int sms = num_sms();
  char* buf;
  unsigned* sink;
  CK(cudaMalloc(&buf, BYTES));
  CK(cudaMalloc(&sink, 4));
  CK(cudaMemset(buf, 1, BYTES));

  std::vector<Cfg> cfgs;
  for (int block : {128, 256, 512, 1024}) {
    for (int bpsm : {1, 2, 3, 4, 6, 8, 12})
      if (block * bpsm <= 1536) cfgs.push_back({block, bpsm});
    cfgs.push_back({block, 0});
  }

  auto emit = [&](const char* sweep, const char* op, int w, int m, int u, int block, int bpsm, size_t grid,
                  int regs, int occ, double bytes, double ms) {
    std::printf(
        "{\"bench\":\"dram\",\"sweep\":\"%s\",\"op\":\"%s\",\"width\":%d,\"ld\":\"%s\",\"u\":%d,\"block\":%d,"
        "\"blocks_per_sm\":%d,\"grid\":%zu,\"regs\":%d,\"occ_blocks_per_sm\":%d,\"bytes\":%.0f,\"ms\":%.4f,"
        "\"gbps\":%.1f}\n",
        sweep, op, w, ld_name(m), u, block, bpsm, grid, regs, occ, bytes, ms, bytes / (ms * 1e-3) / 1e9);
    std::fflush(stdout);
  };
  auto grid_of = [&](const Cfg& c, size_t n, int u) {
    return c.bpsm ? (size_t)c.bpsm * sms : (n + (size_t)c.block * u - 1) / ((size_t)c.block * u);
  };

  // 1+2. grid sweep (read at every modifier, write, copy)
  for (int m : {LD_DEF, LD_NC_NA, LD_CS})
    for (int w : {4, 8, 16}) {
      if (m != LD_DEF && w != 16) continue;
      for (int u : {1, 2, 4, 8})
        for (const Cfg& c : cfgs) {
          ReadK k = pick_read(w, m, u);
          const size_t n = BYTES / w, grid = grid_of(c, n, u);
          int occ, regs;
          kernel_fit(k, c.block, 0, &occ, &regs);
          if (occ == 0) continue;
          double ms = median_ms([&] { k<<<grid, c.block>>>(buf, n, sink); });
          emit(m == LD_DEF ? "grid" : "modifier", "read", w, m, u, c.block, c.bpsm, grid, regs, occ, BYTES, ms);
        }
    }
  for (int w : {4, 8, 16})
    for (int u : {1, 2, 4, 8})
      for (const Cfg& c : cfgs) {
        WriteK k = pick_write(w, u);
        const size_t n = BYTES / w, grid = grid_of(c, n, u);
        int occ, regs;
        kernel_fit(k, c.block, 0, &occ, &regs);
        if (occ == 0) continue;
        double ms = median_ms([&] { k<<<grid, c.block>>>(buf, n); });
        emit("grid", "write", w, LD_DEF, u, c.block, c.bpsm, grid, regs, occ, BYTES, ms);
      }
  for (int u : {1, 2, 4, 8})
    for (const Cfg& c : cfgs) {
      CopyK k = pick_copy(u);
      const size_t n = BYTES / 2 / 16, grid = grid_of(c, n, u);
      int occ, regs;
      kernel_fit(k, c.block, 0, &occ, &regs);
      if (occ == 0) continue;
      double ms = median_ms([&] { k<<<grid, c.block>>>(buf, buf + BYTES / 2, n); });
      emit("grid", "copy", 16, LD_DEF, u, c.block, c.bpsm, grid, regs, occ, (double)BYTES, ms);  // read + write
    }

  // 3. active SMs: one block per SM (forced by smem), 1..all SMs, three in-flight settings
  struct SmCfg { int block, u; };
  for (SmCfg sc : {SmCfg{256, 4}, SmCfg{512, 8}, SmCfg{1024, 4}}) {
    ReadK k = pick_read(16, LD_DEF, sc.u);
    CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, SM_FORCE_ONE));
    int occ, regs;
    kernel_fit(k, sc.block, SM_FORCE_ONE, &occ, &regs);
    if (occ != 1) continue;
    for (int nsm : {1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 160, sms}) {
      const size_t n = BYTES / 16;
      double ms = median_ms([&] { k<<<nsm, sc.block, SM_FORCE_ONE>>>(buf, n, sink); }, 7, 1);
      std::printf(
          "{\"bench\":\"dram\",\"sweep\":\"sms\",\"op\":\"read\",\"width\":16,\"u\":%d,\"block\":%d,\"active_sms\":%d,"
          "\"bytes_in_flight_per_sm\":%d,\"regs\":%d,\"bytes\":%zu,\"ms\":%.4f,\"gbps\":%.1f,\"gbps_per_sm\":%.2f}\n",
          sc.u, sc.block, nsm, sc.block * sc.u * 16, regs, BYTES, ms, BYTES / (ms * 1e-3) / 1e9,
          BYTES / (ms * 1e-3) / 1e9 / nsm);
      std::fflush(stdout);
    }
  }

  // 4. bytes in flight: one block per SM on all SMs, warps x loads per thread
  for (int warps : {1, 2, 4, 8, 16, 32})
    for (int u : {1, 2, 4, 8, 16}) {
      ReadK k = pick_read(16, LD_DEF, u);
      CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, SM_FORCE_ONE));
      int occ, regs;
      kernel_fit(k, warps * 32, SM_FORCE_ONE, &occ, &regs);
      if (occ != 1) continue;
      const size_t n = BYTES / 16;
      double ms = median_ms([&] { k<<<sms, warps * 32, SM_FORCE_ONE>>>(buf, n, sink); }, 7, 1);
      std::printf(
          "{\"bench\":\"dram\",\"sweep\":\"inflight\",\"op\":\"read\",\"width\":16,\"warps\":%d,\"u\":%d,"
          "\"bytes_in_flight_per_sm\":%d,\"regs\":%d,\"bytes\":%zu,\"ms\":%.4f,\"gbps\":%.1f}\n",
          warps, u, warps * 32 * u * 16, regs, BYTES, ms, BYTES / (ms * 1e-3) / 1e9);
      std::fflush(stdout);
    }

  CK(cudaFree(buf));
  CK(cudaFree(sink));
  print_end_line("dram");
  return 0;
}
