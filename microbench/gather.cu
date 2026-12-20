// Prefill MoE, rung-2 premise: can an FC1 grouped GEMM load its token rows straight from the hidden states x
// (T x 2048 bf16, 31 MB at 7646 tokens) by row index, with x staying in L2 while 1.07 GB of expert weights stream
// through it? If yes, the permute pass (expandInputRows) and its 250 MB copy go away.
//
// The kernel reproduces only the memory traffic of the FC1 GEMM, with its real tiles: one work item = expert e,
// a 128-row m-tile of that expert's tokens, a 128-column n-tile of its gate+up weights (1024 x 2048); a K loop of
// 32 steps of 64 elements, each step loading a 128 x 128 B A tile and a 128 x 128 B B tile with cp.async.cg into a
// 3-stage shared-memory ring (96 KB), one CTA of 256 threads per SM, persistent. No math, so the time is the floor
// the memory system sets for this traffic. Items run expert-major (e, m, n) so neighbouring CTAs share A rows
// and weights, as a GEMM's rasterisation would.
//
// Modes (A = token rows, W = weights):
//   w_only           weights alone (the DRAM stream every design pays)
//   perm_only        A from a pre-permuted contiguous buffer (rows x 2048), the current design's FC1 input
//   gather_only      A gathered from x by token index
//   perm_w           current design's FC1 traffic
//   gather_w         rung-2 FC1 traffic
//   gather_w_wef     rung 2, weight loads tagged L2::evict_first
//   gather_w_wef_axl rung 2, weights evict_first, token rows evict_last
//   perm_w_wef       current design with weights evict_first (fair comparison)
//   gather_w_xpersist rung 2 with x in an L2 persisting access-policy window (no per-load hints)
// The *_wef modes fault on CUDA 13.2 at -O3 (see cp16): they run only when named on the command line.
// L2 is flushed (512 MiB read) before every timed launch, so x starts cold as well.
// Routing: uniform random top-8 of 256, seeded, or one real chunk from MB_ROUTING (int32 [T, 8], written by
// bench/study/export_chunk.py). Output: one JSON line per (tokens, mode).
// Usage: [MB_ROUTING=chunk.i32] gather [mode ...]   (default: all modes; a single mode is handy under ncu)
#include <cstring>
#include <random>
#include <string>

#include "mb_common.cuh"

// Build-time knobs (defaults = the original FC1-traffic model): MB_TK = K elements per stage (row segment = 2*TK bytes),
// MB_S = ring stages, MB_CPS = CTAs per SM. The segment-width study builds TK 32 / 64 variants (microbench/Makefile).
#ifndef MB_TK
#define MB_TK 64
#endif
#ifndef MB_S
#define MB_S 3
#endif
#ifndef MB_CPS
#define MB_CPS 1
#endif
static const int E = 256, TOPK = 8, K = 2048, N = 1024, TM = 128, TN = 128, TK = MB_TK, S = MB_S, THREADS = 256;
static const int CPS = MB_CPS;
static const int ROWB = TK * 2, SEGS = ROWB / 16, RPP = THREADS / SEGS, PASSES = TM / RPP;  // bytes/row segment, 16 B pieces, rows/pass
static const int STAGE_BYTES = (TM + TN) * TK * 2;  // 32 KB at TK 64
static const size_t FLUSH_BYTES = 512ull << 20;

__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }

template <int POL>  // 0 none, 1 evict_first, 2 evict_last
__device__ __forceinline__ uint64_t make_policy() {
  uint64_t p = 0;
  if (POL == 1) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  if (POL == 2) asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  return p;
}

// Policy loads fault in this kernel. cp.async with an L2::cache_hint policy runs correctly on sm_120 in a minimal
// kernel (cache_hint_check.cu: the policy becomes the LDGSTS memory descriptor). In this pipelined kernel ptxas
// (CUDA 13.2, -O3, sm_120 and sm_120a) builds the policy in UR4:UR5 and then issues the weight LDGSTS with
// desc[UR1]; the launch fails with "illegal instruction". At -O0 it runs, but every LDGSTS uses the same descriptor,
// i.e. the hint is dropped. Creating the policy inside the asm block (below) or making the shared-memory stage base
// non-uniform does not change the code. The *_wef modes are kept to re-check newer toolkits.
template <int POL>
__device__ __forceinline__ void cp16(unsigned dst, const char* src, int srcsize, uint64_t) {
  if (POL == 0)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(srcsize));
  if (POL == 1)
    asm volatile("{ .reg .b64 p; createpolicy.fractional.L2::evict_first.b64 p, 1.0;\n"
                 "cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, p; }" ::"r"(dst), "l"(src),
                 "r"(srcsize));
  if (POL == 2)
    asm volatile("{ .reg .b64 p; createpolicy.fractional.L2::evict_last.b64 p, 1.0;\n"
                 "cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, p; }" ::"r"(dst), "l"(src),
                 "r"(srcsize));
}

// A_MODE: 0 none, 1 contiguous permuted buffer, 2 gathered from x by token index
template <int A_MODE, bool LOAD_W, int WPOL, int APOL>
__global__ void __launch_bounds__(THREADS, MB_CPS)
    k_fc1_traffic(const char* __restrict__ W, const char* __restrict__ A, const int* __restrict__ tok,
                  const int* __restrict__ off, const int4* __restrict__ items, int nitems, unsigned* sink) {
  extern __shared__ __align__(128) char sm[];
  const int t = threadIdx.x, seg = t % SEGS, r0 = t / SEGS;  // thread t copies rows r0 + RPP i, 16-byte segment seg
  const uint64_t wpol = make_policy<WPOL>(), apol = make_policy<APOL>();
  const int my_items = nitems > (int)blockIdx.x ? (nitems - 1 - (int)blockIdx.x) / (int)gridDim.x + 1 : 0;
  const int steps = my_items * (K / TK);

  // issue-side state: row base pointers of the item being issued
  const char* abase[4];
  int asz[4];
  const char* wbase[4];
  int issue_item = -1;
  auto load_item = [&](int li) {
    const int4 it = items[blockIdx.x + (size_t)li * gridDim.x];  // (e, m0, n0, rows of e)
    const int e = it.x, m0 = it.y, n0 = it.z, cnt = it.w;
#pragma unroll
    for (int i = 0; i < PASSES; ++i) {
      const int r = m0 + r0 + RPP * i;
      const bool ok = r < cnt;
      asz[i] = ok ? 16 : 0;
      const int rr = ok ? r : 0;
      if (A_MODE == 1) abase[i] = A + ((size_t)off[e] + rr) * K * 2;
      if (A_MODE == 2) abase[i] = A + (size_t)tok[off[e] + rr] * K * 2;
      wbase[i] = W + ((size_t)e * N + n0 + r0 + RPP * i) * K * 2;
    }
  };
  auto issue = [&](int s) {
    if (s < steps) {
      const int li = s / (K / TK), kb = s % (K / TK);
      if (li != issue_item) {
        load_item(li);
        issue_item = li;
      }
      const unsigned st = smem_u32(sm + (s % S) * STAGE_BYTES);
#pragma unroll
      for (int i = 0; i < PASSES; ++i) {
        const unsigned c = (unsigned)(r0 + RPP * i) * ROWB + seg * 16;
        if (A_MODE) cp16<APOL>(st + c, abase[i] + kb * ROWB + seg * 16, asz[i], apol);
        if (LOAD_W) cp16<WPOL>(st + TM * ROWB + c, wbase[i] + kb * ROWB + seg * 16, 16, wpol);
      }
    }
    asm volatile("cp.async.commit_group;");
  };

  unsigned acc = 0;
  for (int s = 0; s < S - 1; ++s) issue(s);
  for (int s = 0; s < steps; ++s) {
    asm volatile("cp.async.wait_group %0;" ::"n"(S - 2));
    __syncthreads();
    acc ^= *reinterpret_cast<const unsigned*>(sm + (s % S) * STAGE_BYTES + t * (STAGE_BYTES / THREADS));
    issue(s + S - 1);  // refills stage (s - 1) % S, which every thread finished reading before the barrier above
  }
  asm volatile("cp.async.wait_all;");
  if (acc == 0x9e3779b9u) sink[0] = acc;
}

__global__ void k_flush(const uint4* __restrict__ p, size_t n, unsigned* sink) {
  unsigned acc = 0;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p + i));
    acc ^= v.x ^ v.w;
  }
  if (acc == 0x9e3779b9u) sink[1] = acc;
}

struct Mode {
  const char* name;
  void (*kernel)(const char*, const char*, const int*, const int*, const int4*, int, unsigned*);
  int a_mode;
  bool w;
  bool persist_x = false;  // x in an L2 persisting access-policy window (stream attribute), weights streaming
};

static const Mode MODES[] = {
    {"w_only", k_fc1_traffic<0, true, 0, 0>, 0, true},
    {"perm_only", k_fc1_traffic<1, false, 0, 0>, 1, false},
    {"gather_only", k_fc1_traffic<2, false, 0, 0>, 2, false},
    {"perm_w", k_fc1_traffic<1, true, 0, 0>, 1, true},
    {"gather_w", k_fc1_traffic<2, true, 0, 0>, 2, true},
    {"gather_w_wef", k_fc1_traffic<2, true, 1, 0>, 2, true},
    {"gather_w_wef_axl", k_fc1_traffic<2, true, 1, 2>, 2, true},
    {"perm_w_wef", k_fc1_traffic<1, true, 1, 0>, 1, true},
    {"gather_w_xpersist", k_fc1_traffic<2, true, 0, 0>, 2, true, true},
};

int main(int argc, char** argv) {
  print_device_line("gather");
  const int sms = num_sms();
  // MB_ROUTING=<file>: int32 [T, 8] expert ids of one real chunk (T <= 8192); default: uniform at 4 token counts
  std::vector<int> file_ids;
  std::vector<int> tokens_list = {2048, 4096, 7646, 8192};
  const char* rpath = std::getenv("MB_ROUTING");
  if (rpath) {
    FILE* f = std::fopen(rpath, "rb");
    if (!f) { std::fprintf(stderr, "cannot open %s\n", rpath); return 1; }
    int v;
    while (std::fread(&v, 4, 1, f) == 1) file_ids.push_back(v);
    std::fclose(f);
    tokens_list = {(int)(file_ids.size() / TOPK)};
  }
  const int TMAX = 8192;
  char *W, *X, *P, *F;
  int *tok_d, *off_d;
  int4* items_d;
  unsigned* sink;
  const size_t wbytes = (size_t)E * N * K * 2;
  CK(cudaMalloc(&W, wbytes));
  CK(cudaMalloc(&X, (size_t)TMAX * K * 2));
  CK(cudaMalloc(&P, (size_t)TMAX * TOPK * K * 2));
  CK(cudaMalloc(&F, FLUSH_BYTES));
  CK(cudaMalloc(&tok_d, (size_t)TMAX * TOPK * 4));
  CK(cudaMalloc(&off_d, (E + 1) * 4));
  CK(cudaMalloc(&items_d, (size_t)E * (TMAX * TOPK / TM + 1) * 8 * sizeof(int4)));
  CK(cudaMalloc(&sink, 16));
  CK(cudaMemset(W, 1, wbytes));
  CK(cudaMemset(X, 2, (size_t)TMAX * K * 2));
  CK(cudaMemset(P, 3, (size_t)TMAX * TOPK * K * 2));
  CK(cudaMemset(F, 4, FLUSH_BYTES));
  for (const Mode& m : MODES)
    CK(cudaFuncSetAttribute(m.kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, S * STAGE_BYTES));

  for (int T : tokens_list) {
    std::vector<std::vector<int>> per(E);
    if (rpath) {
      for (int tk = 0; tk < T; ++tk)
        for (int j = 0; j < TOPK; ++j) per[file_ids[tk * TOPK + j]].push_back(tk);
    } else {  // uniform random top-8 distinct experts per token
      std::mt19937 rng(1234 + T);
      std::vector<int> perm(E);
      for (int i = 0; i < E; ++i) perm[i] = i;
      for (int tk = 0; tk < T; ++tk) {
        for (int j = 0; j < TOPK; ++j) std::swap(perm[j], perm[j + rng() % (E - j)]);
        for (int j = 0; j < TOPK; ++j) per[perm[j]].push_back(tk);
      }
    }
    int hit = 0, maxcnt = 0;
    for (auto& v : per) hit += !v.empty(), maxcnt = std::max(maxcnt, (int)v.size());
    // Items in groups of 8 (one m-tile of one expert, all n-tiles: they share A rows). Default order is
    // expert-major. MB_ORDER=spread keeps experts with <= HOT_MTILES m-tiles expert-major and spreads the groups
    // of hotter experts evenly through the launch, so their L2-bound gathers overlap the DRAM-bound weight stream
    // of the cold experts instead of running as a separate phase.
    const int HOT_MTILES = 4;
    const bool spread = std::getenv("MB_ORDER") && !std::strcmp(std::getenv("MB_ORDER"), "spread");
    std::vector<int> tok, off(E + 1, 0);
    std::vector<int4> groups_cold, groups_hot;
    long long mtiles = 0;
    for (int e = 0; e < E; ++e) {
      off[e] = (int)tok.size();
      tok.insert(tok.end(), per[e].begin(), per[e].end());
      const int cnt = (int)per[e].size();
      const bool hot = spread && cnt > HOT_MTILES * TM;
      for (int m0 = 0; m0 < cnt; m0 += TM, ++mtiles) (hot ? groups_hot : groups_cold).push_back(make_int4(e, m0, 0, cnt));
    }
    std::vector<std::pair<double, int4>> keyed;
    for (size_t j = 0; j < groups_cold.size(); ++j) keyed.push_back({(double)j / groups_cold.size(), groups_cold[j]});
    for (size_t j = 0; j < groups_hot.size(); ++j) keyed.push_back({(j + 0.5) / groups_hot.size(), groups_hot[j]});
    std::stable_sort(keyed.begin(), keyed.end(), [](auto& a, auto& b) { return a.first < b.first; });
    std::vector<int4> items;
    for (auto& kg : keyed)
      for (int n0 = 0; n0 < N; n0 += TN) items.push_back(make_int4(kg.second.x, kg.second.y, n0, kg.second.w));
    off[E] = (int)tok.size();
    const long long rows = tok.size();
    CK(cudaMemcpy(tok_d, tok.data(), tok.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(off_d, off.data(), off.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(items_d, items.data(), items.size() * sizeof(int4), cudaMemcpyHostToDevice));
    const int nitems = (int)items.size();

    for (const Mode& m : MODES) {
      bool want = argc < 2 && !std::strstr(m.name, "_wef");
      for (int i = 1; i < argc; ++i) want |= !std::strcmp(argv[i], m.name);
      if (!want) continue;
      auto run = [&] {
        m.kernel<<<sms * CPS, THREADS, S * STAGE_BYTES>>>(W, m.a_mode == 2 ? X : P, tok_d, off_d, items_d, nitems, sink);
      };
      cudaEvent_t a, b;
      CK(cudaEventCreate(&a));
      CK(cudaEventCreate(&b));
      const size_t xbytes = (size_t)T * K * 2;
      if (m.persist_x) {
        const size_t lim = std::min((size_t)dev_attr(cudaDevAttrMaxPersistingL2CacheSize), xbytes);
        CK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, lim));
        cudaStreamAttrValue v = {};
        v.accessPolicyWindow.base_ptr = X;
        v.accessPolicyWindow.num_bytes = std::min(xbytes, (size_t)dev_attr(cudaDevAttrMaxAccessPolicyWindowSize));
        v.accessPolicyWindow.hitRatio = std::min(1.0f, (float)lim / (float)v.accessPolicyWindow.num_bytes);
        v.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
        v.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
        CK(cudaStreamSetAttribute(0, cudaStreamAttributeAccessPolicyWindow, &v));
      }
      for (int i = 0; i < 2; ++i) run();
      std::vector<float> ts(15);
      for (auto& tm : ts) {
        if (m.persist_x) CK(cudaCtxResetPersistingL2Cache());  // else x would survive the flush: start cold
        k_flush<<<sms * 4, 256>>>(reinterpret_cast<const uint4*>(F), FLUSH_BYTES / 16, sink);
        CK(cudaEventRecord(a));
        run();
        CK(cudaEventRecord(b));
        CK(cudaEventSynchronize(b));
        CK(cudaEventElapsedTime(&tm, a, b));
      }
      CK(cudaGetLastError());
      if (m.persist_x) {
        cudaStreamAttrValue v = {};
        v.accessPolicyWindow.num_bytes = 0;
        CK(cudaStreamSetAttribute(0, cudaStreamAttributeAccessPolicyWindow, &v));
        CK(cudaCtxResetPersistingL2Cache());
        CK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0));
      }
      std::sort(ts.begin(), ts.end());
      const double us = ts[ts.size() / 2] * 1e3;
      // bytes each design must bring from DRAM at least once, and bytes the loads request (L2 traffic)
      const double w_unique = m.w ? (double)hit * N * K * 2 : 0;
      const double a_unique = m.a_mode == 1 ? rows * K * 2.0 : m.a_mode == 2 ? (double)T * K * 2 : 0;
      const double w_req = m.w ? mtiles * (double)N * K * 2 : 0;
      const double a_req = m.a_mode ? (double)mtiles * TM * K * 2 * (N / TN) : 0;  // padded rows count as requests
      std::printf(
          "{\"bench\":\"gather\",\"kind\":\"point\",\"order\":\"%s\",\"routing\":\"%s\",\"experts_hit\":%d,\"max_rows\":%d,"
          "\"tk\":%d,\"seg_bytes\":%d,\"stages\":%d,\"ctas_per_sm\":%d,\"smem_per_cta\":%d,"
          "\"tokens\":%d,\"rows\":%lld,\"mode\":\"%s\",\"items\":%d,"
          "\"us\":%.1f,\"us_min\":%.1f,\"us_max\":%.1f,\"dram_unique_bytes\":%.0f,\"gbps_unique\":%.1f,"
          "\"l2_request_bytes\":%.0f,\"gbps_request\":%.1f}\n",
          spread ? "spread" : "expert_major", rpath ? rpath : "uniform", hit, maxcnt, TK, ROWB, S, CPS, S * STAGE_BYTES, T, rows, m.name, nitems, us, ts.front() * 1e3, ts.back() * 1e3, w_unique + a_unique,
          (w_unique + a_unique) / us / 1e3, w_req + a_req, (w_req + a_req) / us / 1e3);
      std::fflush(stdout);
      CK(cudaEventDestroy(a));
      CK(cudaEventDestroy(b));
    }
  }
  print_end_line("gather");
  return 0;
}
