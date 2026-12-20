"""Qwen4-35B-A3B routed-expert MoE, prefill (BF16) -- step K3b: K2 with per-stage full/empty mbarriers in the GEMM mainloops.

  out[t] = sum_k topk_weights[t, k] * ( w2[e] @ ( silu(w13[e, :512] @ x[t]) * (w13[e, 512:] @ x[t]) ) ),  e = topk_ids[t, k]

Every GPU computation below is a self-authored CuTe DSL kernel (nvidia-cutlass-dsl 4.8.0). torch is used only to
allocate the output and scratch buffers and to read the current CUDA stream; no torch math runs in forward().

Kernels launched per call (all on the current stream, one compiled launch plan for every n):
  1. route_kernel     1 CTA x 1024 threads. Per-expert row counts (shared-memory atomics), their exclusive prefix
                      sum padded to a multiple of BLOCK_M, the per-expert list of pair ids p = token * 8 + slot
                      (sorted by expert, padding rows = -1), and the M-tile -> expert map (-1 = no work).
  2. fc1_kernel       grid (max_m_tiles, 8). Gathers its 128 token rows straight from x by index, multiplies by
                      the matching 64 gate rows and 64 up rows of w13[e] (two 128x64 accumulators), applies
                      silu(gate) * up in the epilogue and writes the bf16 intermediate in sorted-row order.
  3. fc2_kernel       grid (max_m_tiles, 16). intermediate @ w2[e]^T for the tile's rows; the epilogue writes
                      each row to the per-(token, slot) buffer row p (bf16), skipping padding rows.
  4. finalize_kernel  grid (n). out[t] = bf16( sum_{k=0..7} topk_weights[t, k] * slot[t, k] ), fixed order, fp32.

Mainloop (FC1 and FC2): a STAGES-deep cp.async ring global->shared (16 B per copy); ldmatrix shared->registers and
mma.sync m16n8k16 BF16->FP32 on tile kt while the later tiles' loads are in flight.
Tile BLOCK_M 128 x BLOCK_N 128 x BLOCK_K 32, STAGES 3: 3 x (128 + 128) x 32 bf16 = 48 KiB of ring + 512 B of row ids
per CTA, so 2 CTAs fit in one SM's 100 KiB. Shared-memory tiles use the K-major Swizzle<2,3,3> atom (8 x 32 bf16, 64 B
rows) so ldmatrix and the 16 B cp.async stores are bank-conflict free.

Step K2 (one lever: warps per SM). FC1 runs 256 threads = 8 warps per block as a 4 (M) x 2 (N) warp grid over the
same 128 x 128 block tile (warp tile 32 rows x (32 gate + 32 up) columns, half of K1's accumulators per thread) with
launch bound min_blocks_per_mp = 2 (PTX .reqntid 256 + .minnctapersm 2): 128 registers, 0 spill, 2 blocks = 16 warps
per SM (K1: 254 registers, 8 warps per SM). The cp.async copy pattern is re-partitioned over 256 threads (same bytes
per stage); the per-element K accumulation order is unchanged, so the output is bitwise equal to K1. FC2 at 256
threads measured no better (0-3% slower on 4 of 5 shapes), so it stays at its K1 configuration: 128 threads, 2 x 2
warps, 168 registers, 8 warps per SM. Both GEMM kernels take (threads, warps_m, warps_n) as compile-time parameters.
Max M tiles = ceil(8n / 128) + 256 depends only on n; blocks whose tile has no expert do nothing.

Step K3b (one lever: mainloop synchronisation). K2 ended every K iteration with cp.async.wait_group + __syncthreads.
Now each ring slot s has two shared-memory mbarriers, initialised once per CTA (thread 0, fence.mbarrier_init, then
the block's single pre-loop barrier that already publishes the row ids):
  full[s]  count = block threads. Every thread issues its cp.async share of a K tile and then
           cp.async.mbarrier.arrive.noinc full[s]; the phase completes when all threads' copies have landed.
  empty[s] count = block threads. Every thread arrives (mbarrier.arrive, release.cta) right after its last ldmatrix
           read of the slot, before its last MMAs.
All threads produce and consume, in K2's order ("refill first"): iteration kt waits empty[(kt+2) % 3] (the slot of
tile kt-1, parity ((kt+2)/3 & 1) ^ 1, immediate for the first STAGES tiles), refills it with tile kt+2 and arrives on
its full barrier, then waits full[kt % 3] (parity (kt/3) & 1) and computes. There is no block-wide barrier inside the
K loop. Waits are mbarrier.try_wait.parity spin loops WITHOUT a suspend-time hint: the DSL's mbarrier_wait passes a
10 ms hint, and that form measured 17-34% slower on FC2. Measured alternatives, all bitwise
equal and all slower: compute-first ordering (compute tile kt, then refill), a dedicated producer warp (warp
specialisation; FC1 at 288 threads x 2 blocks is capped at 96 registers and spills), per-warp elected or relaxed
release arrivals (no difference). Tile, stages, warp layouts, copy partitions, epilogues and the per-element K
accumulation order are unchanged, so the output is bitwise equal to K2.
Deterministic: atomics only decide a row's position inside its expert segment, never any arithmetic.
"""
import torch
import torch.nn as nn

import cutlass
import cutlass.cute as cute
import cutlass.utils
from cutlass.cute.runtime import make_ptr
import cuda.bindings.driver as cuda

E = 256          # experts
TOPK = 8         # experts per token
H = 2048         # hidden size (FC1 K, FC2 N)
I = 512          # expert intermediate size (FC1 N / 2, FC2 K)

BM = 128         # BLOCK_M (rows of one expert)
BN = 128         # BLOCK_N
BK = 32          # BLOCK_K (K0: 64; halved so a 3-deep ring fits at 2 CTAs per SM)
STAGES = 3       # cp.async ring depth (K0: 1)
# step K2 lever: 8 warps per FC1 block (K1: 4 warps, 2 x 2, 64 x 64 warp tile). Same 128 x 128 block tile; each warp
# owns half the accumulators, so a thread needs about half the registers and 2 blocks x 8 warps fit per SM.
FC1_THREADS = 256
FC1_WARPS = (4, 2)       # warps along (M, N): 4 x 2 -> warp tile 32 rows x (32 gate + 32 up) columns
FC1_MIN_BLOCKS = 2       # launch bound: 2 resident blocks per SM -> ptxas register cap 65536 / (256 x 2) = 128
# FC2 stays at its K1 configuration (256 threads measured no better): 128 threads, 2 x 2 warps, no launch bound
FC2_THREADS = 128
FC2_WARPS = (2, 2)
FC2_MIN_BLOCKS = 0
HALF_N = BN // 2           # FC1: 64 gate columns + the matching 64 up columns
FC1_N_TILES = I // HALF_N  # 8
FC2_N_TILES = H // BN      # 16
FC1_K_TILES = H // BK      # 64
FC2_K_TILES = I // BK      # 16
ROUTE_THREADS = 1024
FIN_THREADS = 256

CHUNKS_PER_ROW = BK // 8                   # 16 B chunks per K-major smem row
SWIZZLE_BITS = {16: 1, 32: 2, 64: 3}[BK]   # Swizzle<B,3,3>: B = log2(chunks per row)

# dynamic shared memory per GEMM CTA: STAGES x (A 128xBK + B 128xBK) bf16 tiles + 128 row ids + 2 x STAGES mbarriers
# (+ alignment slack). 3 x 16 KiB + 512 B + 48 B + 256 B = 49968 B; two CTAs (+1 KiB reserved each) fit in 100 KiB.
GEMM_SMEM_BYTES = STAGES * (BM + BN) * BK * 2 + BM * 4 + 2 * STAGES * 8 + 256


def _smem_layout(rows: int):
    """K-major (rows x BK x STAGES) bf16 ring: Swizzle<B,3,3> over an 8 x BK row-major atom, one slab per stage."""
    atom = cute.make_composed_layout(cute.make_swizzle(SWIZZLE_BITS, 3, 3), 0,
                                     cute.make_layout((8, BK), stride=(BK, 1)))
    return cute.tile_to_shape(atom, (rows, BK, STAGES), (0, 1, 2))


def _g2s_tiled_copy(num_threads: int):
    """cp.async 16 B per copy; (threads / chunks) x chunks threads cover a (threads / chunks) x BK bf16 slab per step.
    256 threads: a 64 x BK slab per step, so each thread issues half the copies it did at 128 (same bytes per stage)."""
    atom = cute.make_copy_atom(
        cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.cpasync.LoadCacheMode.GLOBAL),
        cutlass.BFloat16,
        num_bits_per_copy=128,
    )
    thr = cute.make_layout((num_threads // CHUNKS_PER_ROW, CHUNKS_PER_ROW), stride=(CHUNKS_PER_ROW, 1))
    return cute.make_tiled_copy_tv(atom, thr, cute.make_layout((1, 8)))


def _tiled_mma(warps_mn):
    """mma.sync m16n8k16 BF16 -> FP32 over a (wm x wn) warp grid; each warp takes 1 atom in M and 2 atoms in N per
    MMA tile (16 wm x 16 wn x 16), as K1's 2 x 2 grid did (32 x 32 x 16)."""
    wm, wn = warps_mn
    op = cute.nvgpu.warp.MmaF16BF16Op(cutlass.BFloat16, cutlass.Float32, (16, 8, 16))
    return cute.make_tiled_mma(op, cute.make_layout((wm, wn, 1)), permutation_mnk=(16 * wm, 16 * wn, 16))


def _ldmatrix_atom():
    return cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4), cutlass.BFloat16)


# --------------------------------------------------------------------------------------------------------------
# 1. routing: counts, padded prefix sum, per-expert (token, slot) lists, M-tile -> expert map
# --------------------------------------------------------------------------------------------------------------
@cute.kernel
def route_kernel(mIds: cute.Tensor, mSorted: cute.Tensor, mTile: cute.Tensor, n: cutlass.Int32,
                 max_tiles: cutlass.Int32):
    tid, _, _ = cute.arch.thread_idx()
    smem = cutlass.utils.SmemAllocator()
    sCnt = smem.allocate_tensor(cutlass.Int32, cute.make_layout(E), 16)
    sStart = smem.allocate_tensor(cutlass.Int32, cute.make_layout(E + 1), 16)
    sCur = smem.allocate_tensor(cutlass.Int32, cute.make_layout(E), 16)

    if tid < E:
        sCnt[tid] = cutlass.Int32(0)
    cute.arch.sync_threads()

    total = n * TOPK
    # per-expert row counts
    for i in cutlass.range(tid, total, ROUTE_THREADS):
        e = mIds[i]
        if e >= 0:
            if e < E:
                cute.arch.atomic_add(sCnt.iterator + e, cutlass.Int32(1))
    cute.arch.sync_threads()

    # exclusive prefix sum, each expert's segment padded up to a multiple of BLOCK_M
    if tid == 0:
        run = cutlass.Int32(0)
        for e in cutlass.range(E):
            sStart[e] = run
            run = run + (sCnt[e] + (BM - 1)) // BM * BM
        sStart[E] = run
    cute.arch.sync_threads()

    if tid < E:
        seg_begin = sStart[tid]
        seg_end = sStart[tid + 1]
        sCur[tid] = seg_begin
        for r in cutlass.range(seg_begin + sCnt[tid], seg_end):   # padding rows
            mSorted[r] = cutlass.Int32(-1)
        for t in cutlass.range(seg_begin // BM, seg_end // BM):   # M tiles of this expert
            mTile[t] = tid
    used_tiles = sStart[E] // BM
    for t in cutlass.range(used_tiles + tid, max_tiles, ROUTE_THREADS):
        mTile[t] = cutlass.Int32(-1)
    cute.arch.sync_threads()

    # per-expert list of pair ids p = token * 8 + slot (order inside an expert is irrelevant to the arithmetic)
    for i in cutlass.range(tid, total, ROUTE_THREADS):
        e = mIds[i]
        if e >= 0:
            if e < E:
                pos = cute.arch.atomic_add(sCur.iterator + e, cutlass.Int32(1))
                mSorted[pos] = i


def _fc1_issue_loads(tiled_g2s, tAsA, tAcA, tAgDummy, sTok, mX, tBgBg, tBsBg, tBgBu, tBsBu, k, slot):
    """cp.async this thread's share of FC1 K tile k (gathered x rows + gate rows + up rows) into ring slot `slot`."""
    for m in range(cute.size(tAsA, mode=[1])):
        crd = tAcA[(0, 0), m, 0]
        row_tok = sTok[crd[0]]
        src_ptr = mX[row_tok, k * CHUNKS_PER_ROW + crd[1] // 8, None].iterator
        src = cute.make_tensor(src_ptr, tAgDummy[None, m, 0].layout)
        cute.copy(tiled_g2s, src, tAsA[None, m, 0, slot])
    cute.copy(tiled_g2s, tBgBg[None, None, None, k], tBsBg[None, None, None, slot])
    cute.copy(tiled_g2s, tBgBu[None, None, None, k], tBsBu[None, None, None, slot])


def _fc1_mma_tile(tiled_mma, s2r_A, s2r_B, tXsA, tXrA, tXsBg, tXrBg, tXsBu, tXrBu, tCrA, tCrBg, tCrBu, accG, accU,
                  rs, release_bar):
    """ldmatrix + mma.sync over ring slot rs (K2's per-kb order). The slot is released on its empty mbarrier right
    after this thread's last ldmatrix read of it, before the last MMAs."""
    for kb in range(BK // 16):
        cute.copy(s2r_A, tXsA[None, None, kb, rs], tXrA[None, None, kb])
        cute.copy(s2r_B, tXsBg[None, None, kb, rs], tXrBg[None, None, kb])
        cute.copy(s2r_B, tXsBu[None, None, kb, rs], tXrBu[None, None, kb])
        if kb == BK // 16 - 1:
            cute.arch.mbarrier_arrive(release_bar)
        cute.gemm(tiled_mma, accG, tCrA[None, None, kb], tCrBg[None, None, kb], accG)
        cute.gemm(tiled_mma, accU, tCrA[None, None, kb], tCrBu[None, None, kb], accU)


def _fc2_issue_loads(tiled_g2s, tAgA, tAsA, tBgB, tBsB, k, slot):
    """cp.async this thread's share of FC2 K tile k (intermediate rows + w2 rows) into ring slot `slot`."""
    cute.copy(tiled_g2s, tAgA[None, None, None, k], tAsA[None, None, None, slot])
    cute.copy(tiled_g2s, tBgB[None, None, None, k], tBsB[None, None, None, slot])


def _fc2_mma_tile(tiled_mma, s2r_A, s2r_B, tXsA, tXrA, tXsB, tXrB, tCrA, tCrB, acc, rs, release_bar):
    """FC2 counterpart of _fc1_mma_tile."""
    for kb in range(BK // 16):
        cute.copy(s2r_A, tXsA[None, None, kb, rs], tXrA[None, None, kb])
        cute.copy(s2r_B, tXsB[None, None, kb, rs], tXrB[None, None, kb])
        if kb == BK // 16 - 1:
            cute.arch.mbarrier_arrive(release_bar)
        cute.gemm(tiled_mma, acc, tCrA[None, None, kb], tCrB[None, None, kb], acc)


def _init_ring_barriers(smem):
    """Allocate full[0..STAGES) and empty[0..STAGES) mbarriers in shared memory; returns (full_bar, empty_bar).
    Initialisation is done by the caller (thread 0) so it can sit inside a dynamic branch."""
    sBar = smem.allocate_tensor(cutlass.Int64, cute.make_layout(2 * STAGES), 8)
    return sBar.iterator, sBar.iterator + STAGES


# --------------------------------------------------------------------------------------------------------------
# 2. FC1: gathered x rows @ [gate | up] tile of w13[e]^T, silu(gate) * up -> bf16 intermediate (sorted rows)
# --------------------------------------------------------------------------------------------------------------
@cute.kernel
def fc1_kernel(mX: cute.Tensor, mW13: cute.Tensor, mSorted: cute.Tensor, mTile: cute.Tensor, mInter: cute.Tensor,
               num_threads: cutlass.Constexpr, warps_m: cutlass.Constexpr, warps_n: cutlass.Constexpr):
    tid, _, _ = cute.arch.thread_idx()
    bm, bn, _ = cute.arch.block_idx()
    e = mTile[bm]
    if e >= 0:
        smem = cutlass.utils.SmemAllocator()
        sA = smem.allocate_tensor(cutlass.BFloat16, _smem_layout(BM), 128)
        sBg = smem.allocate_tensor(cutlass.BFloat16, _smem_layout(HALF_N), 128)
        sBu = smem.allocate_tensor(cutlass.BFloat16, _smem_layout(HALF_N), 128)
        sTok = smem.allocate_tensor(cutlass.Int32, cute.make_layout(BM), 16)
        full_bar, empty_bar = _init_ring_barriers(smem)
        if tid == 0:
            for s in cutlass.range_constexpr(STAGES):
                cute.arch.mbarrier_init(full_bar + s, num_threads)    # one cp.async.mbarrier.arrive.noinc per thread
                cute.arch.mbarrier_init(empty_bar + s, num_threads)   # one release arrive per thread
            cute.arch.mbarrier_init_fence()

        # token of each of the tile's 128 sorted rows (padding rows read token 0; their results are never used)
        if cutlass.const_expr(num_threads == BM):
            p = mSorted[bm * BM + tid]
            tok = cutlass.Int32(0)
            if p >= 0:
                tok = p // TOPK
            sTok[tid] = tok
        else:
            if tid < BM:
                p = mSorted[bm * BM + tid]
                tok = cutlass.Int32(0)
                if p >= 0:
                    tok = p // TOPK
                sTok[tid] = tok
        cute.arch.sync_threads()   # row ids and mbarrier inits visible to every thread (the only block barrier)

        tiled_g2s = _g2s_tiled_copy(num_threads)
        thr_g2s = tiled_g2s.get_slice(tid)

        # A: gathered rows. The smem side is partitioned as usual; the gmem side is one 16 B row chunk per copy.
        tAsA = thr_g2s.partition_D(sA)                                        # ((8,1), 2, 1, STAGES)
        tAcA = thr_g2s.partition_S(cute.make_identity_tensor((BM, BK)))       # (row, k) of each copy
        gDummy = cute.make_tensor(mX.iterator, cute.make_layout((BM, BK), stride=(0, 1)))
        tAgDummy = thr_g2s.partition_S(gDummy)                                # layout of one 16 B chunk

        # B: gate rows [64*bn, 64*bn + 64) and up rows [512 + 64*bn, ...) of w13[e]
        gBg = cute.local_tile(mW13[e, None, None], (HALF_N, BK), (bn, None))
        gBu = cute.local_tile(mW13[e, None, None], (HALF_N, BK), (bn + FC1_N_TILES, None))
        tBgBg = thr_g2s.partition_S(gBg)                                      # (CPY, 1, 1, FC1_K_TILES)
        tBsBg = thr_g2s.partition_D(sBg)                                      # (CPY, 1, 1, STAGES)
        tBgBu = thr_g2s.partition_S(gBu)
        tBsBu = thr_g2s.partition_D(sBu)

        # MMA partitions (register fragments cover one BK slab; the stage is selected at ldmatrix time)
        tiled_mma = _tiled_mma((warps_m, warps_n))
        thr_mma = tiled_mma.get_slice(tid)
        gI = cute.local_tile(mInter, (BM, HALF_N), (bm, bn))
        tCgI = thr_mma.partition_C(gI)
        tCrA = tiled_mma.make_fragment_A(thr_mma.partition_A(sA[None, None, 0]))
        tCrBg = tiled_mma.make_fragment_B(thr_mma.partition_B(sBg[None, None, 0]))
        tCrBu = tiled_mma.make_fragment_B(thr_mma.partition_B(sBu[None, None, 0]))
        accG = tiled_mma.make_fragment_C(tCgI)
        accU = tiled_mma.make_fragment_C(tCgI)
        accG.fill(0.0)
        accU.fill(0.0)

        s2r_A = cute.make_tiled_copy_A(_ldmatrix_atom(), tiled_mma)
        s2r_B = cute.make_tiled_copy_B(_ldmatrix_atom(), tiled_mma)
        thr_s2r_A = s2r_A.get_slice(tid)
        thr_s2r_B = s2r_B.get_slice(tid)
        tXsA = thr_s2r_A.partition_S(sA)                                      # (CPY, M, K, STAGES)
        tXrA = thr_s2r_A.retile(tCrA)
        tXsBg = thr_s2r_B.partition_S(sBg)
        tXrBg = thr_s2r_B.retile(tCrBg)
        tXsBu = thr_s2r_B.partition_S(sBu)
        tXrBu = thr_s2r_B.retile(tCrBu)

        # prologue: K tiles 0 .. STAGES-2 into slots 0 .. STAGES-2, each announced on its full barrier
        for s in cutlass.range_constexpr(STAGES - 1):
            _fc1_issue_loads(tiled_g2s, tAsA, tAcA, tAgDummy, sTok, mX, tBgBg, tBsBg, tBgBu, tBsBu, s, s)
            cute.arch.cp_async_mbarrier_arrive_noinc(full_bar + s)

        for kt in cutlass.range(FC1_K_TILES):
            # refill first: K tile kt+STAGES-1 goes into the slot tile kt-1 used, once every thread has released it
            nk = kt + (STAGES - 1)
            if nk < FC1_K_TILES:
                ws = nk % STAGES
                ok = cute.arch.mbarrier_try_wait(empty_bar + ws, ((nk // STAGES) & 1) ^ 1)
                while not ok:
                    ok = cute.arch.mbarrier_try_wait(empty_bar + ws, ((nk // STAGES) & 1) ^ 1)
                _fc1_issue_loads(tiled_g2s, tAsA, tAcA, tAgDummy, sTok, mX, tBgBg, tBsBg, tBgBu, tBsBu, nk, ws)
                cute.arch.cp_async_mbarrier_arrive_noinc(full_bar + ws)

            # wait until every thread's copies of tile kt have landed, then ldmatrix + mma.sync on its slot
            rs = kt % STAGES
            ok = cute.arch.mbarrier_try_wait(full_bar + rs, (kt // STAGES) & 1)
            while not ok:
                ok = cute.arch.mbarrier_try_wait(full_bar + rs, (kt // STAGES) & 1)
            _fc1_mma_tile(tiled_mma, s2r_A, s2r_B, tXsA, tXrA, tXsBg, tXrBg, tXsBu, tXrBu, tCrA, tCrBg, tCrBu,
                          accG, accU, rs, empty_bar + rs)

        # epilogue: silu(gate) * up, rounded once to bf16 (as vLLM does before FC2)
        g = accG.load()
        u = accU.load()
        act = g / (1.0 + cute.math.exp(-g)) * u
        tCrO = cute.make_rmem_tensor(accG.layout, cutlass.BFloat16)
        tCrO.store(act.to(cutlass.BFloat16))
        cute.autovec_copy(tCrO, tCgI)


# --------------------------------------------------------------------------------------------------------------
# 3. FC2: intermediate rows @ w2[e]^T tile -> per-(token, slot) rows (bf16)
# --------------------------------------------------------------------------------------------------------------
@cute.kernel
def fc2_kernel(mInter: cute.Tensor, mW2: cute.Tensor, mSorted: cute.Tensor, mTile: cute.Tensor, mSlot: cute.Tensor,
               num_threads: cutlass.Constexpr, warps_m: cutlass.Constexpr, warps_n: cutlass.Constexpr):
    tid, _, _ = cute.arch.thread_idx()
    bm, bn, _ = cute.arch.block_idx()
    e = mTile[bm]
    if e >= 0:
        smem = cutlass.utils.SmemAllocator()
        sA = smem.allocate_tensor(cutlass.BFloat16, _smem_layout(BM), 128)
        sB = smem.allocate_tensor(cutlass.BFloat16, _smem_layout(BN), 128)
        sPair = smem.allocate_tensor(cutlass.Int32, cute.make_layout(BM), 16)
        full_bar, empty_bar = _init_ring_barriers(smem)
        if tid == 0:
            for s in cutlass.range_constexpr(STAGES):
                cute.arch.mbarrier_init(full_bar + s, num_threads)
                cute.arch.mbarrier_init(empty_bar + s, num_threads)
            cute.arch.mbarrier_init_fence()

        if cutlass.const_expr(num_threads == BM):
            sPair[tid] = mSorted[bm * BM + tid]
        else:
            if tid < BM:
                sPair[tid] = mSorted[bm * BM + tid]
        cute.arch.sync_threads()   # pair ids and mbarrier inits visible to every thread (the only block barrier)

        tiled_g2s = _g2s_tiled_copy(num_threads)
        thr_g2s = tiled_g2s.get_slice(tid)
        gA = cute.local_tile(mInter, (BM, BK), (bm, None))                 # (128, BK, FC2_K_TILES)
        gB = cute.local_tile(mW2[e, None, None], (BN, BK), (bn, None))      # (128, BK, FC2_K_TILES)
        tAgA = thr_g2s.partition_S(gA)
        tAsA = thr_g2s.partition_D(sA)                                     # (CPY, 2, 1, STAGES)
        tBgB = thr_g2s.partition_S(gB)
        tBsB = thr_g2s.partition_D(sB)

        tiled_mma = _tiled_mma((warps_m, warps_n))
        thr_mma = tiled_mma.get_slice(tid)
        cC = cute.make_identity_tensor((BM, BN))
        tCcC = thr_mma.partition_C(cC)
        tCrA = tiled_mma.make_fragment_A(thr_mma.partition_A(sA[None, None, 0]))
        tCrB = tiled_mma.make_fragment_B(thr_mma.partition_B(sB[None, None, 0]))
        acc = tiled_mma.make_fragment_C(tCcC.shape)
        acc.fill(0.0)

        s2r_A = cute.make_tiled_copy_A(_ldmatrix_atom(), tiled_mma)
        s2r_B = cute.make_tiled_copy_B(_ldmatrix_atom(), tiled_mma)
        thr_s2r_A = s2r_A.get_slice(tid)
        thr_s2r_B = s2r_B.get_slice(tid)
        tXsA = thr_s2r_A.partition_S(sA)
        tXrA = thr_s2r_A.retile(tCrA)
        tXsB = thr_s2r_B.partition_S(sB)
        tXrB = thr_s2r_B.retile(tCrB)

        # prologue: K tiles 0 .. STAGES-2, each announced on its full barrier
        for s in cutlass.range_constexpr(STAGES - 1):
            _fc2_issue_loads(tiled_g2s, tAgA, tAsA, tBgB, tBsB, s, s)
            cute.arch.cp_async_mbarrier_arrive_noinc(full_bar + s)

        for kt in cutlass.range(FC2_K_TILES):
            nk = kt + (STAGES - 1)
            if nk < FC2_K_TILES:
                ws = nk % STAGES
                ok = cute.arch.mbarrier_try_wait(empty_bar + ws, ((nk // STAGES) & 1) ^ 1)
                while not ok:
                    ok = cute.arch.mbarrier_try_wait(empty_bar + ws, ((nk // STAGES) & 1) ^ 1)
                _fc2_issue_loads(tiled_g2s, tAgA, tAsA, tBgB, tBsB, nk, ws)
                cute.arch.cp_async_mbarrier_arrive_noinc(full_bar + ws)
            rs = kt % STAGES
            ok = cute.arch.mbarrier_try_wait(full_bar + rs, (kt // STAGES) & 1)
            while not ok:
                ok = cute.arch.mbarrier_try_wait(full_bar + rs, (kt // STAGES) & 1)
            _fc2_mma_tile(tiled_mma, s2r_A, s2r_B, tXsA, tXrA, tXsB, tXrB, tCrA, tCrB, acc, rs, empty_bar + rs)

        # epilogue: row r of the tile is pair p = sPair[r]; padding rows (p = -1) are dropped
        accB = cute.make_rmem_tensor(acc.layout, cutlass.BFloat16)
        accB.store(acc.load().to(cutlass.BFloat16))
        for i in cutlass.range_constexpr(cute.size(accB)):
            crd = tCcC[i]
            pr = sPair[crd[0]]
            if pr >= 0:
                mSlot[pr, bn * BN + crd[1]] = accB[i]


# --------------------------------------------------------------------------------------------------------------
# 4. finalize: weighted sum of the 8 slots in fixed slot order (fp32), one bf16 rounding
# --------------------------------------------------------------------------------------------------------------
@cute.kernel
def finalize_kernel(mSlot: cute.Tensor, mTw: cute.Tensor, mIds: cute.Tensor, mOut: cute.Tensor):
    tid, _, _ = cute.arch.thread_idx()
    t, _, _ = cute.arch.block_idx()
    for j in cutlass.range_constexpr(H // FIN_THREADS):
        h = tid + FIN_THREADS * j
        acc = cutlass.Float32(0.0)
        for k in cutlass.range_constexpr(TOPK):
            if mIds[t * TOPK + k] >= 0:
                acc = acc + mTw[t, k] * mSlot[t * TOPK + k, h].to(cutlass.Float32)
        mOut[t, h] = acc.to(cutlass.BFloat16)


# --------------------------------------------------------------------------------------------------------------
# host-side launch plan (compiled once; n and max_tiles are runtime arguments)
# --------------------------------------------------------------------------------------------------------------
@cute.jit
def moe_forward(x_ptr: cute.Pointer, w13_ptr: cute.Pointer, w2_ptr: cute.Pointer, tw_ptr: cute.Pointer,
                ids_ptr: cute.Pointer, out_ptr: cute.Pointer, sorted_ptr: cute.Pointer, tile_ptr: cute.Pointer,
                inter_ptr: cute.Pointer, slot_ptr: cute.Pointer, n: cutlass.Int32, max_tiles: cutlass.Int32,
                stream: cuda.CUstream):
    cap = max_tiles * BM
    mIds = cute.make_tensor(ids_ptr, cute.make_layout(n * TOPK))
    mTw = cute.make_tensor(tw_ptr, cute.make_layout((n, TOPK), stride=(TOPK, 1)))
    mX = cute.make_tensor(x_ptr, cute.make_layout((n, H // 8, 8), stride=(H, 8, 1)))    # rows as 16 B chunks
    mW13 = cute.make_tensor(w13_ptr, cute.make_layout((E, 2 * I, H), stride=(2 * I * H, H, 1)))
    mW2 = cute.make_tensor(w2_ptr, cute.make_layout((E, H, I), stride=(H * I, I, 1)))
    mSorted = cute.make_tensor(sorted_ptr, cute.make_layout(cap))
    mTile = cute.make_tensor(tile_ptr, cute.make_layout(max_tiles))
    mInter = cute.make_tensor(inter_ptr, cute.make_layout((cap, I), stride=(I, 1)))
    mSlot = cute.make_tensor(slot_ptr, cute.make_layout((n * TOPK, H), stride=(H, 1)))
    mOut = cute.make_tensor(out_ptr, cute.make_layout((n, H), stride=(H, 1)))

    route_kernel(mIds, mSorted, mTile, n, max_tiles).launch(
        grid=[1, 1, 1], block=[ROUTE_THREADS, 1, 1], smem=4096, stream=stream)
    fc1_kernel(mX, mW13, mSorted, mTile, mInter, FC1_THREADS, FC1_WARPS[0], FC1_WARPS[1]).launch(
        grid=[max_tiles, FC1_N_TILES, 1], block=[FC1_THREADS, 1, 1], smem=GEMM_SMEM_BYTES, stream=stream,
        min_blocks_per_mp=FC1_MIN_BLOCKS)
    fc2_kernel(mInter, mW2, mSorted, mTile, mSlot, FC2_THREADS, FC2_WARPS[0], FC2_WARPS[1]).launch(
        grid=[max_tiles, FC2_N_TILES, 1], block=[FC2_THREADS, 1, 1], smem=GEMM_SMEM_BYTES, stream=stream,
        min_blocks_per_mp=FC2_MIN_BLOCKS)
    finalize_kernel(mSlot, mTw, mIds, mOut).launch(
        grid=[n, 1, 1], block=[FIN_THREADS, 1, 1], stream=stream)


def _ptr(t: torch.Tensor, dtype):
    return make_ptr(dtype, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)


def _aligned(t: torch.Tensor) -> torch.Tensor:
    t = t.contiguous()
    return t if t.data_ptr() % 16 == 0 else t.clone()


_COMPILED = {}   # one compiled launch plan per device; n is a runtime argument (no per-n JIT)


class Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor, w13: torch.Tensor, w2: torch.Tensor, topk_weights: torch.Tensor,
                topk_ids: torch.Tensor) -> torch.Tensor:
        n = x.shape[0]
        dev = x.device
        x = _aligned(x)
        w13 = _aligned(w13)
        w2 = _aligned(w2)
        if topk_weights.dtype != torch.float32 or topk_ids.dtype != torch.int32:
            raise TypeError("contract: topk_weights float32, topk_ids int32")
        tw = _aligned(topk_weights)
        ids = _aligned(topk_ids)

        max_tiles = (TOPK * n + BM - 1) // BM + E      # upper bound on sum_e ceil(rows_e / BM); depends only on n
        cap = max_tiles * BM
        out = torch.empty(n, H, dtype=torch.bfloat16, device=dev)
        sorted_rows = torch.empty(cap, dtype=torch.int32, device=dev)
        tile_expert = torch.empty(max_tiles, dtype=torch.int32, device=dev)
        inter = torch.empty(cap, I, dtype=torch.bfloat16, device=dev)
        slot = torch.empty(n * TOPK, H, dtype=torch.bfloat16, device=dev)

        args = (
            _ptr(x, cutlass.BFloat16), _ptr(w13, cutlass.BFloat16), _ptr(w2, cutlass.BFloat16),
            _ptr(tw, cutlass.Float32), _ptr(ids, cutlass.Int32), _ptr(out, cutlass.BFloat16),
            _ptr(sorted_rows, cutlass.Int32), _ptr(tile_expert, cutlass.Int32), _ptr(inter, cutlass.BFloat16),
            _ptr(slot, cutlass.BFloat16), cutlass.Int32(n), cutlass.Int32(max_tiles),
            cuda.CUstream(torch.cuda.current_stream(dev).cuda_stream),
        )
        key = dev.index if dev.index is not None else torch.cuda.current_device()
        compiled = _COMPILED.get(key)
        if compiled is None:
            compiled = cute.compile(moe_forward, *args)
            _COMPILED[key] = compiled
        compiled(*args)
        return out
