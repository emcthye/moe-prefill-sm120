"""Qwen4-35B-A3B routed-expert MoE, prefill (BF16) -- step K5b: K4a (K3a with the finalize pass fused into FC2 by a
deterministic "last arriver sums" epilogue) with a shorter epilogue critical path (see "Step K5b" below).

  out[t] = sum_k topk_weights[t, k] * ( w2[e] @ ( silu(w13[e, :512] @ x[t]) * (w13[e, 512:] @ x[t]) ) ),  e = topk_ids[t, k]

Every GPU computation below is a self-authored CuTe DSL kernel (nvidia-cutlass-dsl 4.8.0). torch is used only to
allocate the output and scratch buffers and to read the current CUDA stream; no torch math runs in forward().

Kernels launched per call (all on the current stream, one compiled launch plan for every n):
  1. route_kernel     block 0 (1024 threads): K3a's routing, unchanged. Per-expert row counts (shared-memory
                      atomics), their exclusive prefix sum padded to a multiple of ROW_GRANULE = 32 rows, the
                      per-expert list of pair ids p = token * 8 + slot (sorted by expert, padding rows = -1), and the
                      M-tile map: tile t -> (first sorted row, expert, row class) packed in one int32 (-1 = no work).
                      Blocks 1 .. ceil(n / 1024) (K4a): one thread per token sets the token's 16 arrival counters
                      cnt[t, bn] = 8 - (valid slots of t) (and zeroes the output row of a token with no valid slot).
  2. fc1_kernel       grid (max_m_tiles, 8), unchanged. Gathers its token rows straight from x by index, multiplies
                      by the matching 64 gate rows and 64 up rows of w13[e] (two accumulators), applies silu(gate) * up
                      in the epilogue and writes the bf16 intermediate in sorted-row order.
  3. fc2_kernel       grid (max_m_tiles, 16). intermediate @ w2[e]^T for the tile's rows; the epilogue writes each
                      row to the per-(token, slot) buffer row p (bf16), skipping padding rows (unchanged), then runs
                      the K4a last-arriver sum below.
  (K3a's finalize_kernel, grid n, is gone.)

Step K4a (one lever: remove the finalize pass's DRAM round trip). After its per-slot stores, every fc2 thread issues
fence.acq_rel.gpu and the block synchronises (release of the tile's 128 x 128 bf16 slot rows). One thread per tile
row then adds 1 to the integer counter cnt[token, bn] (atom.add.relaxed.gpu). The add that returns 7 is the token's
last slot for this N tile: all 8 slot rows of (token, bn) are written and released, so the block compacts those
tokens into shared memory (fence.acq_rel.gpu + barrier as the acquire side) and sums them right away, 16 threads per
token row, each 16 B (8 columns): acc = 0; for k = 0..7: if ids[t, k] >= 0: acc = acc + w[t, k] * float(slot[t, k]);
out = bf16(acc) -- exactly finalize's fp32 expression and slot order, so the output is bitwise equal to K3a. The
8 slot rows were written moments earlier in the same N-tile sweep, so they are read from L2, not DRAM.
Determinism: the integer atomics only decide WHICH block sums a token row, never the values or their order.
Extra buffer: cnt (n x 16 int32 = 64 n bytes), re-initialised by route_kernel on every call (CUDA-graph safe).
fc2's shared memory stays K3a's 49.9 KB launch size (the 16 B list counter fits in its 256 B slack): 2 CTAs / SM.

Step K5b (one lever: the critical path from FC2's last slot store to the block's exit; everything else, including
the 2-byte slot stores, the counter layout, the sum's per-element math and slot order and the discard, is K4a's):
  (a) release by warp 0 only: bar.sync, then ONE fence.acq_rel.gpu in warp 0 (cumulative over every thread's stores
      through bar.sync) instead of a fence in all 128 threads; warp 0 issues all bm_rows counter increments
      (bm_rows / 32 per lane, all issued before any result is consumed: one atomic round trip);
  (b) acquire on the increment itself (atom.acquire.gpu) instead of a second fence in every thread;
  (c) a warp barrier instead of the block barrier before the discard (each discarded line's readers are in the
      discarding thread's half-warp);
  (d) the sum issues the loads of SUM_UNROLL = 4 passes (slot rows, ids, weights) before consuming any, and the weight
      load no longer waits behind the id test: one L2 round trip per 4 passes instead of two per pass.
Per fc2 block, K4a -> K5b: fence.acq_rel.gpu 256 thread executions (8 warp instructions) -> 32 (1 warp instruction);
block barriers in the epilogue 3 -> 2 (+1 warp barrier); global atomics 1 per valid row (unchanged, now from warp 0
with acquire semantics). The memory-model argument is in _last_arriver_sum's docstring.

Mainloop (FC1 and FC2, unchanged from K1/K2): a STAGES-deep cp.async ring global->shared (16 B per copy). A prologue
fills STAGES-1 slots (one commit group per K tile); each K iteration waits for its tile (wait_group STAGES-2), takes
ONE barrier, issues the loads for K tile kt+STAGES-1 into the slot freed by tile kt-1, then runs ldmatrix
shared->registers and mma.sync m16n8k16 BF16->FP32 on tile kt while the later tiles' loads are in flight.
BLOCK_N 128, BLOCK_K 32, STAGES 3, K-major Swizzle<2,3,3> shared-memory tiles (bank-conflict free ldmatrix and
16 B cp.async stores); 3 x (128 + 128) x 32 bf16 = 48 KiB of ring + 512 B of row ids per CTA, 2 CTAs per SM.

Step K3a (one lever: M-tile granularity per expert). K2 padded every expert's row segment to a multiple of 128 and
both GEMMs multiplied the padding rows (real routing: 2.16x the real rows at n = 2048, 1.28x at 7646). Now an expert
with c rows gets floor(c / 128) full 128-row tiles plus, when r = c mod 128 > 0, ONE remainder tile of
roundup(r, 32) rows (class 32, 64 or 96; r > 96 keeps a 128-row tile). The tile count per expert is unchanged
(ceil(c / 128)), so every tile still streams the same weight slice once (same L2 -> SM weight traffic as K2); only
the padding rows' MMAs and A loads are dropped: MMA rows issued = roundup(c, 32) per expert. One launch per GEMM
serves all classes: the block reads its tile's class and runs one of four compile-time specialisations of the same
mainloop. 128-row tiles run exactly K2's code (FC1 4 x 2 warps, warp tile 32 x (32 gate + 32 up); FC2 2 x 2 warps,
warp tile 64 x 64). Remainder tiles keep every warp busy with a re-shaped warp grid: FC1 2 (M) x 4 (N) warps, warp
tile (rows / 2) x (16 gate + 16 up); FC2 1 x 4 warps, warp tile rows x 32. Threads per block, BLOCK_N, BLOCK_K, the
ring, the barrier structure, the epilogue math and the per-element K accumulation order are unchanged, so the
output is bitwise equal to K2. Max M tiles = ceil(8n / 128) + 256 depends only on n (as in K2); blocks whose tile
has no expert do nothing. Deterministic: atomics only decide a row's position inside its expert segment.
"""
import torch
import torch.nn as nn

import cutlass
import cutlass.cute as cute
import cutlass.utils
from cutlass.cute.runtime import make_ptr
from cutlass._mlir.dialects import llvm as _llvm
from cutlass._mlir import ir as _ir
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
SUM_THREADS_PER_ROW = BN // 8   # K4a last-arriver sum: 16 threads x 16 B cover one row's 128 columns
SUM_UNROLL = 4                  # K5b: passes of the last-arriver sum whose loads are issued together
DISCARD_SUMMED_ROWS = True      # K4a: discard the summed per-slot rows' L2 lines (no DRAM write-back of dead rows)

# step K3a lever: M-tile granularity. Expert segments are padded to ROW_GRANULE rows (K2: BM); an expert's last tile
# covers roundup(rows mod BM, ROW_GRANULE) rows. Tile map entry = row0 * TILE_ROW_MULT + expert * 4 + class code,
# class code = tile rows / ROW_GRANULE - 1 (0: 32, 1: 64, 2: 96, 3: 128 rows).
ROW_GRANULE = 32
TILE_ROW_MULT = 1024
FC1_SMALL_WARPS = (2, 4)   # remainder tiles: warp tile (rows / 2) x (16 gate + 16 up), 256 threads as in K2
FC2_SMALL_WARPS = (1, 4)   # remainder tiles: warp tile rows x 32, 128 threads as in K2

CHUNKS_PER_ROW = BK // 8                   # 16 B chunks per K-major smem row
SWIZZLE_BITS = {16: 1, 32: 2, 64: 3}[BK]   # Swizzle<B,3,3>: B = log2(chunks per row)

# dynamic shared memory per GEMM CTA: STAGES x (A 128xBK + B 128xBK) bf16 tiles + 128 row ids (+ alignment slack).
# 3 x 16 KiB + 512 B + 256 B = 49920 B; two CTAs (+1 KiB reserved each) fit in the SM's 100 KiB.
GEMM_SMEM_BYTES = STAGES * (BM + BN) * BK * 2 + BM * 4 + 256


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


def _a_copy_threads(bm_rows: int, num_threads: int) -> int:
    """Threads issuing the A-tile cp.async copies: all of them when (threads / 4) rows per step divide the tile,
    else 128 threads (32 rows per step), e.g. 32- and 96-row tiles at 256 threads."""
    return num_threads if bm_rows % (num_threads // CHUNKS_PER_ROW) == 0 else 32 * CHUNKS_PER_ROW


# --------------------------------------------------------------------------------------------------------------
# 1. routing: counts, padded prefix sum, per-expert (token, slot) lists, M-tile map (row0, expert, row class)
# --------------------------------------------------------------------------------------------------------------
@cute.kernel
def route_kernel(mIds: cute.Tensor, mSorted: cute.Tensor, mTile: cute.Tensor, mCnt: cute.Tensor, mOutV: cute.Tensor,
                 n: cutlass.Int32, max_tiles: cutlass.Int32):
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    if bid == 0:
        _route_block(mIds, mSorted, mTile, n, max_tiles, tid)
    else:
        # step K4a: blocks 1.. initialise the arrival counters of the fused FC2 + finalize, one thread per token:
        # cnt[t, bn] = TOPK - (valid slots of t), so the arrival that returns TOPK - 1 is the token's last slot for
        # that N tile. A token with no valid slot gets no FC2 row: its output row is zero (as finalize wrote).
        t = (bid - 1) * ROUTE_THREADS + tid
        if t < n:
            nv = cutlass.Int32(0)
            for k in cutlass.range_constexpr(TOPK):
                if mIds[t * TOPK + k] >= 0:
                    nv = nv + 1
            init = cute.make_rmem_tensor(cute.make_layout(FC2_N_TILES), cutlass.Int32)
            for j in cutlass.range_constexpr(FC2_N_TILES):
                init[j] = TOPK - nv
            cute.autovec_copy(init, mCnt[t, None])
            if nv == 0:
                zero = cute.make_rmem_tensor(cute.make_layout(8), cutlass.BFloat16)
                for j in cutlass.range_constexpr(8):
                    zero[j] = cutlass.BFloat16(0.0)
                for c in cutlass.range(H // 8):
                    cute.autovec_copy(zero, mOutV[t, c, None])


@cute.jit
def _route_block(mIds: cute.Tensor, mSorted: cute.Tensor, mTile: cute.Tensor, n: cutlass.Int32,
                 max_tiles: cutlass.Int32, tid: cutlass.Int32):
    """K3a's route_kernel body, unchanged (block 0)."""
    smem = cutlass.utils.SmemAllocator()
    sCnt = smem.allocate_tensor(cutlass.Int32, cute.make_layout(E), 16)
    sStart = smem.allocate_tensor(cutlass.Int32, cute.make_layout(E + 1), 16)
    sCur = smem.allocate_tensor(cutlass.Int32, cute.make_layout(E), 16)
    sTStart = smem.allocate_tensor(cutlass.Int32, cute.make_layout(E + 1), 16)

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

    # exclusive prefix sums: rows (each expert's segment padded up to a multiple of ROW_GRANULE; K2: BLOCK_M) and
    # M tiles (ceil(rows / BLOCK_M) per expert, as in K2)
    if tid == 0:
        run = cutlass.Int32(0)
        trun = cutlass.Int32(0)
        for e in cutlass.range(E):
            sStart[e] = run
            sTStart[e] = trun
            c = sCnt[e]
            run = run + (c + (ROW_GRANULE - 1)) // ROW_GRANULE * ROW_GRANULE
            trun = trun + (c + (BM - 1)) // BM
        sStart[E] = run
        sTStart[E] = trun
    cute.arch.sync_threads()

    if tid < E:
        seg_begin = sStart[tid]
        cnt = sCnt[tid]
        seg_end = sStart[tid + 1]
        sCur[tid] = seg_begin
        for r in cutlass.range(seg_begin + cnt, seg_end):   # padding rows
            mSorted[r] = cutlass.Int32(-1)
        t0 = sTStart[tid]
        for j in cutlass.range(sTStart[tid + 1] - t0):    # M tiles of this expert: full 128-row tiles, then the rest
            left = cnt - j * BM
            rows = cutlass.Int32(BM)
            if left < BM:
                rows = (left + (ROW_GRANULE - 1)) // ROW_GRANULE * ROW_GRANULE
            mTile[t0 + j] = (seg_begin + j * BM) * TILE_ROW_MULT + tid * 4 + (rows // ROW_GRANULE - 1)
    used_tiles = sTStart[E]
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


# --------------------------------------------------------------------------------------------------------------
# 2. FC1: gathered x rows @ [gate | up] tile of w13[e]^T, silu(gate) * up -> bf16 intermediate (sorted rows)
# --------------------------------------------------------------------------------------------------------------
def _copy_a_rows(tiled_g2s_a, mX, sTok, tAcA, tAgDummy, tAsA, k_tile, slot):
    """cp.async this thread's 16 B chunks of the gathered A rows for K tile k_tile into ring slot `slot`
    (unrolled at trace time; the gmem side is one 16 B chunk of x row sTok[row])."""
    for m in range(cute.size(tAsA, mode=[1])):
        crd = tAcA[(0, 0), m, 0]
        row_tok = sTok[crd[0]]
        src_ptr = mX[row_tok, k_tile * CHUNKS_PER_ROW + crd[1] // 8, None].iterator
        src = cute.make_tensor(src_ptr, tAgDummy[None, m, 0].layout)
        cute.copy(tiled_g2s_a, src, tAsA[None, m, 0, slot])


@cute.jit
def _fc1_tile(mX: cute.Tensor, mW13: cute.Tensor, mSorted: cute.Tensor, mInter: cute.Tensor, sA128: cute.Tensor,
              sBg: cute.Tensor, sBu: cute.Tensor, sTok: cute.Tensor, e: cutlass.Int32, row0: cutlass.Int32,
              bn: cutlass.Int32, tid: cutlass.Int32, bm_rows: cutlass.Constexpr, num_threads: cutlass.Constexpr,
              warps_m: cutlass.Constexpr, warps_n: cutlass.Constexpr):
    """One FC1 tile: sorted rows [row0, row0 + bm_rows) of expert e, gate/up columns [64 bn, 64 bn + 64).
    The A ring of a smaller tile is a (bm_rows x BK x STAGES) view of the 128-row ring buffer (same base)."""
    sA = cute.make_tensor(sA128.iterator, _smem_layout(bm_rows))

    # token of each of the tile's sorted rows (padding rows read token 0; their results are never used)
    if cutlass.const_expr(num_threads == bm_rows):
        p = mSorted[row0 + tid]
        tok = cutlass.Int32(0)
        if p >= 0:
            tok = p // TOPK
        sTok[tid] = tok
    else:
        if tid < bm_rows:
            p = mSorted[row0 + tid]
            tok = cutlass.Int32(0)
            if p >= 0:
                tok = p // TOPK
            sTok[tid] = tok
    cute.arch.sync_threads()

    tiled_g2s = _g2s_tiled_copy(num_threads)
    thr_g2s = tiled_g2s.get_slice(tid)
    # A copy: num_threads cover (num_threads / 4) rows per step; when that does not divide the tile (32 / 96 rows at
    # 256 threads) the first 128 threads copy A, 32 rows per step (same 16 B cp.async per row chunk).
    a_threads = _a_copy_threads(bm_rows, num_threads)
    tiled_g2s_a = _g2s_tiled_copy(a_threads)
    thr_g2s_a = tiled_g2s_a.get_slice(tid)

    # A: gathered rows. The smem side is partitioned as usual; the gmem side is one 16 B row chunk per copy.
    tAsA = thr_g2s_a.partition_D(sA)                                      # ((8,1), M, 1, STAGES)
    tAcA = thr_g2s_a.partition_S(cute.make_identity_tensor((bm_rows, BK)))  # (row, k) of each copy
    gDummy = cute.make_tensor(mX.iterator, cute.make_layout((bm_rows, BK), stride=(0, 1)))
    tAgDummy = thr_g2s_a.partition_S(gDummy)                              # layout of one 16 B chunk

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
    mIt = cute.make_tensor(mInter[row0, None].iterator, cute.make_layout((bm_rows, I), stride=(I, 1)))
    gI = cute.local_tile(mIt, (bm_rows, HALF_N), (0, bn))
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

    # prologue: K tiles 0 .. STAGES-2 into slots 0 .. STAGES-2, one commit group per tile
    for s in cutlass.range_constexpr(STAGES - 1):
        if cutlass.const_expr(a_threads == num_threads):
            _copy_a_rows(tiled_g2s_a, mX, sTok, tAcA, tAgDummy, tAsA, s, s)
        else:
            if tid < a_threads:
                _copy_a_rows(tiled_g2s_a, mX, sTok, tAcA, tAgDummy, tAsA, s, s)
        cute.copy(tiled_g2s, tBgBg[None, None, None, s], tBsBg[None, None, None, s])
        cute.copy(tiled_g2s, tBgBu[None, None, None, s], tBsBu[None, None, None, s])
        cute.arch.cp_async_commit_group()

    for kt in cutlass.range(FC1_K_TILES):
        # tile kt has landed (at most STAGES-2 newer groups pending); the barrier also retires tile kt-1's slot
        cute.arch.cp_async_wait_group(STAGES - 2)
        cute.arch.sync_threads()

        # global -> shared: K tile kt+STAGES-1 into the slot tile kt-1 used, in flight during tile kt's MMAs
        nk = kt + (STAGES - 1)
        if nk < FC1_K_TILES:
            ws = nk % STAGES
            if cutlass.const_expr(a_threads == num_threads):
                _copy_a_rows(tiled_g2s_a, mX, sTok, tAcA, tAgDummy, tAsA, nk, ws)
            else:
                if tid < a_threads:
                    _copy_a_rows(tiled_g2s_a, mX, sTok, tAcA, tAgDummy, tAsA, nk, ws)
            cute.copy(tiled_g2s, tBgBg[None, None, None, nk], tBsBg[None, None, None, ws])
            cute.copy(tiled_g2s, tBgBu[None, None, None, nk], tBsBu[None, None, None, ws])
        cute.arch.cp_async_commit_group()   # always commit (possibly empty) so the group count stays uniform

        # shared -> registers -> mma.sync on slot kt % STAGES
        rs = kt % STAGES
        for kb in cutlass.range_constexpr(BK // 16):
            cute.copy(s2r_A, tXsA[None, None, kb, rs], tXrA[None, None, kb])
            cute.copy(s2r_B, tXsBg[None, None, kb, rs], tXrBg[None, None, kb])
            cute.copy(s2r_B, tXsBu[None, None, kb, rs], tXrBu[None, None, kb])
            cute.gemm(tiled_mma, accG, tCrA[None, None, kb], tCrBg[None, None, kb], accG)
            cute.gemm(tiled_mma, accU, tCrA[None, None, kb], tCrBu[None, None, kb], accU)

    # epilogue: silu(gate) * up, rounded once to bf16 (as vLLM does before FC2)
    g = accG.load()
    u = accU.load()
    act = g / (1.0 + cute.math.exp(-g)) * u
    tCrO = cute.make_rmem_tensor(accG.layout, cutlass.BFloat16)
    tCrO.store(act.to(cutlass.BFloat16))
    cute.autovec_copy(tCrO, tCgI)


@cute.kernel
def fc1_kernel(mX: cute.Tensor, mW13: cute.Tensor, mSorted: cute.Tensor, mTile: cute.Tensor, mInter: cute.Tensor,
               num_threads: cutlass.Constexpr, warps_m: cutlass.Constexpr, warps_n: cutlass.Constexpr,
               s_warps_m: cutlass.Constexpr, s_warps_n: cutlass.Constexpr):
    tid, _, _ = cute.arch.thread_idx()
    bm, bn, _ = cute.arch.block_idx()
    tile = mTile[bm]
    if tile >= 0:
        # shared memory is allocated once, sized for a 128-row tile (K2's 49.9 KB); every class uses these buffers
        smem = cutlass.utils.SmemAllocator()
        sA = smem.allocate_tensor(cutlass.BFloat16, _smem_layout(BM), 128)
        sBg = smem.allocate_tensor(cutlass.BFloat16, _smem_layout(HALF_N), 128)
        sBu = smem.allocate_tensor(cutlass.BFloat16, _smem_layout(HALF_N), 128)
        sTok = smem.allocate_tensor(cutlass.Int32, cute.make_layout(BM), 16)
        row0 = tile // TILE_ROW_MULT
        e = (tile // 4) % E
        code = tile % 4                       # tile rows = (code + 1) * ROW_GRANULE
        if code == 3:                         # full 128-row tile: K2's code path (4 x 2 warps)
            _fc1_tile(mX, mW13, mSorted, mInter, sA, sBg, sBu, sTok, e, row0, bn, tid, BM, num_threads,
                      warps_m, warps_n)
        else:                                 # remainder tile: 32 / 64 / 96 rows, 2 x 4 warps
            if code == 0:
                _fc1_tile(mX, mW13, mSorted, mInter, sA, sBg, sBu, sTok, e, row0, bn, tid, ROW_GRANULE,
                          num_threads, s_warps_m, s_warps_n)
            else:
                if code == 1:
                    _fc1_tile(mX, mW13, mSorted, mInter, sA, sBg, sBu, sTok, e, row0, bn, tid, 2 * ROW_GRANULE,
                              num_threads, s_warps_m, s_warps_n)
                else:
                    _fc1_tile(mX, mW13, mSorted, mInter, sA, sBg, sBu, sTok, e, row0, bn, tid, 3 * ROW_GRANULE,
                              num_threads, s_warps_m, s_warps_n)


# --------------------------------------------------------------------------------------------------------------
# 3. FC2: intermediate rows @ w2[e]^T tile -> per-(token, slot) rows (bf16)
# --------------------------------------------------------------------------------------------------------------
@cute.jit
def _fc2_tile(mInter: cute.Tensor, mW2: cute.Tensor, mSorted: cute.Tensor, mSlot: cute.Tensor, mSlotV: cute.Tensor,
              mOutV: cute.Tensor, mTw: cute.Tensor, mIds: cute.Tensor, mCnt: cute.Tensor, sA128: cute.Tensor,
              sB: cute.Tensor, sPair: cute.Tensor, sNum: cute.Tensor, e: cutlass.Int32, row0: cutlass.Int32,
              bn: cutlass.Int32, tid: cutlass.Int32, bm_rows: cutlass.Constexpr, num_threads: cutlass.Constexpr,
              warps_m: cutlass.Constexpr, warps_n: cutlass.Constexpr):
    """One FC2 tile: sorted rows [row0, row0 + bm_rows) of expert e, output columns [128 bn, 128 bn + 128).
    The A ring of a smaller tile is a (bm_rows x BK x STAGES) view of the 128-row ring buffer (same base)."""
    sA = cute.make_tensor(sA128.iterator, _smem_layout(bm_rows))

    if cutlass.const_expr(num_threads == bm_rows):
        sPair[tid] = mSorted[row0 + tid]
    else:
        if tid < bm_rows:
            sPair[tid] = mSorted[row0 + tid]
    cute.arch.sync_threads()

    tiled_g2s = _g2s_tiled_copy(num_threads)
    thr_g2s = tiled_g2s.get_slice(tid)
    mIt = cute.make_tensor(mInter[row0, None].iterator, cute.make_layout((bm_rows, I), stride=(I, 1)))
    gA = cute.local_tile(mIt, (bm_rows, BK), (0, None))                # (rows, BK, FC2_K_TILES)
    gB = cute.local_tile(mW2[e, None, None], (BN, BK), (bn, None))      # (128, BK, FC2_K_TILES)
    tAgA = thr_g2s.partition_S(gA)
    tAsA = thr_g2s.partition_D(sA)                                     # (CPY, rows / 32, 1, STAGES)
    tBgB = thr_g2s.partition_S(gB)
    tBsB = thr_g2s.partition_D(sB)

    tiled_mma = _tiled_mma((warps_m, warps_n))
    thr_mma = tiled_mma.get_slice(tid)
    cC = cute.make_identity_tensor((bm_rows, BN))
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

    # prologue: K tiles 0 .. STAGES-2, one commit group per tile
    for s in cutlass.range_constexpr(STAGES - 1):
        cute.copy(tiled_g2s, tAgA[None, None, None, s], tAsA[None, None, None, s])
        cute.copy(tiled_g2s, tBgB[None, None, None, s], tBsB[None, None, None, s])
        cute.arch.cp_async_commit_group()

    for kt in cutlass.range(FC2_K_TILES):
        cute.arch.cp_async_wait_group(STAGES - 2)
        cute.arch.sync_threads()
        nk = kt + (STAGES - 1)
        if nk < FC2_K_TILES:
            ws = nk % STAGES
            cute.copy(tiled_g2s, tAgA[None, None, None, nk], tAsA[None, None, None, ws])
            cute.copy(tiled_g2s, tBgB[None, None, None, nk], tBsB[None, None, None, ws])
        cute.arch.cp_async_commit_group()
        rs = kt % STAGES
        for kb in cutlass.range_constexpr(BK // 16):
            cute.copy(s2r_A, tXsA[None, None, kb, rs], tXrA[None, None, kb])
            cute.copy(s2r_B, tXsB[None, None, kb, rs], tXrB[None, None, kb])
            cute.gemm(tiled_mma, acc, tCrA[None, None, kb], tCrB[None, None, kb], acc)

    # epilogue: row r of the tile is pair p = sPair[r]; padding rows (p = -1) are dropped
    accB = cute.make_rmem_tensor(acc.layout, cutlass.BFloat16)
    accB.store(acc.load().to(cutlass.BFloat16))
    for i in cutlass.range_constexpr(cute.size(accB)):
        crd = tCcC[i]
        pr = sPair[crd[0]]
        if pr >= 0:
            mSlot[pr, bn * BN + crd[1]] = accB[i]

    _last_arriver_sum(mSlotV, mOutV, mTw, mIds, mCnt, sPair, sNum, bn, tid, bm_rows, num_threads)


def _discard_l2_line(ptr):
    """discard.global.L2 [ptr], 128: invalidate one 128 B L2 line without writing it back (sm_80+)."""
    addr = ptr.toint()
    addr = addr.ir_value() if hasattr(addr, "ir_value") else addr
    _llvm.inline_asm(None, [addr], "discard.global.L2 [$0], 128;", "l", has_side_effects=True)


def _atom_add_acquire_gpu(ptr, val):
    """atom.acquire.gpu.global.add.s32: the counter increment with acquire semantics (no separate acquire fence)."""
    addr = ptr.toint()
    addr = addr.ir_value() if hasattr(addr, "ir_value") else addr
    res = _llvm.inline_asm(_ir.IntegerType.get_signless(32), [addr, cutlass.Int32(val).ir_value()],
                           "atom.acquire.gpu.global.add.s32 $0, [$1], $2;", "=r,l,r,~{memory}",
                           has_side_effects=True)
    return cutlass.Int32(res)


def _sync_warp():
    """bar.warp.sync with the full mask (all 32 lanes; memory ordering among them, as bar.sync gives a CTA)."""
    _llvm.inline_asm(None, [], "bar.warp.sync 0xffffffff;", "~{memory}", has_side_effects=True)


@cute.jit
def _last_arriver_sum(mSlotV: cute.Tensor, mOutV: cute.Tensor, mTw: cute.Tensor, mIds: cute.Tensor,
                      mCnt: cute.Tensor, sPair: cute.Tensor, sNum: cute.Tensor, bn: cutlass.Int32,
                      tid: cutlass.Int32, bm_rows: cutlass.Constexpr, num_threads: cutlass.Constexpr):
    """Step K4a: publish this tile's per-slot rows (columns [128 bn, 128 bn + 128)) and, for every token whose
    TOPK slots are now all written for this N tile, sum them here (finalize's exact fp32 math, slot order 0..7).

    Step K5b (one lever: the epilogue's synchronisation). K4a ran fence.acq_rel.gpu in all 128 threads before and
    after the arrivals. Now warp 0 alone releases and arrives for the whole tile:
      B1 (bar.sync) -> warp 0: ONE fence.acq_rel.gpu, then all bm_rows counter increments as atom.acquire.gpu
      (bm_rows / 32 per lane, every atomic issued before any result is consumed) -> compaction -> B2.
    PTX memory-model argument. Release: every thread's slot stores precede B1 in program order; bar.sync
    synchronizes the CTA's threads, so those stores precede warp 0's fence in base causality order; the fence
    followed in the same lane by a strong write (the atom's write) is a release pattern, which is therefore
    cumulative over the whole block's stores (the pattern CUTLASS's semaphore and cooperative-groups grid sync
    rely on). Acquire: the last arriver's atom reads the counter after the other 7 increments (observation order
    runs through the RMW chain of morally strong gpu-scope atomics), so every other block's release pattern
    synchronizes with that atom.acquire (an acquire operation); B2 (bar.sync) then orders it before every thread's
    slot-row loads. Hence each slot store precedes the summing loads in causality order and they read its value.
    Determinism is unchanged: the atomics only decide WHICH block sums a token row, never the values or their
    order."""
    # 1. release: every thread's slot stores precede B1; warp 0's single fence after B1 releases all of them
    nr = bm_rows // 32                          # rows per warp-0 lane (bm_rows is a multiple of 32)
    is_w0 = tid < 32
    prs = cute.make_rmem_tensor(cute.make_layout(nr), cutlass.Int32)
    if is_w0:
        for i in cutlass.range_constexpr(nr):
            prs[i] = sPair[tid + 32 * i]
    if tid == 0:
        sNum[0] = cutlass.Int32(0)
    cute.arch.sync_threads()                    # B1
    # 2. arrive: one integer increment per (token, N tile); the increment returning TOPK - 1 is the last slot.
    #    Last tokens are compacted into sPair (warp 0 read its entries before B1); a token occurs at most once per
    #    tile (its TOPK experts are distinct), and list order never changes any value.
    if is_w0:
        cute.arch.fence_acq_rel_gpu()           # release (cumulative through B1)
        olds = cute.make_rmem_tensor(cute.make_layout(nr), cutlass.Int32)
        for i in cutlass.range_constexpr(nr):   # issue every atomic first: one round trip, not nr
            olds[i] = cutlass.Int32(-1)
            if prs[i] >= 0:
                olds[i] = _atom_add_acquire_gpu(mCnt.iterator + (prs[i] // TOPK) * FC2_N_TILES + bn, 1)
        # 3. acquire: each increment is atom.acquire.gpu, so no acquire fence; B2 extends it to every thread
        for i in cutlass.range_constexpr(nr):
            if olds[i] == TOPK - 1:
                pos = cute.arch.atomic_add(sNum.iterator, cutlass.Int32(1))
                sPair[pos] = prs[i] // TOPK
    cute.arch.sync_threads()                    # B2
    # 4. sum: 16 threads per token row (16 B = 8 columns each), num_threads / 16 rows per pass.
    #    K5b (d): every load of SUM_UNROLL passes (slot rows, ids, routing weights) is issued before any is consumed,
    #    and the weight load no longer waits behind the id test, so a block pays one L2 round trip per SUM_UNROLL
    #    passes instead of two per pass. Each output element is the same expression in the same slot order as K4a:
    #    acc = 0; for k = 0..7: if ids[t, k] >= 0: acc = acc + w[t, k] * float(slot[t, k]); out = bf16(acc).
    nl = sNum[0]
    c = tid % SUM_THREADS_PER_ROW
    chunk = bn * SUM_THREADS_PER_ROW + c
    rpp = num_threads // SUM_THREADS_PER_ROW             # token rows per pass
    for j0 in cutlass.range(tid // SUM_THREADS_PER_ROW, nl, rpp * SUM_UNROLL):
        ts = cute.make_rmem_tensor(cute.make_layout(SUM_UNROLL), cutlass.Int32)
        vals = cute.make_rmem_tensor(cute.make_layout((SUM_UNROLL, TOPK, 8), stride=(TOPK * 8, 8, 1)),
                                     cutlass.BFloat16)
        wts = cute.make_rmem_tensor(cute.make_layout((SUM_UNROLL, TOPK), stride=(TOPK, 1)), cutlass.Float32)
        eids = cute.make_rmem_tensor(cute.make_layout((SUM_UNROLL, TOPK), stride=(TOPK, 1)), cutlass.Int32)
        for u in cutlass.range_constexpr(SUM_UNROLL):
            if j0 + u * rpp < nl:
                t = sPair[j0 + u * rpp]
                ts[u] = t
                for k in cutlass.range_constexpr(TOPK):
                    cute.autovec_copy(mSlotV[t * TOPK + k, chunk, None], vals[u, k, None])
                    eids[u, k] = mIds[t * TOPK + k]
                    wts[u, k] = mTw[t, k]
        for u in cutlass.range_constexpr(SUM_UNROLL):
            if j0 + u * rpp < nl:
                res = cute.make_rmem_tensor(cute.make_layout(8), cutlass.BFloat16)
                for h in cutlass.range_constexpr(8):
                    acc = cutlass.Float32(0.0)
                    for k in cutlass.range_constexpr(TOPK):
                        if eids[u, k] >= 0:
                            acc = acc + wts[u, k] * vals[u, k, h].to(cutlass.Float32)
                    res[h] = acc.to(cutlass.BFloat16)
                cute.autovec_copy(res, mOutV[ts[u], chunk, None])
    # 5. the summed slot rows are dead: drop their L2 lines without a DRAM write-back (discard.global.L2, 128 B).
    #    Each (slot row, N tile) segment is 256 B = 2 lines owned by this (token, bn) alone; a token row owns
    #    TOPK x 2 = 16 lines. K5b: thread tid discards lines of the rows j = tid // 16 + 8 m it summed itself, and
    #    every reader of row j's lines is a thread of the same half-warp (16 (j mod 8) .. + 15), so a warp barrier
    #    (bar.warp.sync orders memory among its threads) replaces K4a's block barrier here.
    if cutlass.const_expr(DISCARD_SUMMED_ROWS):
        _sync_warp()
        for q in cutlass.range(tid, nl * (2 * TOPK), num_threads):
            t = sPair[q // (2 * TOPK)]
            r = q % (2 * TOPK)
            _discard_l2_line(mSlotV[t * TOPK + r // 2, bn * SUM_THREADS_PER_ROW + (r % 2) * 8, None].iterator)


@cute.kernel
def fc2_kernel(mInter: cute.Tensor, mW2: cute.Tensor, mSorted: cute.Tensor, mTile: cute.Tensor, mSlot: cute.Tensor,
               mSlotV: cute.Tensor, mOutV: cute.Tensor, mTw: cute.Tensor, mIds: cute.Tensor, mCnt: cute.Tensor,
               num_threads: cutlass.Constexpr, warps_m: cutlass.Constexpr, warps_n: cutlass.Constexpr,
               s_warps_m: cutlass.Constexpr, s_warps_n: cutlass.Constexpr):
    tid, _, _ = cute.arch.thread_idx()
    bm, bn, _ = cute.arch.block_idx()
    tile = mTile[bm]
    if tile >= 0:
        smem = cutlass.utils.SmemAllocator()
        sA = smem.allocate_tensor(cutlass.BFloat16, _smem_layout(BM), 128)
        sB = smem.allocate_tensor(cutlass.BFloat16, _smem_layout(BN), 128)
        sPair = smem.allocate_tensor(cutlass.Int32, cute.make_layout(BM), 16)
        sNum = smem.allocate_tensor(cutlass.Int32, cute.make_layout(4), 16)   # K4a: 16 B inside K3a's 256 B slack
        row0 = tile // TILE_ROW_MULT
        e = (tile // 4) % E
        code = tile % 4
        if code == 3:                         # full 128-row tile: K2's code path (2 x 2 warps)
            _fc2_tile(mInter, mW2, mSorted, mSlot, mSlotV, mOutV, mTw, mIds, mCnt, sA, sB, sPair, sNum, e,
                      row0, bn, tid, BM, num_threads,
                      warps_m, warps_n)
        else:                                 # remainder tile: 32 / 64 / 96 rows, 1 x 4 warps
            if code == 0:
                _fc2_tile(mInter, mW2, mSorted, mSlot, mSlotV, mOutV, mTw, mIds, mCnt, sA, sB, sPair, sNum, e,
                      row0, bn, tid, ROW_GRANULE,
                          num_threads, s_warps_m, s_warps_n)
            else:
                if code == 1:
                    _fc2_tile(mInter, mW2, mSorted, mSlot, mSlotV, mOutV, mTw, mIds, mCnt, sA, sB, sPair, sNum, e,
                      row0, bn, tid, 2 * ROW_GRANULE,
                              num_threads, s_warps_m, s_warps_n)
                else:
                    _fc2_tile(mInter, mW2, mSorted, mSlot, mSlotV, mOutV, mTw, mIds, mCnt, sA, sB, sPair, sNum, e,
                      row0, bn, tid, 3 * ROW_GRANULE,
                              num_threads, s_warps_m, s_warps_n)


# --------------------------------------------------------------------------------------------------------------
# host-side launch plan (compiled once; n and max_tiles are runtime arguments)
# --------------------------------------------------------------------------------------------------------------
@cute.jit
def moe_forward(x_ptr: cute.Pointer, w13_ptr: cute.Pointer, w2_ptr: cute.Pointer, tw_ptr: cute.Pointer,
                ids_ptr: cute.Pointer, out_ptr: cute.Pointer, sorted_ptr: cute.Pointer, tile_ptr: cute.Pointer,
                inter_ptr: cute.Pointer, slot_ptr: cute.Pointer, cnt_ptr: cute.Pointer, n: cutlass.Int32,
                max_tiles: cutlass.Int32, stream: cuda.CUstream):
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
    # K4a: 16 B-chunk views of the per-slot rows and of the output for the last-arriver sum, and the arrival counters
    mSlotV = cute.make_tensor(slot_ptr, cute.make_layout((n * TOPK, H // 8, 8), stride=(H, 8, 1)))
    mOutV = cute.make_tensor(out_ptr, cute.make_layout((n, H // 8, 8), stride=(H, 8, 1)))
    mCnt = cute.make_tensor(cnt_ptr, cute.make_layout((n, FC2_N_TILES), stride=(FC2_N_TILES, 1)))

    route_kernel(mIds, mSorted, mTile, mCnt, mOutV, n, max_tiles).launch(
        grid=[1 + (n + ROUTE_THREADS - 1) // ROUTE_THREADS, 1, 1], block=[ROUTE_THREADS, 1, 1], smem=8192,
        stream=stream)
    fc1_kernel(mX, mW13, mSorted, mTile, mInter, FC1_THREADS, FC1_WARPS[0], FC1_WARPS[1],
               FC1_SMALL_WARPS[0], FC1_SMALL_WARPS[1]).launch(
        grid=[max_tiles, FC1_N_TILES, 1], block=[FC1_THREADS, 1, 1], smem=GEMM_SMEM_BYTES, stream=stream,
        min_blocks_per_mp=FC1_MIN_BLOCKS)
    fc2_kernel(mInter, mW2, mSorted, mTile, mSlot, mSlotV, mOutV, mTw, mIds, mCnt, FC2_THREADS, FC2_WARPS[0],
               FC2_WARPS[1], FC2_SMALL_WARPS[0], FC2_SMALL_WARPS[1]).launch(
        grid=[max_tiles, FC2_N_TILES, 1], block=[FC2_THREADS, 1, 1], smem=GEMM_SMEM_BYTES, stream=stream,
        min_blocks_per_mp=FC2_MIN_BLOCKS)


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
        cnt = torch.empty(n, FC2_N_TILES, dtype=torch.int32, device=dev)   # K4a arrival counters (route sets them)

        args = (
            _ptr(x, cutlass.BFloat16), _ptr(w13, cutlass.BFloat16), _ptr(w2, cutlass.BFloat16),
            _ptr(tw, cutlass.Float32), _ptr(ids, cutlass.Int32), _ptr(out, cutlass.BFloat16),
            _ptr(sorted_rows, cutlass.Int32), _ptr(tile_expert, cutlass.Int32), _ptr(inter, cutlass.BFloat16),
            _ptr(slot, cutlass.BFloat16), _ptr(cnt, cutlass.Int32), cutlass.Int32(n), cutlass.Int32(max_tiles),
            cuda.CUstream(torch.cuda.current_stream(dev).cuda_stream),
        )
        key = dev.index if dev.index is not None else torch.cuda.current_device()
        compiled = _COMPILED.get(key)
        if compiled is None:
            compiled = cute.compile(moe_forward, *args)
            _COMPILED[key] = compiled
        compiled(*args)
        return out
