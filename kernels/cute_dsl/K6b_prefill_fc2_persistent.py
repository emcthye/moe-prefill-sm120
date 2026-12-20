"""Qwen4-35B-A3B routed-expert MoE, prefill (BF16) -- step K6b: K5a with fc2 made persistent, its next-tile prologue
prefetched across tiles and its last-arriver epilogue deferred into the next tile's mainloop.

Step K6b (one lever: hide fc2's epilogue and prologue latency behind MMA work). fc2 launches 2 blocks per SM
(grid = 2 x SM count, independent of n), 128 threads each (K5a's 2 x 2 / 1 x 4 warp layouts, 128 x 128 tile,
BLOCK_K 32, 3-stage cp.async ring, same K order -> bitwise-equal output). Work items (M tile, N tile) are claimed from a
global atomic counter in K5a's grid order (M tile fastest); the counter resets itself (the last block to finish zeroes
it), so every launch / graph replay starts at 0. Thread 0 claims the block's next item after K tile 7 of the current
tile, its tile word is loaded after K tile 10 and published after K tile 13; K tiles 14 and 15 then prefetch K tiles
0 and 1 of the next tile into the free ring slots (the ring runs continuously: no prologue bubble). The current tile's
packed per-slot stores are issued right after its last MMA, and K4a's last-arriver steps run interleaved with the NEXT
tile's K tiles, in K4a's order: release fence (after K tile 0), counter atomics (after K tile 1), compaction of last
arrivers + acquire fence (after K tile 3), the slot-order fp32 sum software-pipelined over K tiles 4 .. 13 (loads of
one pass in flight across one K tile), discard (after K tile 14); the mainloop barriers order the steps. A block's
last tile runs K4a's epilogue in place. Atomics only decide which block computes / sums what, never a value or its
order.

Step K5a: K4a with FC2's per-slot stores packed, one 32-bit
st.global per pair of adjacent bf16 columns of an mma.sync C fragment instead of one 2-byte store per accumulator
element (half the store instructions; the rest of K4a, including the last-arriver epilogue, is unchanged).

Step K4a: K3a with the finalize pass fused into FC2 by a
deterministic "last arriver sums" epilogue (rung 3: no separate pass re-reading every per-slot row from DRAM).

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
  3. fc2_kernel       K6b: persistent, grid (2 x SMs), 128 threads, dynamic (M, N) tile queue.
                      intermediate @ w2[e]^T for the tile's rows; the epilogue writes each row to the per-(token, slot)
                      buffer row p (bf16), skipping padding rows (unchanged), then runs the K4a last-arriver sum below
                      (deferred into the next tile's mainloop).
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
# FC2 keeps its K1 block (128 threads, 2 x 2 warps, no launch bound: 2 CTAs / SM by shared memory). Step K6b:
# persistent blocks, FC2_BLOCKS_PER_SM per SM, each looping over dynamically claimed (M tile, N tile) work items.
FC2_THREADS = 128
FC2_WARPS = (2, 2)
FC2_MIN_BLOCKS = 0
FC2_BLOCKS_PER_SM = 2
FC2_Q0 = 8         # fc2 control words: tile ring (4 entries of (tile word, N tile)) at sMisc[8 .. 15]
FC2_QLEN = 4
FC2_MISC_WORDS = 16
FC2_CLAIM_KT = 8     # just-in-time claim of the next work item after K tile 7 of the current tile
FC2_RESOLVE_KT = 11  # its tile word is loaded after K tile 10 and published after K tile 13
FC2_EP_SUM_KT0 = 4   # deferred epilogue: the previous tile's sum passes are loaded after K tiles 4 .. 12, finished
FC2_EP_PASSES = 9    # one K tile later (9 passes x 8 rows = 72 last arrivers overlapped; the rest after K tile 13)
HALF_N = BN // 2           # FC1: 64 gate columns + the matching 64 up columns
FC1_N_TILES = I // HALF_N  # 8
FC2_N_TILES = H // BN      # 16
FC1_K_TILES = H // BK      # 64
FC2_K_TILES = I // BK      # 16
ROUTE_THREADS = 1024
SUM_THREADS_PER_ROW = BN // 8   # K4a last-arriver sum: 16 threads x 16 B cover one row's 128 columns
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
FC2_SMEM_BYTES = GEMM_SMEM_BYTES + 128   # K6b: + 256 B int16 last-arriver list (50048 B: still 2 CTAs / SM)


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
# 3. FC2: intermediate rows @ w2[e]^T tile -> per-(token, slot) rows (bf16) + K4a last-arriver sum
#    Step K6b: persistent blocks (2 per SM) loop over dynamically claimed (M tile, N tile) work items; the cp.async
#    ring runs across tiles so each tile's prologue loads overlap the previous tile's last MMAs.
# --------------------------------------------------------------------------------------------------------------
def _ring_view_layout(rows: int):
    """(rows x BK x STAGES) view of the 128-row A ring: K-major Swizzle<B,3,3>, row stride BK and the 128-row ring's
    stage stride BM * BK, so (row r, k, slot s) has the same shared-memory address in every M-tile class (K6b: a
    remainder tile's slots can be filled while a 128-row tile still reads the other slots). For rows = 128 this is
    _smem_layout(BM) itself."""
    return cute.make_composed_layout(cute.make_swizzle(SWIZZLE_BITS, 3, 3), 0,
                                     cute.make_layout((rows, BK, STAGES), stride=(BK, 1, BM * BK)))


@cute.jit
def _fetch_tile(mSched: cute.Tensor, mTile: cute.Tensor, n_active: cutlass.Int32, total: cutlass.Int32):
    """K6b dynamic tile scheduler: claim the next linear work item L (M tile fastest, as the K5a grid order) and
    decode it to (tile map word, N tile); (-1, 0) once every item is claimed. The atomic only decides WHICH block
    computes a tile, never a value."""
    L = cute.arch.atomic_add(mSched.iterator, cutlass.Int32(1), sem="relaxed", scope="gpu")
    w = cutlass.Int32(-1)
    b = cutlass.Int32(0)
    if L < total:
        b = L // n_active
        w = mTile[L - b * n_active]
    return w, b


@cute.jit
def _fc2_mma_ktile(tiled_mma, s2r_A, s2r_B, tXsA, tXrA, tXsB, tXrB, tCrA, tCrB, acc, rs):
    """ldmatrix + mma.sync over one BK = 32 K tile held in ring slot rs (K5a's inner loop, unchanged)."""
    for kb in cutlass.range_constexpr(BK // 16):
        cute.copy(s2r_A, tXsA[None, None, kb, rs], tXrA[None, None, kb])
        cute.copy(s2r_B, tXsB[None, None, kb, rs], tXrB[None, None, kb])
        cute.gemm(tiled_mma, acc, tCrA[None, None, kb], tCrB[None, None, kb], acc)


@cute.jit
def _fc2_kloop(tiled_g2s, tAgA, tAsA, tBgB, tBsB, tiled_mma, s2r_A, s2r_B, tXsA, tXrA, tXsB, tXrB, tCrA, tCrB, acc,
               g: cutlass.Int32, kt_begin: cutlass.Constexpr, kt_end: cutlass.Constexpr, bm_rows: cutlass.Constexpr):
    """K5a's mainloop iterations kt_begin .. kt_end-1 (all < FC2_K_TILES - (STAGES-1)): wait for K tile kt, one
    barrier, load K tile kt + STAGES-1 of this tile into the slot freed by kt - 1, MMA on K tile kt."""
    for kt in cutlass.range(kt_begin, kt_end):
        cute.arch.cp_async_wait_group(STAGES - 2)
        cute.arch.sync_threads()
        nk = kt + (STAGES - 1)
        ws = (g + nk) % STAGES
        if cutlass.const_expr(bm_rows == BM):
            cute.copy(tiled_g2s, tAgA[None, None, None, nk], tAsA[None, None, None, ws])
        else:
            for m in cutlass.range_constexpr(bm_rows // ROW_GRANULE):
                cute.copy(tiled_g2s, tAgA[None, m, None, nk], tAsA[None, m, None, ws])
        cute.copy(tiled_g2s, tBgB[None, None, None, nk], tBsB[None, None, None, ws])
        cute.arch.cp_async_commit_group()
        _fc2_mma_ktile(tiled_mma, s2r_A, s2r_B, tXsA, tXrA, tXsB, tXrB, tCrA, tCrB, acc, (g + kt) % STAGES)


@cute.jit
def _ep_sum_load(t: cutlass.Int32, chunk: cutlass.Int32, vals: cute.Tensor, wts: cute.Tensor, idv: cute.Tensor,
                 mSlotV: cute.Tensor, mTw: cute.Tensor, mIds: cute.Tensor):
    """K4a sum, load half: token t's TOPK slot-row chunks (16 B each), weights and expert ids into registers."""
    for k in cutlass.range_constexpr(TOPK):
        cute.autovec_copy(mSlotV[t * TOPK + k, chunk, None], vals[k, None])
        wts[k] = mTw[t, k]
        idv[k] = mIds[t * TOPK + k]


@cute.jit
def _ep_sum_finish(t: cutlass.Int32, chunk: cutlass.Int32, vals: cute.Tensor, wts: cute.Tensor, idv: cute.Tensor,
                   mOutV: cute.Tensor):
    """K4a sum, arithmetic half (finalize's exact fp32 expression, slot order 0..7) and the 16 B output store."""
    res = cute.make_rmem_tensor(cute.make_layout(8), cutlass.BFloat16)
    for h in cutlass.range_constexpr(8):
        acc = cutlass.Float32(0.0)
        for k in cutlass.range_constexpr(TOPK):
            if idv[k] >= 0:
                acc = acc + wts[k] * vals[k, h].to(cutlass.Float32)
        res[h] = acc.to(cutlass.BFloat16)
    cute.autovec_copy(res, mOutV[t, chunk, None])


@cute.jit
def _ep_sum_step(kt: cutlass.Int32, ep: cute.Tensor, vals: cute.Tensor, wts: cute.Tensor, idv: cute.Tensor,
                 sList: cute.Tensor, sMisc: cute.Tensor, mSlotV: cute.Tensor, mOutV: cute.Tensor, mTw: cute.Tensor,
                 mIds: cute.Tensor, tid: cutlass.Int32):
    """Deferred K4a sum of the previous tile, software-pipelined over this tile's K tiles: after K tile kt, finish
    pass p - 1 (its loads were issued one K tile earlier) and issue the loads of pass p = kt - FC2_EP_SUM_KT0 (8 token
    rows per pass, 16 threads per row as K4a). After the last pipelined pass, rows beyond 8 x FC2_EP_PASSES (rare)
    are summed directly."""
    if ep[3] != 0:
        p = kt - FC2_EP_SUM_KT0
        nl = sMisc[0]
        rows = FC2_THREADS // SUM_THREADS_PER_ROW
        rb = tid // SUM_THREADS_PER_ROW
        chunk = ep[2] * SUM_THREADS_PER_ROW + tid % SUM_THREADS_PER_ROW
        if p >= 1:
            if rb + rows * (p - 1) < nl:
                _ep_sum_finish(ep[4], chunk, vals, wts, idv, mOutV)
        if p < FC2_EP_PASSES:
            j = rb + rows * p
            if j < nl:
                t = cutlass.Int32(sList[j])
                ep[4] = t
                _ep_sum_load(t, chunk, vals, wts, idv, mSlotV, mTw, mIds)
        if p == FC2_EP_PASSES:
            for j2 in cutlass.range(rb + rows * FC2_EP_PASSES, nl, rows):
                t2 = cutlass.Int32(sList[j2])
                _ep_sum_load(t2, chunk, vals, wts, idv, mSlotV, mTw, mIds)
                _ep_sum_finish(t2, chunk, vals, wts, idv, mOutV)


@cute.jit
def _fc2_kloop_sum(tiled_g2s, tAgA, tAsA, tBgB, tBsB, tiled_mma, s2r_A, s2r_B, tXsA, tXrA, tXsB, tXrB, tCrA, tCrB,
                   acc, g: cutlass.Int32, kt_begin: cutlass.Constexpr, kt_end: cutlass.Constexpr,
                   bm_rows: cutlass.Constexpr, ep: cute.Tensor, vals: cute.Tensor, wts: cute.Tensor,
                   idv: cute.Tensor, sList: cute.Tensor, sMisc: cute.Tensor, mSlotV: cute.Tensor, mOutV: cute.Tensor,
                   mTw: cute.Tensor, mIds: cute.Tensor, tid: cutlass.Int32):
    """_fc2_kloop with one deferred-sum step after each K tile's MMAs."""
    for kt in cutlass.range(kt_begin, kt_end):
        cute.arch.cp_async_wait_group(STAGES - 2)
        cute.arch.sync_threads()
        nk = kt + (STAGES - 1)
        ws = (g + nk) % STAGES
        if cutlass.const_expr(bm_rows == BM):
            cute.copy(tiled_g2s, tAgA[None, None, None, nk], tAsA[None, None, None, ws])
        else:
            for m in cutlass.range_constexpr(bm_rows // ROW_GRANULE):
                cute.copy(tiled_g2s, tAgA[None, m, None, nk], tAsA[None, m, None, ws])
        cute.copy(tiled_g2s, tBgB[None, None, None, nk], tBsB[None, None, None, ws])
        cute.arch.cp_async_commit_group()
        _fc2_mma_ktile(tiled_mma, s2r_A, s2r_B, tXsA, tXrA, tXsB, tXrB, tCrA, tCrB, acc, (g + kt) % STAGES)
        _ep_sum_step(kt, ep, vals, wts, idv, sList, sMisc, mSlotV, mOutV, mTw, mIds, tid)


@cute.jit
def _fc2_tile(mInter: cute.Tensor, mW2: cute.Tensor, mSorted: cute.Tensor, mTile: cute.Tensor, mSched: cute.Tensor,
              mSlotW: cute.Tensor, mSlotV: cute.Tensor, mOutV: cute.Tensor, mTw: cute.Tensor, mIds: cute.Tensor,
              mCnt: cute.Tensor, sA128: cute.Tensor, sB: cute.Tensor, sPair: cute.Tensor, sMisc: cute.Tensor,
              sList: cute.Tensor, sch: cute.Tensor, ep: cute.Tensor, vals: cute.Tensor, wts: cute.Tensor,
              idv: cute.Tensor, cur_w: cutlass.Int32, ti: cutlass.Int32, n_active: cutlass.Int32,
              total: cutlass.Int32, max_tiles: cutlass.Int32, tid: cutlass.Int32, bm_rows: cutlass.Constexpr,
              warps_m: cutlass.Constexpr, warps_n: cutlass.Constexpr):
    """The block's tile number ti: sorted rows [row0, row0 + bm_rows) of expert e, output columns [128 bn, 128 bn +
    128). K5a's mainloop, packed per-slot stores and K4a last-arriver epilogue (unchanged). K6b: the cp.async ring
    runs continuously across the block's tiles (K tile kt of tile ti uses slot (ti + kt) mod 3, as 16 = 1 mod 3);
    the last STAGES-1 K tiles are peeled and prefetch the NEXT tile's K tiles 0 .. STAGES-2 into the freed slots, so
    the next mainloop starts without a prologue bubble. The block's next work item is claimed inside this tile's main
    K loop (see below) and published in the shared-memory ring before the peeled iterations read it."""
    if cutlass.const_expr(bm_rows == BM):
        sA = sA128
    else:
        sA = cute.make_tensor(sA128.iterator, _ring_view_layout(bm_rows))
    g = ti % STAGES
    qc = FC2_Q0 + 2 * (ti % FC2_QLEN)
    qn = FC2_Q0 + 2 * ((ti + 1) % FC2_QLEN)
    row0 = cur_w // TILE_ROW_MULT
    e = (cur_w // 4) % E

    # the previous tile's epilogue has finished with sPair / sMisc[0]
    cute.arch.sync_threads()
    if tid < bm_rows:
        sPair[tid] = mSorted[row0 + tid]
    if tid == 0:
        sMisc[0] = cutlass.Int32(0)      # the previous tile's (deferred) last-arriver list starts empty

    tiled_g2s = _g2s_tiled_copy(FC2_THREADS)
    thr_g2s = tiled_g2s.get_slice(tid)
    tAsA = thr_g2s.partition_D(sA128)                                  # (CPY, 4, 1, STAGES), 32 rows per step
    tBsB = thr_g2s.partition_D(sB)
    mIt = cute.make_tensor(mInter[row0, None].iterator, cute.make_layout((BM, I), stride=(I, 1)))
    tAgA = thr_g2s.partition_S(cute.local_tile(mIt, (BM, BK), (0, None)))          # rows >= bm_rows never copied
    tBgB = thr_g2s.partition_S(cute.local_tile(mW2[e, None, None], (BN, BK), (sMisc[qc + 1], None)))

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

    # K tiles 0 .. 13: wait for tile kt, one barrier, load K tile kt + 2 of this tile into the slot freed by kt - 1.
    # Just-in-time claim of the block's next work item (so a block commits to it only ~half a tile ahead, close to
    # the hardware block scheduler's order and tail): thread 0 issues the atomic after K tile FC2_CLAIM_KT - 1, every
    # thread loads the tile word from a clamped (always valid) index after K tile FC2_RESOLVE_KT - 1 (no branch, the
    # latency is covered by the following K tiles), and thread 0 publishes (word, N tile) or (-1, 0) after K tile 13.
    # Deferred epilogue of the previous tile (ep[3] != 0; K4a's operations in K4a's order, each placed after one of
    # this tile's K tiles so their L2 round trips overlap MMA work; the mainloop barriers order the steps):
    #   after K tile 0: release fence (the previous tile's slot stores drained during K tile 0)
    #   after K tile 1: counter atomics (K tile 1's barrier orders every thread's fence before them)
    #   after K tile 3: compaction of last arrivers into sList, acquire fence (K tile 4's barrier publishes sList)
    #   after K tiles 4 .. 13: software-pipelined sum passes;  after K tile 14: discard of the summed rows
    _fc2_kloop(tiled_g2s, tAgA, tAsA, tBgB, tBsB, tiled_mma, s2r_A, s2r_B, tXsA, tXrA, tXsB, tXrB, tCrA, tCrB, acc,
               g, 0, 1, bm_rows)
    if ep[3] != 0:
        cute.arch.fence_acq_rel_gpu()
    _fc2_kloop(tiled_g2s, tAgA, tAsA, tBgB, tBsB, tiled_mma, s2r_A, s2r_B, tXsA, tXrA, tXsB, tXrB, tCrA, tCrB, acc,
               g, 1, 2, bm_rows)
    if ep[3] != 0:
        if ep[0] >= 0:
            ep[1] = cute.arch.atomic_add(mCnt.iterator + (ep[0] // TOPK) * FC2_N_TILES + ep[2], cutlass.Int32(1),
                                         sem="relaxed", scope="gpu")
    _fc2_kloop(tiled_g2s, tAgA, tAsA, tBgB, tBsB, tiled_mma, s2r_A, s2r_B, tXsA, tXrA, tXsB, tXrB, tCrA, tCrB, acc,
               g, 2, FC2_EP_SUM_KT0, bm_rows)
    if ep[3] != 0:
        if ep[0] >= 0:
            if ep[1] == TOPK - 1:
                pos = cute.arch.atomic_add(sMisc.iterator, cutlass.Int32(1))
                sList[pos] = cutlass.Int16(ep[0] // TOPK)
        cute.arch.fence_acq_rel_gpu()
    _fc2_kloop_sum(tiled_g2s, tAgA, tAsA, tBgB, tBsB, tiled_mma, s2r_A, s2r_B, tXsA, tXrA, tXsB, tXrB, tCrA, tCrB, acc,
                   g, FC2_EP_SUM_KT0, FC2_CLAIM_KT, bm_rows, ep, vals, wts, idv, sList, sMisc, mSlotV, mOutV, mTw, mIds, tid)
    if tid == 0:
        sch[0] = cute.arch.atomic_add(mSched.iterator, cutlass.Int32(1), sem="relaxed", scope="gpu")
    _fc2_kloop_sum(tiled_g2s, tAgA, tAsA, tBgB, tBsB, tiled_mma, s2r_A, s2r_B, tXsA, tXrA, tXsB, tXrB, tCrA, tCrB, acc,
                   g, FC2_CLAIM_KT, FC2_RESOLVE_KT, bm_rows, ep, vals, wts, idv, sList, sMisc, mSlotV, mOutV, mTw, mIds, tid)
    lc = sch[0]
    bq = lc // n_active
    if bq > FC2_N_TILES - 1:
        bq = cutlass.Int32(FC2_N_TILES - 1)
    iq = lc - bq * n_active
    if iq > max_tiles - 1:
        iq = max_tiles - 1
    if iq < 0:
        iq = cutlass.Int32(0)
    sch[1] = mTile[iq]
    _fc2_kloop_sum(tiled_g2s, tAgA, tAsA, tBgB, tBsB, tiled_mma, s2r_A, s2r_B, tXsA, tXrA, tXsB, tXrB, tCrA, tCrB, acc,
                   g, FC2_RESOLVE_KT, FC2_K_TILES - (STAGES - 1), bm_rows, ep, vals, wts, idv, sList, sMisc, mSlotV, mOutV, mTw, mIds, tid)
    if tid == 0:
        wv = sch[1]
        if lc >= total:
            wv = cutlass.Int32(-1)
        sMisc[qn] = wv
        sMisc[qn + 1] = bq
    # K tiles 14, 15 (peeled): the loads are the next tile's K tiles 0, 1 (rows < its row count), if there is one
    for kp in cutlass.range_constexpr(STAGES - 1):
        cute.arch.cp_async_wait_group(STAGES - 2)
        cute.arch.sync_threads()
        ws = (g + FC2_K_TILES + kp) % STAGES
        nxt_w = sMisc[qn]
        if nxt_w >= 0:
            nrow0 = nxt_w // TILE_ROW_MULT
            ne = (nxt_w // 4) % E
            nsteps = nxt_w % 4 + 1                                     # next tile rows / 32
            mItn = cute.make_tensor(mInter[nrow0, None].iterator, cute.make_layout((BM, I), stride=(I, 1)))
            tAgAn = thr_g2s.partition_S(cute.local_tile(mItn, (BM, BK), (0, None)))
            tBgBn = thr_g2s.partition_S(cute.local_tile(mW2[ne, None, None], (BN, BK), (sMisc[qn + 1], None)))
            for m in cutlass.range_constexpr(BM // ROW_GRANULE):
                if m < nsteps:
                    cute.copy(tiled_g2s, tAgAn[None, m, None, kp], tAsA[None, m, None, ws])
            cute.copy(tiled_g2s, tBgBn[None, None, None, kp], tBsB[None, None, None, ws])
        cute.arch.cp_async_commit_group()   # always commit (possibly empty) so the group count stays uniform
        _fc2_mma_ktile(tiled_mma, s2r_A, s2r_B, tXsA, tXrA, tXsB, tXrB, tCrA, tCrB, acc,
                       (g + FC2_K_TILES - (STAGES - 1) + kp) % STAGES)
        if cutlass.const_expr(kp == 0 and DISCARD_SUMMED_ROWS):
            # deferred discard (K tile 14's barrier orders every thread's sum reads before it)
            if ep[3] != 0:
                nl = sMisc[0]
                for q in cutlass.range(tid, nl * (2 * TOPK), FC2_THREADS):
                    t = cutlass.Int32(sList[q // (2 * TOPK)])
                    r = q % (2 * TOPK)
                    _discard_l2_line(mSlotV[t * TOPK + r // 2, ep[2] * SUM_THREADS_PER_ROW + (r % 2) * 8,
                                            None].iterator)
    ep[3] = cutlass.Int32(0)

    # epilogue (K5a / K4a, unchanged): packed per-slot stores, padding rows (p = -1) dropped, then the last-arriver
    # sum (release fence + barrier, counter atomics, acquire fence + barrier, slot-order fp32 sum, discard)
    bn = sMisc[qc + 1]
    accB = cute.make_rmem_tensor(acc.layout, cutlass.BFloat16)
    accB.store(acc.load().to(cutlass.BFloat16))
    accW = cute.recast_tensor(accB, cutlass.Int32)
    for j in cutlass.range_constexpr(cute.size(accW)):
        crd = tCcC[2 * j]                     # even column of the pair
        pr = sPair[crd[0]]
        if pr >= 0:
            mSlotW[pr, bn * (BN // 2) + crd[1] // 2] = accW[j]
    if sMisc[qn] >= 0:
        # defer this tile's last-arriver steps into the next tile's mainloop
        epr = cutlass.Int32(-1)
        if tid < bm_rows:
            epr = sPair[tid]
        ep[0] = epr
        ep[2] = bn
        ep[3] = cutlass.Int32(1)
    else:
        # the block's last tile: K4a's epilogue in place (unchanged)
        _last_arriver_sum(mSlotV, mOutV, mTw, mIds, mCnt, sPair, sMisc, bn, tid, bm_rows, FC2_THREADS)


def _discard_l2_line(ptr):
    """discard.global.L2 [ptr], 128: invalidate one 128 B L2 line without writing it back (sm_80+)."""
    addr = ptr.toint()
    addr = addr.ir_value() if hasattr(addr, "ir_value") else addr
    _llvm.inline_asm(None, [addr], "discard.global.L2 [$0], 128;", "l", has_side_effects=True)


@cute.jit
def _last_arriver_sum(mSlotV: cute.Tensor, mOutV: cute.Tensor, mTw: cute.Tensor, mIds: cute.Tensor,
                      mCnt: cute.Tensor, sPair: cute.Tensor, sNum: cute.Tensor, bn: cutlass.Int32,
                      tid: cutlass.Int32, bm_rows: cutlass.Constexpr, num_threads: cutlass.Constexpr):
    """Step K4a: publish this tile's per-slot rows (columns [128 bn, 128 bn + 128)) and, for every token whose
    TOPK slots are now all written for this N tile, sum them here (finalize's exact fp32 math, slot order 0..7)."""
    # 1. release: every thread's slot stores are visible at gpu scope before any arrival of this block
    pr = cutlass.Int32(-1)
    if tid < bm_rows:
        pr = sPair[tid]
    if tid == 0:
        sNum[0] = cutlass.Int32(0)
    cute.arch.fence_acq_rel_gpu()
    cute.arch.sync_threads()
    # 2. arrive: one integer increment per (token, N tile); the increment returning TOPK - 1 is the last slot.
    #    Last tokens are compacted into sPair (each thread read its own entry before the barrier); a token occurs at
    #    most once per tile (its TOPK experts are distinct), and list order never changes any value.
    if pr >= 0:
        tok = pr // TOPK
        old = cute.arch.atomic_add(mCnt.iterator + tok * FC2_N_TILES + bn, cutlass.Int32(1), sem="relaxed",
                                   scope="gpu")
        if old == TOPK - 1:
            pos = cute.arch.atomic_add(sNum.iterator, cutlass.Int32(1))
            sPair[pos] = tok
    # 3. acquire: the other slots' rows (written by other blocks before their release) are visible below
    cute.arch.fence_acq_rel_gpu()
    cute.arch.sync_threads()
    # 4. sum: 16 threads per token row (16 B = 8 columns each), num_threads / 16 rows per pass
    nl = sNum[0]
    c = tid % SUM_THREADS_PER_ROW
    chunk = bn * SUM_THREADS_PER_ROW + c
    for j in cutlass.range(tid // SUM_THREADS_PER_ROW, nl, num_threads // SUM_THREADS_PER_ROW):
        t = sPair[j]
        vals = cute.make_rmem_tensor(cute.make_layout((TOPK, 8), stride=(8, 1)), cutlass.BFloat16)
        for k in cutlass.range_constexpr(TOPK):
            cute.autovec_copy(mSlotV[t * TOPK + k, chunk, None], vals[k, None])
        res = cute.make_rmem_tensor(cute.make_layout(8), cutlass.BFloat16)
        for h in cutlass.range_constexpr(8):
            acc = cutlass.Float32(0.0)
            for k in cutlass.range_constexpr(TOPK):
                if mIds[t * TOPK + k] >= 0:
                    acc = acc + mTw[t, k] * vals[k, h].to(cutlass.Float32)
            res[h] = acc.to(cutlass.BFloat16)
        cute.autovec_copy(res, mOutV[t, chunk, None])
    # 5. the summed slot rows are dead: drop their L2 lines without a DRAM write-back (discard.global.L2, 128 B).
    #    The barrier orders every thread's reads of a line before any thread's discard of it. Each (slot row, N tile)
    #    segment is 256 B = 2 lines owned by this (token, bn) alone; a token row owns TOPK x 2 = 16 lines.
    if cutlass.const_expr(DISCARD_SUMMED_ROWS):
        cute.arch.sync_threads()
        for q in cutlass.range(tid, nl * (2 * TOPK), num_threads):
            t = sPair[q // (2 * TOPK)]
            r = q % (2 * TOPK)
            _discard_l2_line(mSlotV[t * TOPK + r // 2, bn * SUM_THREADS_PER_ROW + (r % 2) * 8, None].iterator)


@cute.kernel
def fc2_kernel(mInter: cute.Tensor, mW2: cute.Tensor, mSorted: cute.Tensor, mTile: cute.Tensor, mSlotW: cute.Tensor,
               mSlotV: cute.Tensor, mOutV: cute.Tensor, mTw: cute.Tensor, mIds: cute.Tensor, mCnt: cute.Tensor,
               mSched: cute.Tensor, max_tiles: cutlass.Int32, nblk: cutlass.Int32, warps_m: cutlass.Constexpr,
               warps_n: cutlass.Constexpr, s_warps_m: cutlass.Constexpr, s_warps_n: cutlass.Constexpr):
    tid, _, _ = cute.arch.thread_idx()
    # shared memory: K5a's ring + pair ids + 16 control words (inside K5a's 49920 B launch size: 2 CTAs / SM)
    smem = cutlass.utils.SmemAllocator()
    sA = smem.allocate_tensor(cutlass.BFloat16, _smem_layout(BM), 128)
    sB = smem.allocate_tensor(cutlass.BFloat16, _smem_layout(BN), 128)
    sPair = smem.allocate_tensor(cutlass.Int32, cute.make_layout(BM), 16)
    sMisc = smem.allocate_tensor(cutlass.Int32, cute.make_layout(FC2_MISC_WORDS), 16)
    sList = smem.allocate_tensor(cutlass.Int16, cute.make_layout(BM), 16)   # deferred last-arriver token list
    # sMisc: [0] K4a last-arriver list length, [1] active M tiles, [FC2_Q0 + 2 (k mod 4)] = tile k's (word, N tile)

    # active M tiles (the tile map's valid entries are a prefix): block-wide count
    if tid == 0:
        sMisc[1] = cutlass.Int32(0)
    cute.arch.sync_threads()
    nv = cutlass.Int32(0)
    for i in cutlass.range(tid, max_tiles, FC2_THREADS):
        if mTile[i] >= 0:
            nv = nv + 1
    if nv > 0:
        cute.arch.atomic_add(sMisc.iterator + 1, nv)
    cute.arch.sync_threads()
    n_active = sMisc[1]
    total = n_active * FC2_N_TILES
    # claim state of the next work item: [0] claimed item (thread 0), [1] its tile word (clamped load)
    sch = cute.make_rmem_tensor(cute.make_layout(2), cutlass.Int32)
    sch[0] = total
    sch[1] = cutlass.Int32(-1)
    # deferred epilogue state: [0] pair id of this thread's row of the pending tile, [1] its counter value, [2] the
    # pending tile's N tile, [3] pending flag, [4] token of the in-flight sum pass; + the pass's slot rows / weights
    ep = cute.make_rmem_tensor(cute.make_layout(5), cutlass.Int32)
    for i in cutlass.range_constexpr(5):
        ep[i] = cutlass.Int32(0)
    ep[0] = cutlass.Int32(-1)
    vals = cute.make_rmem_tensor(cute.make_layout((TOPK, 8), stride=(8, 1)), cutlass.BFloat16)
    wts = cute.make_rmem_tensor(cute.make_layout(TOPK), cutlass.Float32)
    idv = cute.make_rmem_tensor(cute.make_layout(TOPK), cutlass.Int32)
    if tid == 0:
        fr0 = _fetch_tile(mSched, mTile, n_active, total)
        sMisc[FC2_Q0] = fr0[0]
        sMisc[FC2_Q0 + 1] = fr0[1]
    cute.arch.sync_threads()

    cur_w = sMisc[FC2_Q0]
    # prologue of the block's first tile only: K tiles 0 .. STAGES-2 into slots 0 .. STAGES-2
    if cur_w >= 0:
        tiled_g2s = _g2s_tiled_copy(FC2_THREADS)
        thr_g2s = tiled_g2s.get_slice(tid)
        tAsA = thr_g2s.partition_D(sA)
        tBsB = thr_g2s.partition_D(sB)
        row0 = cur_w // TILE_ROW_MULT
        e = (cur_w // 4) % E
        steps = cur_w % 4 + 1
        mIt = cute.make_tensor(mInter[row0, None].iterator, cute.make_layout((BM, I), stride=(I, 1)))
        tAgA = thr_g2s.partition_S(cute.local_tile(mIt, (BM, BK), (0, None)))
        tBgB = thr_g2s.partition_S(cute.local_tile(mW2[e, None, None], (BN, BK), (sMisc[FC2_Q0 + 1], None)))
        for s in cutlass.range_constexpr(STAGES - 1):
            for m in cutlass.range_constexpr(BM // ROW_GRANULE):
                if m < steps:
                    cute.copy(tiled_g2s, tAgA[None, m, None, s], tAsA[None, m, None, s])
            cute.copy(tiled_g2s, tBgB[None, None, None, s], tBsB[None, None, None, s])
            cute.arch.cp_async_commit_group()

    ti = cutlass.Int32(0)
    while cur_w >= 0:
        code = cur_w % 4
        if code == 3:                         # full 128-row tile: 2 x 2 warps
            _fc2_tile(mInter, mW2, mSorted, mTile, mSched, mSlotW, mSlotV, mOutV, mTw, mIds, mCnt, sA, sB, sPair,
                      sMisc, sList, sch, ep, vals, wts, idv, cur_w, ti, n_active, total, max_tiles, tid, BM, warps_m, warps_n)
        else:                                 # remainder tile: 32 / 64 / 96 rows, 1 x 4 warps
            if code == 0:
                _fc2_tile(mInter, mW2, mSorted, mTile, mSched, mSlotW, mSlotV, mOutV, mTw, mIds, mCnt, sA, sB,
                          sPair, sMisc, sList, sch, ep, vals, wts, idv, cur_w, ti, n_active, total, max_tiles, tid, ROW_GRANULE, s_warps_m, s_warps_n)
            else:
                if code == 1:
                    _fc2_tile(mInter, mW2, mSorted, mTile, mSched, mSlotW, mSlotV, mOutV, mTw, mIds, mCnt, sA, sB,
                              sPair, sMisc, sList, sch, ep, vals, wts, idv, cur_w, ti, n_active, total, max_tiles, tid, 2 * ROW_GRANULE,
                              s_warps_m, s_warps_n)
                else:
                    _fc2_tile(mInter, mW2, mSorted, mTile, mSched, mSlotW, mSlotV, mOutV, mTw, mIds, mCnt, sA, sB,
                              sPair, sMisc, sList, sch, ep, vals, wts, idv, cur_w, ti, n_active, total, max_tiles, tid, 3 * ROW_GRANULE,
                              s_warps_m, s_warps_n)
        ti = ti + 1
        cur_w = sMisc[FC2_Q0 + 2 * (ti % FC2_QLEN)]

    # scheduler reset: the last block to finish (every block has made its last claim) zeroes both counters for the
    # next launch (stream order), so the persistent scheduler buffer is valid at every call / graph replay.
    if tid == 0:
        cute.arch.fence_acq_rel_gpu()
        old = cute.arch.atomic_add(mSched.iterator + 1, cutlass.Int32(1), sem="relaxed", scope="gpu")
        if old == nblk - 1:
            mSched[0] = cutlass.Int32(0)
            mSched[1] = cutlass.Int32(0)


# --------------------------------------------------------------------------------------------------------------
# host-side launch plan (compiled once; n and max_tiles are runtime arguments)
# --------------------------------------------------------------------------------------------------------------
@cute.jit
def moe_forward(x_ptr: cute.Pointer, w13_ptr: cute.Pointer, w2_ptr: cute.Pointer, tw_ptr: cute.Pointer,
                ids_ptr: cute.Pointer, out_ptr: cute.Pointer, sorted_ptr: cute.Pointer, tile_ptr: cute.Pointer,
                inter_ptr: cute.Pointer, slot_ptr: cute.Pointer, slot32_ptr: cute.Pointer, cnt_ptr: cute.Pointer,
                sched_ptr: cute.Pointer, n: cutlass.Int32, max_tiles: cutlass.Int32, fc2_blocks: cutlass.Int32,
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
    # K5a: the per-slot rows viewed as Int32 words (one word = 2 adjacent bf16 columns) for fc2's packed stores
    mSlotW = cute.make_tensor(slot32_ptr, cute.make_layout((n * TOPK, H // 2), stride=(H // 2, 1)))
    # K4a: 16 B-chunk views of the per-slot rows and of the output for the last-arriver sum, and the arrival counters
    mSlotV = cute.make_tensor(slot_ptr, cute.make_layout((n * TOPK, H // 8, 8), stride=(H, 8, 1)))
    mOutV = cute.make_tensor(out_ptr, cute.make_layout((n, H // 8, 8), stride=(H, 8, 1)))
    mCnt = cute.make_tensor(cnt_ptr, cute.make_layout((n, FC2_N_TILES), stride=(FC2_N_TILES, 1)))
    mSched = cute.make_tensor(sched_ptr, cute.make_layout(2))   # K6b: [0] next work item, [1] finished blocks

    route_kernel(mIds, mSorted, mTile, mCnt, mOutV, n, max_tiles).launch(
        grid=[1 + (n + ROUTE_THREADS - 1) // ROUTE_THREADS, 1, 1], block=[ROUTE_THREADS, 1, 1], smem=8192,
        stream=stream)
    fc1_kernel(mX, mW13, mSorted, mTile, mInter, FC1_THREADS, FC1_WARPS[0], FC1_WARPS[1],
               FC1_SMALL_WARPS[0], FC1_SMALL_WARPS[1]).launch(
        grid=[max_tiles, FC1_N_TILES, 1], block=[FC1_THREADS, 1, 1], smem=GEMM_SMEM_BYTES, stream=stream,
        min_blocks_per_mp=FC1_MIN_BLOCKS)
    fc2_kernel(mInter, mW2, mSorted, mTile, mSlotW, mSlotV, mOutV, mTw, mIds, mCnt, mSched, max_tiles, fc2_blocks,
               FC2_WARPS[0], FC2_WARPS[1], FC2_SMALL_WARPS[0], FC2_SMALL_WARPS[1]).launch(
        grid=[fc2_blocks, 1, 1], block=[FC2_THREADS, 1, 1], smem=FC2_SMEM_BYTES, stream=stream,
        min_blocks_per_mp=FC2_MIN_BLOCKS)


def _ptr(t: torch.Tensor, dtype):
    return make_ptr(dtype, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)


def _aligned(t: torch.Tensor) -> torch.Tensor:
    t = t.contiguous()
    return t if t.data_ptr() % 16 == 0 else t.clone()


_COMPILED = {}   # one compiled launch plan per device; n is a runtime argument (no per-n JIT)
_SCHED = {}      # K6b: per-device fc2 scheduler words (zeroed once; the kernel resets them at its end)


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
        key = dev.index if dev.index is not None else torch.cuda.current_device()
        st = _SCHED.get(key)
        if st is None:
            sched = torch.zeros(2, dtype=torch.int32, device=dev)
            st = (sched, torch.cuda.get_device_properties(dev).multi_processor_count * FC2_BLOCKS_PER_SM)
            _SCHED[key] = st
        sched, fc2_blocks = st

        args = (
            _ptr(x, cutlass.BFloat16), _ptr(w13, cutlass.BFloat16), _ptr(w2, cutlass.BFloat16),
            _ptr(tw, cutlass.Float32), _ptr(ids, cutlass.Int32), _ptr(out, cutlass.BFloat16),
            _ptr(sorted_rows, cutlass.Int32), _ptr(tile_expert, cutlass.Int32), _ptr(inter, cutlass.BFloat16),
            _ptr(slot, cutlass.BFloat16), _ptr(slot, cutlass.Int32), _ptr(cnt, cutlass.Int32),
            _ptr(sched, cutlass.Int32), cutlass.Int32(n), cutlass.Int32(max_tiles), cutlass.Int32(fc2_blocks),
            cuda.CUstream(torch.cuda.current_stream(dev).cuda_stream),
        )
        compiled = _COMPILED.get(key)
        if compiled is None:
            compiled = cute.compile(moe_forward, *args)
            _COMPILED[key] = compiled
        compiled(*args)
        return out
