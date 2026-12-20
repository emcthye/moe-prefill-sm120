"""Qwen4-35B-A3B routed-expert MoE, prefill (BF16) -- step K0: the plain CuTe DSL grouped GEMM.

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

Mainloop (FC1 and FC2): cp.async global->shared (16 B per copy), ONE stage, ldmatrix shared->registers,
mma.sync m16n8k16 BF16->FP32. Tile BLOCK_M 128 x BLOCK_N 128 x BLOCK_K 64, 128 threads (2x2 warps).
Shared-memory tiles use the K-major Swizzle<3,3,3> atom (8 x 64 bf16) that ldmatrix needs to be conflict free.
Max M tiles = ceil(8n / 128) + 256 depends only on n; blocks whose tile has no expert do nothing.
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
BK = 64          # BLOCK_K
NUM_THREADS = 128
HALF_N = BN // 2           # FC1: 64 gate columns + the matching 64 up columns
FC1_N_TILES = I // HALF_N  # 8
FC2_N_TILES = H // BN      # 16
ROUTE_THREADS = 1024
FIN_THREADS = 256

# dynamic shared memory per GEMM CTA: A 128x64 + B 128x64 bf16 tiles + 128 row ids (+ alignment slack)
GEMM_SMEM_BYTES = 2 * BM * BK * 2 + BM * 4 + 1024


def _smem_layout(rows: int):
    """K-major (rows x 64) bf16 shared-memory tile: Swizzle<3,3,3> over an 8 x 64 row-major atom."""
    atom = cute.make_composed_layout(cute.make_swizzle(3, 3, 3), 0, cute.make_layout((8, BK), stride=(BK, 1)))
    return cute.tile_to_shape(atom, (rows, BK), (0, 1))


def _g2s_tiled_copy():
    """cp.async 16 B per copy; 16 x 8 threads cover a 16 x 64 bf16 slab per step."""
    atom = cute.make_copy_atom(
        cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.cpasync.LoadCacheMode.GLOBAL),
        cutlass.BFloat16,
        num_bits_per_copy=128,
    )
    return cute.make_tiled_copy_tv(atom, cute.make_layout((16, 8), stride=(8, 1)), cute.make_layout((1, 8)))


def _tiled_mma():
    """mma.sync m16n8k16 BF16 -> FP32, 2 x 2 warps, 32 x 32 x 16 per MMA tile."""
    op = cute.nvgpu.warp.MmaF16BF16Op(cutlass.BFloat16, cutlass.Float32, (16, 8, 16))
    return cute.make_tiled_mma(op, cute.make_layout((2, 2, 1)), permutation_mnk=(32, 32, 16))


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


# --------------------------------------------------------------------------------------------------------------
# 2. FC1: gathered x rows @ [gate | up] tile of w13[e]^T, silu(gate) * up -> bf16 intermediate (sorted rows)
# --------------------------------------------------------------------------------------------------------------
@cute.kernel
def fc1_kernel(mX: cute.Tensor, mW13: cute.Tensor, mSorted: cute.Tensor, mTile: cute.Tensor, mInter: cute.Tensor):
    tid, _, _ = cute.arch.thread_idx()
    bm, bn, _ = cute.arch.block_idx()
    e = mTile[bm]
    if e >= 0:
        smem = cutlass.utils.SmemAllocator()
        sA = smem.allocate_tensor(cutlass.BFloat16, _smem_layout(BM), 128)
        sBg = smem.allocate_tensor(cutlass.BFloat16, _smem_layout(HALF_N), 128)
        sBu = smem.allocate_tensor(cutlass.BFloat16, _smem_layout(HALF_N), 128)
        sTok = smem.allocate_tensor(cutlass.Int32, cute.make_layout(BM), 16)

        # token of each of the tile's 128 sorted rows (padding rows read token 0; their results are never used)
        p = mSorted[bm * BM + tid]
        tok = cutlass.Int32(0)
        if p >= 0:
            tok = p // TOPK
        sTok[tid] = tok
        cute.arch.sync_threads()

        tiled_g2s = _g2s_tiled_copy()
        thr_g2s = tiled_g2s.get_slice(tid)

        # A: gathered rows. The smem side is partitioned as usual; the gmem side is one 16 B row chunk per copy.
        tAsA = thr_g2s.partition_D(sA)                                        # ((8,1), 8, 1)
        tAcA = thr_g2s.partition_S(cute.make_identity_tensor((BM, BK)))       # (row, k) of each copy
        gDummy = cute.make_tensor(mX.iterator, cute.make_layout((BM, BK), stride=(0, 1)))
        tAgDummy = thr_g2s.partition_S(gDummy)                                # layout of one 16 B chunk

        # B: gate rows [64*bn, 64*bn + 64) and up rows [512 + 64*bn, ...) of w13[e]
        gBg = cute.local_tile(mW13[e, None, None], (HALF_N, BK), (bn, None))
        gBu = cute.local_tile(mW13[e, None, None], (HALF_N, BK), (bn + FC1_N_TILES, None))
        tBgBg = thr_g2s.partition_S(gBg)
        tBsBg = thr_g2s.partition_D(sBg)
        tBgBu = thr_g2s.partition_S(gBu)
        tBsBu = thr_g2s.partition_D(sBu)

        # MMA partitions
        tiled_mma = _tiled_mma()
        thr_mma = tiled_mma.get_slice(tid)
        gI = cute.local_tile(mInter, (BM, HALF_N), (bm, bn))
        tCgI = thr_mma.partition_C(gI)
        tCrA = tiled_mma.make_fragment_A(thr_mma.partition_A(sA))
        tCrBg = tiled_mma.make_fragment_B(thr_mma.partition_B(sBg))
        tCrBu = tiled_mma.make_fragment_B(thr_mma.partition_B(sBu))
        accG = tiled_mma.make_fragment_C(tCgI)
        accU = tiled_mma.make_fragment_C(tCgI)
        accG.fill(0.0)
        accU.fill(0.0)

        s2r_A = cute.make_tiled_copy_A(_ldmatrix_atom(), tiled_mma)
        s2r_B = cute.make_tiled_copy_B(_ldmatrix_atom(), tiled_mma)
        thr_s2r_A = s2r_A.get_slice(tid)
        thr_s2r_B = s2r_B.get_slice(tid)
        tXsA = thr_s2r_A.partition_S(sA)
        tXrA = thr_s2r_A.retile(tCrA)
        tXsBg = thr_s2r_B.partition_S(sBg)
        tXrBg = thr_s2r_B.retile(tCrBg)
        tXsBu = thr_s2r_B.partition_S(sBu)
        tXrBu = thr_s2r_B.retile(tCrBu)

        for kt in cutlass.range(H // BK):
            # global -> shared (one stage)
            for m in cutlass.range_constexpr(cute.size(tAsA, mode=[1])):
                crd = tAcA[(0, 0), m, 0]
                row_tok = sTok[crd[0]]
                src_ptr = mX[row_tok, kt * (BK // 8) + crd[1] // 8, None].iterator
                src = cute.make_tensor(src_ptr, tAgDummy[None, m, 0].layout)
                cute.copy(tiled_g2s, src, tAsA[None, m, 0])
            cute.copy(tiled_g2s, tBgBg[None, None, None, kt], tBsBg)
            cute.copy(tiled_g2s, tBgBu[None, None, None, kt], tBsBu)
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

            # shared -> registers -> mma.sync
            for kb in cutlass.range_constexpr(BK // 16):
                cute.copy(s2r_A, tXsA[None, None, kb], tXrA[None, None, kb])
                cute.copy(s2r_B, tXsBg[None, None, kb], tXrBg[None, None, kb])
                cute.copy(s2r_B, tXsBu[None, None, kb], tXrBu[None, None, kb])
                cute.gemm(tiled_mma, accG, tCrA[None, None, kb], tCrBg[None, None, kb], accG)
                cute.gemm(tiled_mma, accU, tCrA[None, None, kb], tCrBu[None, None, kb], accU)
            cute.arch.sync_threads()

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
def fc2_kernel(mInter: cute.Tensor, mW2: cute.Tensor, mSorted: cute.Tensor, mTile: cute.Tensor, mSlot: cute.Tensor):
    tid, _, _ = cute.arch.thread_idx()
    bm, bn, _ = cute.arch.block_idx()
    e = mTile[bm]
    if e >= 0:
        smem = cutlass.utils.SmemAllocator()
        sA = smem.allocate_tensor(cutlass.BFloat16, _smem_layout(BM), 128)
        sB = smem.allocate_tensor(cutlass.BFloat16, _smem_layout(BN), 128)
        sPair = smem.allocate_tensor(cutlass.Int32, cute.make_layout(BM), 16)

        sPair[tid] = mSorted[bm * BM + tid]
        cute.arch.sync_threads()

        tiled_g2s = _g2s_tiled_copy()
        thr_g2s = tiled_g2s.get_slice(tid)
        gA = cute.local_tile(mInter, (BM, BK), (bm, None))                 # (128, 64, 8)
        gB = cute.local_tile(mW2[e, None, None], (BN, BK), (bn, None))      # (128, 64, 8)
        tAgA = thr_g2s.partition_S(gA)
        tAsA = thr_g2s.partition_D(sA)
        tBgB = thr_g2s.partition_S(gB)
        tBsB = thr_g2s.partition_D(sB)

        tiled_mma = _tiled_mma()
        thr_mma = tiled_mma.get_slice(tid)
        cC = cute.make_identity_tensor((BM, BN))
        tCcC = thr_mma.partition_C(cC)
        tCrA = tiled_mma.make_fragment_A(thr_mma.partition_A(sA))
        tCrB = tiled_mma.make_fragment_B(thr_mma.partition_B(sB))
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

        for kt in cutlass.range(I // BK):
            cute.copy(tiled_g2s, tAgA[None, None, None, kt], tAsA)
            cute.copy(tiled_g2s, tBgB[None, None, None, kt], tBsB)
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()
            for kb in cutlass.range_constexpr(BK // 16):
                cute.copy(s2r_A, tXsA[None, None, kb], tXrA[None, None, kb])
                cute.copy(s2r_B, tXsB[None, None, kb], tXrB[None, None, kb])
                cute.gemm(tiled_mma, acc, tCrA[None, None, kb], tCrB[None, None, kb], acc)
            cute.arch.sync_threads()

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
    fc1_kernel(mX, mW13, mSorted, mTile, mInter).launch(
        grid=[max_tiles, FC1_N_TILES, 1], block=[NUM_THREADS, 1, 1], smem=GEMM_SMEM_BYTES, stream=stream)
    fc2_kernel(mInter, mW2, mSorted, mTile, mSlot).launch(
        grid=[max_tiles, FC2_N_TILES, 1], block=[NUM_THREADS, 1, 1], smem=GEMM_SMEM_BYTES, stream=stream)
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
