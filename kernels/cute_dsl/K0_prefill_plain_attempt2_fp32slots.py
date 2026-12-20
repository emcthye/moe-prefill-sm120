"""Qwen4-35B-A3B routed-expert MoE, prefill, BF16 -- step K0: plain CuTe DSL grouped GEMM.

  out[t] = sum_k  topk_weights[t, k] * ( w2[e] @ ( silu(w13[e, :512] @ x[t]) * (w13[e, 512:] @ x[t]) ) ),  e = topk_ids[t, k]

Every GPU operation below is a self-authored CuTe DSL kernel. torch only allocates buffers and hands
over pointers and the current CUDA stream.

Kernels launched per call (all on torch's current stream, no host synchronisation):
  1. _k_zero      1 block x 256 thr   zero the per-expert row counters and fill cursors.
  2. _k_hist      ceil(8n/256) blocks atomic per-expert row count of the 8n (token, slot) pairs.
  3. _k_scan      1 block x 256 thr   per-expert tile count ceil(rows_e / BLOCK_M), exclusive prefix sum
                                      -> tile_off[0..256] (expert e owns M tiles [tile_off[e], tile_off[e+1])).
  4. _k_scatter   ceil(8n/256) blocks per-expert list of pair ids (token * 8 + slot), each expert's segment
                                      starts at tile_off[e] * BLOCK_M (padded to a multiple of BLOCK_M, so a
                                      tile never mixes experts). Row order inside an expert comes from atomics;
                                      it does not change any row's arithmetic.
  5. _k_fc1       grid (8, M_max)     gathers its 128 token rows straight from x by index, multiplies by
                                      64 gate rows + the matching 64 up rows of w13[e] (BLOCK_N = 128),
                                      epilogue silu(gate) * up -> bf16 intermediate (sorted rows x 512).
  6. _k_fc2       grid (16, M_max)    intermediate @ w2[e]^T, fp32 result written to slot buffer row
                                      (token * 8 + slot) -- an (n, 8, 2048) fp32 buffer.
  7. _k_finalize  grid n x 256 thr    out[t] = bf16( sum_k w[t,k] * slot[t,k] ), slots summed in fixed order 0..7.

Tile schedule: M_max = ceil(8n / 128) + 256 depends only on n. A block of M tile t finds its expert from the
device prefix sums (tile_off) and does nothing if t is past the last active tile.

Mainloop (FC1 and FC2): global -> shared with cp.async (16 B per copy), ONE stage, shared -> registers with
ldmatrix, warp-level mma.sync m16n8k16 BF16 -> FP32. BLOCK_M 128, BLOCK_N 128, BLOCK_K 64, 128 threads (4 warps,
2 x 2 warp grid). Shared-memory tiles are K-major with the Swizzle<3,3,3> atom (8 x 64 bf16) that the ldmatrix
path needs to be bank-conflict free.

Numerics: fp32 accumulation everywhere; the SiLU-gate product is rounded once to bf16 (allowed by the
contract); FC2 results stay fp32 in the slot buffer; the output is rounded once to bf16. Deterministic: no float
atomics, fixed slot summation order.
"""
import torch
import torch.nn as nn

import cuda.bindings.driver as cuda_drv
import cutlass
import cutlass.cute as cute
import cutlass.utils
from cutlass.cute.runtime import make_ptr
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm

# Problem geometry (Qwen4-35B-A3B routed experts).
E, TOPK, H, I = 256, 8, 2048, 512
# One fixed tile configuration for both GEMMs and every n.
BM, BN, BK = 128, 128, 64
NUM_THREADS = 128
FC1_HALF = BN // 2          # an FC1 block covers 64 gate columns + the matching 64 up columns
COPY_ELEMS = 8              # 128-bit cp.async = 8 bf16
LOG2E = 1.4426950408889634
PREP_THREADS = 256
SMEM_FC = 36 * 1024         # 16 KiB A + 16 KiB B (+ small expert slot and alignment)
SMEM_SCAN = 2 * 1024

_make_rmem = getattr(cute, "make_rmem_tensor", None) or cute.make_fragment


# ----------------------------------------------------------------------------------------------
# Small inline-PTX helpers (integer atomics for the routing list, ex2 for SiLU).
# ----------------------------------------------------------------------------------------------
def _atomic_add_i32(ptr, val):
    """atom.global.add.u32 on a global int32 address; returns the previous value."""
    res = llvm.inline_asm(
        ir.IntegerType.get_signless(32),
        [ptr.toint().ir_value(), cutlass.Int32(val).ir_value()],
        "atom.global.add.u32 $0, [$1], $2;",
        "=r,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )
    return cutlass.Int32(res)


def _exp2(x):
    res = llvm.inline_asm(
        ir.F32Type.get(),
        [cutlass.Float32(x).ir_value()],
        "ex2.approx.ftz.f32 $0, $1;",
        "=f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )
    return cutlass.Float32(res)


# ----------------------------------------------------------------------------------------------
# Layout / atom builders (trace-time Python, shared by FC1 and FC2).
# ----------------------------------------------------------------------------------------------
def _smem_layout_kmajor(rows):
    """K-major (rows, BK) bf16 tile: Swizzle<3,3,3> over an 8 x 64 atom (ldmatrix friendly)."""
    atom = cute.make_composed_layout(
        cute.make_swizzle(3, 3, 3), 0, cute.make_layout((8, BK), stride=(BK, 1))
    )
    return cute.tile_to_shape(atom, (rows, BK), (0, 1))


def _g2s_tiled_copy():
    """128 threads, 16 rows x 8 threads per row, 8 bf16 (16 B) per cp.async."""
    atom = cute.make_copy_atom(
        cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.cpasync.LoadCacheMode.GLOBAL),
        cutlass.BFloat16,
        num_bits_per_copy=128,
    )
    thr_per_row = BK // COPY_ELEMS
    thr_layout = cute.make_layout((NUM_THREADS // thr_per_row, thr_per_row), stride=(thr_per_row, 1))
    val_layout = cute.make_layout((1, COPY_ELEMS))
    return cute.make_tiled_copy_tv(atom, thr_layout, val_layout)


def _tiled_mma():
    """mma.sync m16n8k16 BF16 -> FP32, 2 x 2 warps; N permuted to 32 so ldmatrix.x4 feeds B."""
    op = cute.nvgpu.warp.MmaF16BF16Op(cutlass.BFloat16, cutlass.Float32, (16, 8, 16))
    return cute.make_tiled_mma(op, cute.make_layout((2, 2, 1)), permutation_mnk=(32, 32, 16))


def _s2r_copies(tiled_mma):
    atom_a = cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4), cutlass.BFloat16)
    atom_b = cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4), cutlass.BFloat16)
    return cute.make_tiled_copy_A(atom_a, tiled_mma), cute.make_tiled_copy_B(atom_b, tiled_mma)


# ----------------------------------------------------------------------------------------------
# Routing preparation kernels.
# ----------------------------------------------------------------------------------------------
@cute.kernel
def _k_zero(mCnt: cute.Tensor, mFill: cute.Tensor):
    tidx, _, _ = cute.arch.thread_idx()
    mCnt[tidx] = cutlass.Int32(0)
    mFill[tidx] = cutlass.Int32(0)


@cute.kernel
def _k_hist(mIds1: cute.Tensor, mCnt: cute.Tensor, total: cutlass.Int32):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    i = bidx * PREP_THREADS + tidx
    if i < total:
        e = mIds1[i]
        if e >= 0:
            if e < E:
                _atomic_add_i32(mCnt.iterator + e, 1)


@cute.kernel
def _k_scan(mCnt: cute.Tensor, mOff: cute.Tensor):
    tidx, _, _ = cute.arch.thread_idx()
    smem = cutlass.utils.SmemAllocator()
    sScan = smem.allocate_tensor(cutlass.Int32, cute.make_layout(E), 16)
    tiles = (mCnt[tidx] + (BM - 1)) // BM
    sScan[tidx] = tiles
    cute.arch.barrier()
    # Hillis-Steele inclusive scan over the 256 per-expert tile counts.
    for s in cutlass.range_constexpr(8):
        d = 1 << s
        v = sScan[tidx]
        if tidx >= d:
            v = v + sScan[tidx - d]
        cute.arch.barrier()
        sScan[tidx] = v
        cute.arch.barrier()
    incl = sScan[tidx]
    mOff[tidx] = incl - tiles
    if tidx == E - 1:
        mOff[E] = incl


@cute.kernel
def _k_scatter(mIds1: cute.Tensor, mOff: cute.Tensor, mFill: cute.Tensor, mSorted: cute.Tensor,
               total: cutlass.Int32):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    i = bidx * PREP_THREADS + tidx
    if i < total:
        e = mIds1[i]
        if e >= 0:
            if e < E:
                pos = _atomic_add_i32(mFill.iterator + e, 1)
                mSorted[mOff[e] * BM + pos] = i          # pair id = token * 8 + slot


# ----------------------------------------------------------------------------------------------
# FC1: gather rows of x, x @ [gate; up]^T, silu(gate) * up -> bf16 intermediate.
# ----------------------------------------------------------------------------------------------
@cute.kernel
def _k_fc1(mX: cute.Tensor, mW13: cute.Tensor, mInter: cute.Tensor, mCnt: cute.Tensor,
           mOff: cute.Tensor, mSorted: cute.Tensor):
    tidx, _, _ = cute.arch.thread_idx()
    j, t, _ = cute.arch.block_idx()          # j: N tile (64 intermediate columns), t: M tile

    smem = cutlass.utils.SmemAllocator()
    sA = smem.allocate_tensor(cutlass.BFloat16, _smem_layout_kmajor(BM), 128)
    sBg = smem.allocate_tensor(cutlass.BFloat16, _smem_layout_kmajor(FC1_HALF), 128)
    sBu = smem.allocate_tensor(cutlass.BFloat16, _smem_layout_kmajor(FC1_HALF), 128)
    sE = smem.allocate_tensor(cutlass.Int32, cute.make_layout(4), 16)

    # Which expert owns M tile t?  (exactly one expert e has tile_off[e] <= t < tile_off[e+1])
    if tidx == 0:
        sE[0] = cutlass.Int32(-1)
    cute.arch.barrier()
    for q in cutlass.range_constexpr(E // NUM_THREADS):
        ec = tidx + q * NUM_THREADS
        lo = mOff[ec]
        hi = mOff[ec + 1]
        if lo <= t:
            if t < hi:
                sE[0] = ec
    cute.arch.barrier()
    e = sE[0]

    if e >= 0:
        cnt = mCnt[e]
        row0 = (t - mOff[e]) * BM            # first row of this tile inside expert e's list

        g2s = _g2s_tiled_copy()
        thr_g2s = g2s.get_slice(tidx)

        # A operand: each copied row r of the tile is token row (pair // 8) of x. A thread owns 8 rows;
        # for each one we build a (BM, H) view with row stride 0 based at that token's row, so the
        # standard tiled-copy partition yields exactly that row's addresses.
        tAsA = thr_g2s.partition_D(sA)
        tAcA = thr_g2s.partition_S(cute.make_identity_tensor((BM, BK)))
        a_src = []
        for i in cutlass.range_constexpr(cute.size(tAsA, mode=[1])):
            r = tAcA[0, i, 0][0]
            pair = cutlass.Int32(0)          # padded rows read token 0; their results are never stored
            if row0 + r < cnt:
                pair = mSorted[t * BM + r]
            x_row = mX[pair // TOPK, None]
            v = cute.make_tensor(x_row.iterator, cute.make_layout((BM, H), stride=(0, 1)))
            a_src.append(thr_g2s.partition_S(cute.local_tile(v, (BM, BK), (0, None))))

        # B operand: 64 gate rows [64j, 64j+64) and 64 up rows [512+64j, ...) of w13[e].
        blocks_per_expert = (2 * I) // FC1_HALF
        gBg = cute.local_tile(mW13, (FC1_HALF, BK), (e * blocks_per_expert + j, None))
        gBu = cute.local_tile(mW13, (FC1_HALF, BK), (e * blocks_per_expert + I // FC1_HALF + j, None))
        tBgG = thr_g2s.partition_S(gBg)
        tBsG = thr_g2s.partition_D(sBg)
        tBgU = thr_g2s.partition_S(gBu)
        tBsU = thr_g2s.partition_D(sBu)

        tiled_mma = _tiled_mma()
        thr_mma = tiled_mma.get_slice(tidx)
        gI = cute.local_tile(mInter, (BM, FC1_HALF), (t, j))
        tCgI = thr_mma.partition_C(gI)
        tCsA = thr_mma.partition_A(sA)
        tCsBg = thr_mma.partition_B(sBg)
        tCsBu = thr_mma.partition_B(sBu)
        tCrA = tiled_mma.make_fragment_A(tCsA)
        tCrBg = tiled_mma.make_fragment_B(tCsBg)
        tCrBu = tiled_mma.make_fragment_B(tCsBu)
        acc_g = tiled_mma.make_fragment_C(tCgI)
        acc_u = tiled_mma.make_fragment_C(tCgI)
        acc_g.fill(0.0)
        acc_u.fill(0.0)

        s2r_a, s2r_b = _s2r_copies(tiled_mma)
        thr_s2r_a = s2r_a.get_slice(tidx)
        thr_s2r_b = s2r_b.get_slice(tidx)
        tXsA = thr_s2r_a.partition_S(sA)
        tXrA = thr_s2r_a.retile(tCrA)
        tXsBg = thr_s2r_b.partition_S(sBg)
        tXrBg = thr_s2r_b.retile(tCrBg)
        tXsBu = thr_s2r_b.partition_S(sBu)
        tXrBu = thr_s2r_b.retile(tCrBu)

        for kt in range(H // BK):
            for i in cutlass.range_constexpr(len(a_src)):
                cute.copy(g2s, a_src[i][None, i, None, kt], tAsA[None, i, None])
            cute.copy(g2s, tBgG[None, None, None, kt], tBsG)
            cute.copy(g2s, tBgU[None, None, None, kt], tBsU)
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
            cute.arch.barrier()
            for kb in cutlass.range_constexpr(BK // 16):
                cute.copy(s2r_a, tXsA[None, None, kb], tXrA[None, None, kb])
                cute.copy(s2r_b, tXsBg[None, None, kb], tXrBg[None, None, kb])
                cute.copy(s2r_b, tXsBu[None, None, kb], tXrBu[None, None, kb])
                cute.gemm(tiled_mma, acc_g, tCrA[None, None, kb], tCrBg[None, None, kb], acc_g)
                cute.gemm(tiled_mma, acc_u, tCrA[None, None, kb], tCrBu[None, None, kb], acc_u)
            cute.arch.barrier()

        # Epilogue: silu(gate) * up in fp32, one bf16 rounding, stored in sorted-row order.
        for q in cutlass.range_constexpr(cute.size(acc_g)):
            g = acc_g[q]
            s = g / (cutlass.Float32(1.0) + _exp2(-g * LOG2E))
            tCgI[q] = (s * acc_u[q]).to(cutlass.BFloat16)


# ----------------------------------------------------------------------------------------------
# FC2: intermediate @ w2[e]^T -> fp32 rows of the (n * 8, 2048) slot buffer.
# ----------------------------------------------------------------------------------------------
@cute.kernel
def _k_fc2(mInter: cute.Tensor, mW2: cute.Tensor, mSlot: cute.Tensor, mCnt: cute.Tensor,
           mOff: cute.Tensor, mSorted: cute.Tensor):
    tidx, _, _ = cute.arch.thread_idx()
    j, t, _ = cute.arch.block_idx()          # j: N tile (128 hidden columns), t: M tile

    smem = cutlass.utils.SmemAllocator()
    sA = smem.allocate_tensor(cutlass.BFloat16, _smem_layout_kmajor(BM), 128)
    sB = smem.allocate_tensor(cutlass.BFloat16, _smem_layout_kmajor(BN), 128)
    sE = smem.allocate_tensor(cutlass.Int32, cute.make_layout(4), 16)

    if tidx == 0:
        sE[0] = cutlass.Int32(-1)
    cute.arch.barrier()
    for q in cutlass.range_constexpr(E // NUM_THREADS):
        ec = tidx + q * NUM_THREADS
        lo = mOff[ec]
        hi = mOff[ec + 1]
        if lo <= t:
            if t < hi:
                sE[0] = ec
    cute.arch.barrier()
    e = sE[0]

    if e >= 0:
        cnt = mCnt[e]
        row0 = (t - mOff[e]) * BM

        g2s = _g2s_tiled_copy()
        thr_g2s = g2s.get_slice(tidx)
        gA = cute.local_tile(mInter, (BM, BK), (t, None))
        tAgA = thr_g2s.partition_S(gA)
        tAsA = thr_g2s.partition_D(sA)
        gB = cute.local_tile(mW2, (BN, BK), (e * (H // BN) + j, None))
        tBgB = thr_g2s.partition_S(gB)
        tBsB = thr_g2s.partition_D(sB)

        tiled_mma = _tiled_mma()
        thr_mma = tiled_mma.get_slice(tidx)
        tCsA = thr_mma.partition_A(sA)
        tCsB = thr_mma.partition_B(sB)
        tCrA = tiled_mma.make_fragment_A(tCsA)
        tCrB = tiled_mma.make_fragment_B(tCsB)
        # (BM, BN) shape-only view used to size the accumulator fragment.
        acc_shape_view = cute.make_tensor(mSlot.iterator, cute.make_layout((BM, BN), stride=(BN, 1)))
        acc = tiled_mma.make_fragment_C(thr_mma.partition_C(acc_shape_view))
        acc.fill(0.0)

        s2r_a, s2r_b = _s2r_copies(tiled_mma)
        thr_s2r_a = s2r_a.get_slice(tidx)
        thr_s2r_b = s2r_b.get_slice(tidx)
        tXsA = thr_s2r_a.partition_S(sA)
        tXrA = thr_s2r_a.retile(tCrA)
        tXsB = thr_s2r_b.partition_S(sB)
        tXrB = thr_s2r_b.retile(tCrB)

        for kt in range(I // BK):
            cute.copy(g2s, tAgA[None, None, None, kt], tAsA)
            cute.copy(g2s, tBgB[None, None, None, kt], tBsB)
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
            cute.arch.barrier()
            for kb in cutlass.range_constexpr(BK // 16):
                cute.copy(s2r_a, tXsA[None, None, kb], tXrA[None, None, kb])
                cute.copy(s2r_b, tXsB[None, None, kb], tXrB[None, None, kb])
                cute.gemm(tiled_mma, acc, tCrA[None, None, kb], tCrB[None, None, kb], acc)
            cute.arch.barrier()

        # Epilogue: scatter valid rows to slot-buffer row (token * 8 + slot), fp32.
        tCcC = thr_mma.partition_C(cute.make_identity_tensor((BM, BN)))
        for q in cutlass.range_constexpr(cute.size(acc)):
            m = tCcC[q][0]
            nn = tCcC[q][1]
            if row0 + m < cnt:
                pair = mSorted[t * BM + m]
                mSlot[pair, j * BN + nn] = acc[q]


# ----------------------------------------------------------------------------------------------
# Finalize: out[t] = bf16( sum_k w[t, k] * slot[t, k] ), fixed slot order.
# ----------------------------------------------------------------------------------------------
@cute.kernel
def _k_finalize(mSlot3: cute.Tensor, mOut3: cute.Tensor, mIds: cute.Tensor, mTW: cute.Tensor):
    tidx, _, _ = cute.arch.thread_idx()      # column chunk: hidden columns [8 * tidx, 8 * tidx + 8)
    t, _, _ = cute.arch.block_idx()          # token
    acc = _make_rmem(cute.make_layout(COPY_ELEMS), cutlass.Float32)
    acc.fill(0.0)
    rv = _make_rmem(cute.make_layout(COPY_ELEMS), cutlass.Float32)
    for k in cutlass.range_constexpr(TOPK):
        e = mIds[t, k]
        w = mTW[t, k]
        if e >= 0:
            rv.store(mSlot3[t * TOPK + k, tidx, None].load())
            for q in cutlass.range_constexpr(COPY_ELEMS):
                acc[q] = acc[q] + rv[q] * w
    rout = _make_rmem(cute.make_layout(COPY_ELEMS), cutlass.BFloat16)
    for q in cutlass.range_constexpr(COPY_ELEMS):
        rout[q] = acc[q].to(cutlass.BFloat16)
    mOut3[t, tidx, None].store(rout.load())


# ----------------------------------------------------------------------------------------------
# Host-side JIT entry: builds tensor views from raw pointers (n is a runtime value) and launches.
# ----------------------------------------------------------------------------------------------
@cute.jit
def _moe_host(x_p: cute.Pointer, w13_p: cute.Pointer, w2_p: cute.Pointer, tw_p: cute.Pointer,
              ids_p: cute.Pointer, cnt_p: cute.Pointer, fill_p: cute.Pointer, off_p: cute.Pointer,
              srt_p: cute.Pointer, inter_p: cute.Pointer, slot_p: cute.Pointer, out_p: cute.Pointer,
              n: cutlass.Int32, m_tiles: cutlass.Int32, stream: cuda_drv.CUstream):
    total = n * TOPK
    rows = m_tiles * BM
    mX = cute.make_tensor(x_p, cute.make_layout((n, H), stride=(H, 1)))
    mW13 = cute.make_tensor(w13_p, cute.make_layout((E * 2 * I, H), stride=(H, 1)))
    mW2 = cute.make_tensor(w2_p, cute.make_layout((E * H, I), stride=(I, 1)))
    mTW = cute.make_tensor(tw_p, cute.make_layout((n, TOPK), stride=(TOPK, 1)))
    mIds = cute.make_tensor(ids_p, cute.make_layout((n, TOPK), stride=(TOPK, 1)))
    mIds1 = cute.make_tensor(ids_p, cute.make_layout(total))
    mCnt = cute.make_tensor(cnt_p, cute.make_layout(E))
    mFill = cute.make_tensor(fill_p, cute.make_layout(E))
    mOff = cute.make_tensor(off_p, cute.make_layout(E + 1))
    mSorted = cute.make_tensor(srt_p, cute.make_layout(rows))
    mInter = cute.make_tensor(inter_p, cute.make_layout((rows, I), stride=(I, 1)))
    mSlot = cute.make_tensor(slot_p, cute.make_layout((total, H), stride=(H, 1)))
    mSlot3 = cute.make_tensor(slot_p, cute.make_layout((total, H // COPY_ELEMS, COPY_ELEMS),
                                                      stride=(H, COPY_ELEMS, 1)))
    mOut3 = cute.make_tensor(out_p, cute.make_layout((n, H // COPY_ELEMS, COPY_ELEMS),
                                                    stride=(H, COPY_ELEMS, 1)))
    prep_blocks = (total + (PREP_THREADS - 1)) // PREP_THREADS

    _k_zero(mCnt, mFill).launch(grid=[1, 1, 1], block=[E, 1, 1], stream=stream)
    _k_hist(mIds1, mCnt, total).launch(grid=[prep_blocks, 1, 1], block=[PREP_THREADS, 1, 1],
                                       stream=stream)
    _k_scan(mCnt, mOff).launch(grid=[1, 1, 1], block=[E, 1, 1], smem=SMEM_SCAN, stream=stream)
    _k_scatter(mIds1, mOff, mFill, mSorted, total).launch(
        grid=[prep_blocks, 1, 1], block=[PREP_THREADS, 1, 1], stream=stream)
    _k_fc1(mX, mW13, mInter, mCnt, mOff, mSorted).launch(
        grid=[I // FC1_HALF, m_tiles, 1], block=[NUM_THREADS, 1, 1], smem=SMEM_FC, stream=stream)
    _k_fc2(mInter, mW2, mSlot, mCnt, mOff, mSorted).launch(
        grid=[H // BN, m_tiles, 1], block=[NUM_THREADS, 1, 1], smem=SMEM_FC, stream=stream)
    _k_finalize(mSlot3, mOut3, mIds, mTW).launch(
        grid=[n, 1, 1], block=[H // COPY_ELEMS, 1, 1], stream=stream)


_COMPILED = {}


def _ptr(dtype, t):
    return make_ptr(dtype, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)


def _aligned(t):
    """Contiguous and 16-byte aligned (layout glue only; a no-op for ordinary inputs)."""
    t = t.contiguous()
    if t.data_ptr() % 16 != 0:
        t = t.clone()
    return t


class Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor, w13: torch.Tensor, w2: torch.Tensor, topk_weights: torch.Tensor,
                topk_ids: torch.Tensor) -> torch.Tensor:
        n = int(x.shape[0])
        dev = x.device
        out = torch.empty(n, H, dtype=torch.bfloat16, device=dev)
        if n == 0:
            return out
        x = _aligned(x)
        w13 = _aligned(w13)
        w2 = _aligned(w2)
        tw = topk_weights if topk_weights.dtype == torch.float32 else topk_weights.float()
        tw = _aligned(tw)
        ids = topk_ids if topk_ids.dtype == torch.int32 else topk_ids.to(torch.int32)
        ids = _aligned(ids)

        # Scratch sized by n only (never by routing contents).
        m_tiles = (n * TOPK + BM - 1) // BM + E
        rows = m_tiles * BM
        cnt = torch.empty(E, dtype=torch.int32, device=dev)
        fill = torch.empty(E, dtype=torch.int32, device=dev)
        off = torch.empty(E + 1, dtype=torch.int32, device=dev)
        srt = torch.empty(rows, dtype=torch.int32, device=dev)
        inter = torch.empty(rows, I, dtype=torch.bfloat16, device=dev)
        slot = torch.empty(n * TOPK, H, dtype=torch.float32, device=dev)

        args = (
            _ptr(cutlass.BFloat16, x), _ptr(cutlass.BFloat16, w13), _ptr(cutlass.BFloat16, w2),
            _ptr(cutlass.Float32, tw), _ptr(cutlass.Int32, ids), _ptr(cutlass.Int32, cnt),
            _ptr(cutlass.Int32, fill), _ptr(cutlass.Int32, off), _ptr(cutlass.Int32, srt),
            _ptr(cutlass.BFloat16, inter), _ptr(cutlass.Float32, slot), _ptr(cutlass.BFloat16, out),
        )
        stream = cuda_drv.CUstream(torch.cuda.current_stream(dev).cuda_stream)
        key = (dev.index,)
        fn = _COMPILED.get(key)
        if fn is None:  # one compile per static configuration; n is a runtime argument
            fn = cute.compile(_moe_host, *args, n, m_tiles, stream)
            _COMPILED[key] = fn
        fn(*args, n, m_tiles, stream)
        return out
