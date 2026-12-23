#!/usr/bin/env python3
"""Shared harness pieces: module loading, the vLLM Triton baselines, the correctness controls, error metrics and the
CUDA-graph timer. bench/prefill_bench.py, bench/check_prefill.py and bench/profile_target.py import this.

Timing (time_graph): the call is captured in a CUDA graph, replayed for WARMUP_S seconds to let the GPU settle, and then
replayed REPS times with timing. Before every timed replay a read-only pass
over FLUSH_MIB of memory evicts the weights from L2 (a read flush leaves clean lines, so the timed kernel pays no
write-back), as happens in serving where 39 other layers run in between. CUDA events around each replay give the
time; the flush is outside the events. Reported: median, p10, p90 in us. Run under bench/run.sh (locks the SM clock).
"""
import importlib.util
import json
import os
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
OP = ROOT / "bench" / "op" / "qwen4_moe_prefill"
FLUSH_MIB = 512
REPS = 100
WARMUP_S = float(os.environ.get("WARMUP_S", 3))  # seconds of replays before the timed ones


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---- implementations: make(inputs) -> callable() returning the output tensor --------------------------------------

def make_vllm_triton(inp):
    from vllm.model_executor.layers.fused_moe import fused_experts

    def call():
        return fused_experts(inp["x"], inp["w13"], inp["w2"], inp["topk_weights"], inp["topk_ids"])
    return call


def make_vllm_triton_tuned(inp):
    """vLLM's Triton fused_experts with the tiles in bench/configs (nearest tuned token count, as vLLM does)."""
    import vllm.model_executor.layers.fused_moe.fused_moe as fm
    from vllm.model_executor.layers.fused_moe import fused_experts
    dev = torch.cuda.get_device_name().replace(" ", "_")
    table = {int(k): v for k, v in json.loads(
        (ROOT / "bench" / "configs" / f"E=256,N=512,device_name={dev}.json").read_text()).items()}
    m = inp["x"].shape[0]
    cfg = table[min(table, key=lambda k: abs(k - m))]

    def call():
        orig = fm.try_get_optimal_moe_config
        fm.try_get_optimal_moe_config = lambda *a, **k: dict(cfg)
        try:
            return fused_experts(inp["x"], inp["w13"], inp["w2"], inp["topk_weights"], inp["topk_ids"])
        finally:
            fm.try_get_optimal_moe_config = orig
    return call


def make_file(path):
    def make(inp):
        mod = load(Path(path), "candidate")
        model = mod.Model().cuda()
        return lambda: model(**inp)
    return make


def _torch_moe(inp, swap=False, drop_lowest=False):
    """Plain PyTorch in fp32 with the given bug, for the controls."""
    x, w13, w2, tw, ids = inp["x"].float(), inp["w13"], inp["w2"], inp["topk_weights"].clone(), inp["topk_ids"]
    inter = w2.shape[2]
    if drop_lowest:
        tw.scatter_(1, tw.argmin(1, keepdim=True), 0.0)
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    for e in torch.unique(ids).tolist():
        rows, slots = (ids == e).nonzero(as_tuple=True)
        h = x[rows] @ w13[e].float().t()
        g, u = (h[:, inter:], h[:, :inter]) if swap else (h[:, :inter], h[:, inter:])
        out.index_add_(0, rows, (F.silu(g) * u) @ w2[e].float().t() * tw[rows, slots].unsqueeze(1))
    return out.to(torch.bfloat16)


# Controls (must FAIL the correctness gate; they show the gate catches real bugs)
IMPLS = {
    "ctl_swap_gate_up": lambda inp: (lambda: _torch_moe(inp, swap=True)),           # silu(up) * gate
    "ctl_drop_one_expert": lambda inp: (lambda: _torch_moe(inp, drop_lowest=True)),  # lowest-weight slot skipped
}


# ---- correctness and timing ----------------------------------------------------------------------------------------

def errors(out, ref):
    o, r = out.double(), ref.double()
    d = (o - r).abs()
    return {"rel_l2": float((o - r).norm() / r.norm().clamp_min(1e-30)), "max_abs": float(d.max()),
            "max_abs_over_ref_absmax": float(d.max() / r.abs().max()),
            # smallest (atol) that passes |d| <= atol + 0.02 |ref| everywhere, for choosing the gate
            "atol_needed_at_rtol_0.02": float((d - 0.02 * r.abs()).clamp_min(0).max())}


def time_graph(call):
    flush = torch.empty(FLUSH_MIB << 20, dtype=torch.uint8, device="cuda")
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            call()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        call()
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(REPS)]
    # The first replays can run up to 5% slower than the steady state (K14c: 1,438 us, then 1,380 us).
    t_end = time.perf_counter() + WARMUP_S
    while time.perf_counter() < t_end:
        for _ in range(50):
            g.replay()
        torch.cuda.synchronize()
    for a, b in ev:
        flush.sum(dtype=torch.int32)  # read-only L2 eviction, outside the timed window
        a.record()
        g.replay()
        b.record()
    torch.cuda.synchronize()
    us = sorted(a.elapsed_time(b) * 1e3 for a, b in ev)
    return {"us_median": round(statistics.median(us), 2), "us_p10": round(us[len(us) // 10], 2),
            "us_p90": round(us[(9 * len(us)) // 10], 2)}
