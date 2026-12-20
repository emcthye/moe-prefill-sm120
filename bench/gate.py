#!/usr/bin/env python3
"""The correctness verdict and the input builders bench/check_prefill.py uses.

verdict(): pass = finite, rel L2 within the operator's gate and (unless scale_free) every element within
atol + rtol |ref|, with atol, rtol and max rel L2 read from bench/op/qwen4_moe_prefill/metadata.json
(benchmark_contract.correctness_tolerances.output: atol 0.01, rtol 0.02, rel L2 0.01). The elementwise atol is an
absolute number calibrated at the operating magnitudes (x ~ N(0, 1)); for the scaled-input checks only the scale-free
rel L2 decides and the elementwise excess is reported for information.
"""
import json

import numpy as np
import torch

import common as mb

E, TOPK = 256, 8


def gate():
    c = json.loads((mb.OP / "metadata.json").read_text())["benchmark_contract"]["correctness_tolerances"]["output"]
    return c["atol"], c["rtol"], c["max_rel_l2"]


def verdict(out, ref, scale_free=False):
    atol, rtol, max_rel = gate()
    o, r = out.double(), ref.double()
    rel = float((o - r).norm() / r.norm().clamp_min(1e-30))
    worst = float(((o - r).abs() - (atol + rtol * r.abs())).max())
    finite = bool(torch.isfinite(o).all())
    return {"rel_l2": rel, "worst_excess_over_tol": worst, "finite": finite,
            "pass": finite and rel <= max_rel and (scale_free or worst <= 0.0)}


def adversarial(kind, n, rng):
    if kind == "same8":
        return torch.tensor(rng.permutation(E)[:TOPK], dtype=torch.int32).repeat(n, 1)
    if kind == "spread":
        base = torch.arange(n * TOPK, dtype=torch.int32) % E
        return base.view(n, TOPK)
    if kind == "hot":
        rows = []
        for _ in range(n):
            rest = rng.permutation(np.arange(1, E))[:TOPK - 1]
            rows.append(np.concatenate([[0], rest]))
        return torch.tensor(np.stack(rows), dtype=torch.int32)
    raise ValueError(kind)


_WEIGHTS = {}


def make_inputs(inp_mod, n, ids, seed=0, x_scale=1.0):
    """Fresh x, routing and routing weights; the SAME weight tensors every time (one model layer). Kernels cache
    repacked weights by tensor identity, as vLLM does at load, so new weight tensors per check would only measure
    that cache and exhaust memory."""
    if not _WEIGHTS:
        base = inp_mod._make_inputs(n=1, seed=0)
        _WEIGHTS.update(w13=base["w13"], w2=base["w2"])
    g = torch.Generator(device="cpu").manual_seed(seed + 1000)
    return {"x": (torch.randn(n, _WEIGHTS["w13"].shape[2], generator=g) * x_scale).to(torch.bfloat16).cuda(),
            "w13": _WEIGHTS["w13"], "w2": _WEIGHTS["w2"],
            "topk_weights": torch.softmax(torch.randn(n, TOPK, generator=g), dim=1).float().cuda(),
            "topk_ids": ids.cuda()}
