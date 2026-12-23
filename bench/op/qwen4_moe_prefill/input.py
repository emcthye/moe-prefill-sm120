"""Inputs for the Qwen4-35B-A3B routed experts at prefill (BF16), as served by vLLM on one RTX PRO
6000 Blackwell Server Edition (61 users at 128K context, chunked prefill, max-num-batched-tokens 8192).

Geometry (the checkpoint's): 256 experts, top-8, hidden 2048, expert intermediate 512, SiLU-gated.

Routing is real: each shape's topk_ids is a prefill step taken from vLLM serving Qwen4 in config P on ~126K-token
LongBench-v2 prompts: C consecutive tokens of one prompt at one layer, plus D decode tokens of other users at that
layer (7646 = 7616 + 30, config P's prefill step). bench/trace/select_prefill_samples.py picked the samples and wrote
routing.npz next to this file (key "<sample>_<n>": "median" = median distinct-expert count, "skewed" = the 90th
percentile of the hottest-expert row count).
routing-mixed.npz holds other batches (shapes-mixed.json): mixed prompts and even routing, from bench/trace/mixed_routing.py.

Weights, activations and routing weights are synthetic, as for qwen4_moe_decode (their values do not change how many
bytes a kernel moves; they set realistic magnitudes for the correctness check):
  w13, w2        normal, std 0.027 (the checkpoint's expert weights measure 0.026-0.030 across layers)
  x              normal, std 1 (the MoE input follows an RMSNorm)
  topk_weights   softmax of normal logits over each token's 8 experts, so each row sums to 1 (norm_topk_prob)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

E, TOPK, H, I = 256, 8, 2048, 512
W_STD = 0.027
ROUTING_FILE = Path(__file__).resolve().parent / "routing.npz"
MIXED_FILE = ROUTING_FILE.with_name("routing-mixed.npz")  # shapes-mixed.json, from bench/trace/mixed_routing.py


def routing(n: int, sample: str = "median") -> torch.Tensor:
    key = f"{sample}_{n}"
    z = np.load(ROUTING_FILE if sample in ("median", "skewed") else MIXED_FILE)
    if key not in z.files:
        raise ValueError(f"no traced routing {key}; have {sorted(z.files)}")
    return torch.from_numpy(z[key].astype(np.int32))


def _make_inputs(n: int, seed: int = 0, sample: str = "median") -> dict:
    """n prefill tokens. Weights are the same for every shape (one model layer); x and topk_weights depend on seed."""
    dev = "cuda"
    topk_ids = routing(n, sample).to(dev)
    g = torch.Generator(device=dev).manual_seed(1234)
    w13 = (torch.randn(E, 2 * I, H, device=dev, generator=g) * W_STD).to(torch.bfloat16)  # rows [0,I) gate, [I,2I) up
    w2 = (torch.randn(E, H, I, device=dev, generator=g) * W_STD).to(torch.bfloat16)
    gx = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn(n, H, device=dev, generator=gx).to(torch.bfloat16)
    topk_weights = torch.softmax(torch.randn(n, TOPK, device=dev, generator=gx), dim=-1).float()
    return {"x": x, "w13": w13, "w2": w2, "topk_weights": topk_weights, "topk_ids": topk_ids}
