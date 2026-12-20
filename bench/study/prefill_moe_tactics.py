#!/usr/bin/env python3
"""Room study, prefill MoE expert GEMMs: time every FC1 and FC2 kernel variant (tactic) flashinfer's cutlass_fused_moe
offers at the prefill step's shape, so the in-model times (vLLM's warm-up picked FC1 Fused_Moe_Kernel_sm80 64x128x64
3-stage, FC2 MoeFCGemm 128x128x64) can be compared standalone with the same kernels, and the best existing variant
is known.

For each tactic index (profile_ids=[g1, g2], absolute indices into flashinfer's combined list; -1 = default for the
other GEMM): one torch-profiler pass of ITERS calls with L2 flushed (read-only pass) before each call; reported is the
mean us per call of each MoE kernel, keyed by its tile shape from the kernel name. Indices are tried upward until
flashinfer rejects one.
Usage: bench/run.sh <gpu> prefill-moe-tactics python bench/study/prefill_moe_tactics.py [--tokens 7646]
"""
import argparse
import json
import re
from collections import defaultdict

import torch

E, TOPK, H, I = 256, 8, 2048, 512
FLUSH_MIB, ITERS = 512, 10


def emit(**k):
    print(json.dumps(k), flush=True)


def label(name):
    if "Fused_Moe_Kernel" in name:
        m = re.search(r"bfloat16_t, (\d+), (\d+), (\d+), (\d+), \(fused_moe::Activation_Type\)", name)
        return "fc1_fused_moe_sm80", "x".join(m.groups()[:3]) + f"s{m.group(4)}" if m else "?"
    if "MoeFCGemm" in name:
        m = re.search(r"GemmShapeILi(\d+)ELi(\d+)ELi(\d+)EEE", name)
        return "moefcgemm", "x".join(m.groups()) if m else "?"
    for key, lab in [("expandInputRows", "expand_input_rows"), ("finalizeMoeRouting", "finalize_routing"),
                     ("PrefixSum", "expert_prefix_sum")]:
        if key in name:
            return lab, ""
    return None, None


def kernel_times(call, flush):
    from torch.profiler import ProfilerActivity, profile
    call()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        for _ in range(ITERS):
            flush.sum(dtype=torch.int32)
            call()
        torch.cuda.synchronize()
    acc = defaultdict(float)
    for e in p.events():
        if e.device_type.name != "CUDA":
            continue
        lab, tile = label(e.name)
        if lab:
            acc[(lab, tile)] += e.device_time / ITERS
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=7646)
    ap.add_argument("--chunk", help="real routing: int32 [7616, 8] from bench/study/export_chunk.py (+30 uniform "
                    "decode rows); --tokens then takes the first rows")
    ap.add_argument("--max-index", type=int, default=400)
    a = ap.parse_args()
    T = a.tokens
    torch.manual_seed(0)
    dev = "cuda"
    w13 = (torch.randn(E, 2 * I, H, device=dev) * 0.027).to(torch.bfloat16)
    w2 = (torch.randn(E, H, I, device=dev) * 0.027).to(torch.bfloat16)
    x = torch.randn(T, H, device=dev).to(torch.bfloat16)
    ids = torch.rand(T, E, device=dev).topk(TOPK, dim=-1).indices.to(torch.int32)
    if a.chunk:
        import numpy as np
        real = torch.from_numpy(np.fromfile(a.chunk, dtype=np.int32).reshape(-1, TOPK)).to(dev)
        ids = torch.cat([real, ids[: max(0, T - len(real))]])[:T].contiguous()
    tw = torch.softmax(torch.randn(T, TOPK, device=dev), dim=-1).float()
    flush = torch.empty(FLUSH_MIB << 20, dtype=torch.uint8, device=dev)
    from flashinfer.fused_moe import cutlass_fused_moe
    w31 = torch.cat([w13[:, I:], w13[:, :I]], dim=1).contiguous()
    out = torch.empty_like(x)
    base = dict(input=x, token_selected_experts=ids, token_final_scales=tw, fc1_expert_weights=w31,
                fc2_expert_weights=w2, output_dtype=torch.bfloat16, quant_scales=[], output=out)
    cutlass_fused_moe(**base)
    ref = out.clone()
    fails = 0
    for idx in range(a.max_index):
        res = {}
        for which, pid in (("g1", [idx, -1]), ("g2", [-1, idx])):
            try:
                call = lambda: cutlass_fused_moe(**base, profile_ids=pid)
                call()
                torch.cuda.synchronize()
                err = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
                kt = kernel_times(call, flush)
                res[which] = {"rel_err": err, "kernels": {f"{k[0]}:{k[1]}": round(v, 1) for k, v in kt.items()}}
            except Exception as e:  # noqa: BLE001
                res[which] = {"error": repr(e)[:160]}
        emit(index=idx, **res)
        fails = fails + 1 if all("error" in r for r in res.values()) else 0
        if fails >= 3:
            break


if __name__ == "__main__":
    main()
