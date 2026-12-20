#!/usr/bin/env python3
"""MoE share of a decode step, from one vLLM torch-profiler trace (bench/e2e/load.py --profile-seconds).

Every GPU kernel in the trace (category "kernel", CUDA-graph replays included) is summed by name and classed as
routed-expert MoE if its name matches MOE below (FlashInfer CUTLASS MoE, vLLM Triton fused_moe and its alignment /
sum kernels, and the candidate's TileLang kernels, which TileLang names "kernel_kernel"; no stock or triton trace
contains that name). The router (gate GEMM, softmax/top-k) and the shared expert are not
part of the replaced operator and are NOT counted. The table of the top kernels is printed with their class so the
classification can be audited, and --moe adds patterns.

The share is of GPU kernel time: the profiler's own CPU overhead stretches the wall time of the profiled window, so
window-based shares are printed for information only. Combine with the clean run's step time (load.py) for the share
of a real decode step: moe_us_per_step / (1e6 / steady decode steps per second).
Output: kernels' total time, MoE time and share (of GPU kernel time and of the profiled window), decode steps in the
window and MoE time per step. Decode steps are counted from the sampler kernel (--step-kernel), which runs once per
decode step whatever the MoE backend: counting MoE calls / 40 is wrong for backends with more than one kernel per
layer (vLLM's Triton path launches fused_moe_kernel twice per layer, once per GEMM).
Usage: bench/e2e/moe_share.py <trace.json[.gz]> [--step-kernel _gumbel_sample_kernel] [--moe REGEX] [--top 25] [--json]
"""
import argparse
import gzip
import json
import re
from collections import defaultdict

MOE = (r"fused_moe|moe_align|moe_sum|MoeFCGemm|Fused_Moe|cutlass.*[Mm]oe|[Mm]oe.*[Gg]emm|expandInputRows|"
       r"finalizeMoeRouting|buildExpertMaps|computeStrides|moe_fc|moe_combine|blockExpertPrefixSum|"
       r"globalExpertPrefixSum|mergeExpertPrefixSum|doActivation|^kernel_kernel$")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--step-kernel", default="_gumbel_sample_kernel")
    ap.add_argument("--moe", default="")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    op = gzip.open if a.trace.endswith(".gz") else open
    with op(a.trace, "rt") as f:
        ev = json.load(f)
    ev = ev["traceEvents"] if isinstance(ev, dict) else ev
    moe = re.compile(MOE + ("|" + a.moe if a.moe else ""), re.I)
    k = [e for e in ev if e.get("cat") == "kernel" and "dur" in e]
    tot, cnt = defaultdict(float), defaultdict(int)
    for e in k:
        tot[e["name"]] += e["dur"]
        cnt[e["name"]] += 1
    t_all = sum(tot.values())
    t_moe = sum(v for n, v in tot.items() if moe.search(n))
    steps = cnt.get(a.step_kernel, 0)
    window = (max(e["ts"] + e["dur"] for e in k) - min(e["ts"] for e in k)) if k else 0
    res = {"kernels_us": t_all, "moe_us": t_moe, "moe_share_of_kernel_time": t_moe / t_all if t_all else None,
           "window_us": window, "moe_share_of_window": t_moe / window if window else None,
           "decode_steps": steps,
           "step_us": window / steps if steps else None, "moe_us_per_step": t_moe / steps if steps else None}
    if a.json:
        print(json.dumps(res))
        return
    print(f"{'kernel':80s} {'class':6s} {'calls':>7s} {'total us':>11s} {'share':>6s}")
    for n, v in sorted(tot.items(), key=lambda x: -x[1])[:a.top]:
        print(f"{n[:80]:80s} {'MoE' if moe.search(n) else '-':6s} {cnt[n]:7d} {v:11.1f} {100 * v / t_all:5.1f}%")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
