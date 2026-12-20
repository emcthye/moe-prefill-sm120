#!/usr/bin/env python3
"""Time MoE prefill implementations on FlashInfer's own benchmark inputs, for comparison with
benchmarks/flashinfer_benchmark.py --routine unified_moe (FlashInfer v0.7.6, routines/unified_moe.py _canonical_inputs):

  routing   round-robin, topk_ids = arange(n * 8).reshape(n, 8) % 256: every expert gets exactly n * 8 / 256 rows
  x         randn(n, 2048), bf16
  weights   w13 randn(256, 1024, 2048) / sqrt(2048), w2 randn(256, 2048, 512) / sqrt(512), bf16
  weights   topk_weights rand(n, 8), normalised per token

Same implementations, timing (bench/common.py time_graph: CUDA graph, read-only L2 flush outside the timed window,
median / p10 / p90 of REPS) and error metrics as bench/prefill_bench.py, which uses real routing instead.
Run under bench/run.sh.  Usage: bench/balanced_bench.py --impl a,b --tokens 2048,4096,7646,8192 --out f.jsonl
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as mb  # noqa: E402
import prefill_bench as pb  # noqa: E402

E, H, I, TOPK = 256, 2048, 512, 8


def flashinfer_inputs(n, seed=42):
    torch.manual_seed(seed)
    dev = "cuda"
    x = torch.randn(n, H, dtype=torch.bfloat16, device=dev)
    w13 = torch.randn(E, 2 * I, H, dtype=torch.bfloat16, device=dev) / H ** 0.5
    w2 = torch.randn(E, H, I, dtype=torch.bfloat16, device=dev) / I ** 0.5
    topk_ids = (torch.arange(n * TOPK, dtype=torch.int32, device=dev).reshape(n, TOPK) % E)
    topk_weights = torch.rand(n, TOPK, dtype=torch.float32, device=dev)
    topk_weights /= topk_weights.sum(dim=1, keepdim=True)
    return {"x": x, "w13": w13, "w2": w2, "topk_weights": topk_weights, "topk_ids": topk_ids}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", required=True)
    ap.add_argument("--tokens", default="2048,4096,7646,8192")
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    mb.REPS = a.reps
    ref_model = mb.load(pb.OP / "reference.py", "op_reference").Model()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fout = open(a.out, "a")
    for n in [int(t) for t in a.tokens.split(",")]:
        inp = flashinfer_inputs(n)
        ref = ref_model(**inp)
        for name in a.impl.split(","):
            make = mb.make_file(name[5:]) if name.startswith("file:") else pb.IMPLS[name]
            call = make(inp)
            out = call()
            torch.cuda.synchronize()
            row = {"impl": name, "n": n, "routing": "flashinfer_round_robin", "distinct_experts": E,
                   "hottest_expert_rows": n * TOPK // E + (1 if n * TOPK % E else 0), **mb.errors(out, ref),
                   **pb.floors(n, E, H, I), **mb.time_graph(call)}
            row["time"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            print(json.dumps(row), flush=True)
            fout.write(json.dumps(row) + "\n")
            fout.flush()
            del call, out
        del inp, ref
        torch.cuda.empty_cache()


if __name__ == "__main__":
    sys.exit(main())
