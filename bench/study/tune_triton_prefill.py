#!/usr/bin/env python3
"""Tune vLLM's Triton fused_experts for prefill token counts on this card, with real prefill routing, so the Triton
candidate for "best existing prefill MoE" is a fair one. bench/tune_triton.py tunes decode only (BLOCK_SIZE_M 16,
keys up to 64); at prefill vLLM then falls back to the nearest key (64) and its decode tiles.

Routing: one real chunk of the prefill trace (bench/study/prefill_routing.sh), the median-skew chunk at layer 20
(bench/study/export_chunk.py picks it), plus 30 uniform decode rows, as config P's prefill steps mix a 7616-token chunk
with ~30 decode tokens. Smaller token counts take the first rows of that chunk.

Search, two stages:
  1. at 7646 tokens, every config of the space below that fits in 99 KB of shared memory, REPS_SCREEN replays each;
  2. the best TOP of stage 1 at every token count, REPS replays each (bench/moe_bench.py's timing: CUDA graph, L2
     flushed before every replay).
Space (vLLM benchmarks/kernels/benchmark_moe.py's parameters): BLOCK_SIZE_M {32, 64, 128}, BLOCK_SIZE_N {64, 128, 256},
BLOCK_SIZE_K {32, 64, 128}, GROUP_SIZE_M {1, 16, 32}, num_warps {4, 8}, num_stages {2, 3, 4}. vLLM uses one config
for both GEMMs of a call.

Writes results/study/prefill-moe/triton-tune-prefill.jsonl (every timing) and adds the winners as keys
2048/4096/7646 to bench/configs/E=256,N=512,device_name=<device>.json. vLLM picks the key nearest to the token
count, so the decode keys (<= 64) still serve decode batches unchanged.
Usage: bench/run.sh <gpu> tune-prefill python bench/study/tune_triton_prefill.py [--top 20]
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench"))
import moe_bench as mb  # noqa: E402

E, TOPK, H, I = 256, 8, 2048, 512
CHUNK, DECODE_ROWS = 7616, 30
TOKENS = [2048, 4096, CHUNK + DECODE_ROWS]
SMEM_LIMIT = 99 * 1024


def smem_bytes(c):  # A and B tiles per stage, bf16
    return (c["BLOCK_SIZE_M"] + c["BLOCK_SIZE_N"]) * c["BLOCK_SIZE_K"] * 2 * c["num_stages"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--reps-screen", type=int, default=8)
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--chunk", default="out/microbench/chunks/median-l20.i32")
    ap.add_argument("--limit", type=int, default=0, help="screen only the first N configs (smoke test)")
    a = ap.parse_args()
    import vllm.model_executor.layers.fused_moe.fused_moe as fm
    from vllm.model_executor.layers.fused_moe import fused_experts

    current = {}
    fm.try_get_optimal_moe_config = lambda *args, **kw: dict(current)  # fused_experts asks this for its tiles
    space = [dict(BLOCK_SIZE_M=m, BLOCK_SIZE_N=n, BLOCK_SIZE_K=k, GROUP_SIZE_M=g, num_warps=w, num_stages=s)
             for m, n, k, g, w, s in itertools.product([32, 64, 128], [64, 128, 256], [32, 64, 128], [1, 16, 32],
                                                       [4, 8], [2, 3, 4])]
    space = [c for c in space if smem_bytes(c) <= SMEM_LIMIT]
    if a.limit:
        space = space[:a.limit]
    print(f"{len(space)} configs fit in {SMEM_LIMIT // 1024} KB", flush=True)

    torch.manual_seed(0)
    dev = "cuda"
    chunk = np.fromfile(ROOT / a.chunk, dtype=np.int32).reshape(-1, TOPK)
    dec = torch.rand(DECODE_ROWS, E).topk(TOPK, dim=-1).indices.to(torch.int32)
    ids_all = torch.cat([torch.from_numpy(chunk[:CHUNK]), dec]).to(dev)
    w13 = (torch.randn(E, 2 * I, H, device=dev) * 0.027).to(torch.bfloat16)
    w2 = (torch.randn(E, H, I, device=dev) * 0.027).to(torch.bfloat16)
    x_all = torch.randn(TOKENS[-1], H, device=dev).to(torch.bfloat16)
    tw_all = torch.softmax(torch.randn(TOKENS[-1], TOPK, device=dev), dim=-1)
    out = open(ROOT / "results/study/prefill-moe/triton-tune-prefill.jsonl", "w")

    def timed(cfg, T, reps):
        current.clear()
        current.update(cfg)
        mb.REPS = reps
        x, tw, ids = x_all[:T], tw_all[:T], ids_all[:T]
        try:
            t = mb.time_graph(lambda: fused_experts(x, w13, w2, tw, ids))["us_median"]
        except Exception as e:  # noqa: BLE001  e.g. a tile the compiler rejects
            t, err = float("inf"), str(e).splitlines()[0][:120]
            out.write(json.dumps({"stage": "error", "tokens": T, "cfg": cfg, "error": err}) + "\n")
        return t

    T = TOKENS[-1]
    screen = []
    for i, cfg in enumerate(space):
        t = timed(cfg, T, a.reps_screen)
        screen.append((t, cfg))
        out.write(json.dumps({"stage": "screen", "tokens": T, "us": t, "cfg": cfg}) + "\n")
        out.flush()
        if i % 25 == 0:
            print(f"screen {i}/{len(space)} best so far {min(screen, key=lambda r: r[0])[0]:.1f} us", flush=True)
    screen.sort(key=lambda r: r[0])
    finalists = [c for _, c in screen[:a.top]]

    best = {}
    for T in TOKENS:
        res = sorted(((timed(c, T, a.reps), c) for c in finalists), key=lambda r: r[0])
        for t, c in res:
            out.write(json.dumps({"stage": "final", "tokens": T, "us": t, "cfg": c}) + "\n")
        best[str(T)] = res[0][1]
        print(f"T={T}: best {res[0][0]:.1f} us {res[0][1]}; 2nd {res[1][0]:.1f} us", flush=True)
    out.close()

    name = torch.cuda.get_device_name().replace(" ", "_")
    cfg_file = ROOT / "bench" / "configs" / f"E=256,N=512,device_name={name}.json"
    merged = json.loads(cfg_file.read_text()) if cfg_file.exists() else {}
    merged.update(best)
    cfg_file.write_text(json.dumps(dict(sorted(merged.items(), key=lambda kv: int(kv[0]))), indent=1))
    print("updated", cfg_file.relative_to(ROOT), "keys", sorted(int(k) for k in merged))


if __name__ == "__main__":
    main()
