#!/usr/bin/env python3
"""Pick the routing each prefill benchmark shape uses, from the prefill routing trace (bench/study/prefill_routing.sh).

In config P a prefill step runs one user's prompt chunk (up to 7616 tokens) together with the ~30 users that are
decoding at the time, 7646 tokens in all (max-num-batched-tokens 8192). A shape of T tokens is therefore C chunk
rows, consecutive tokens of one prompt at one layer, plus D decode rows, one token of D different users at that layer
(from the decode trace):
  T = 2048: C 2048, D 0      T = 4096: C 4096, D 0      T = 7646: C 7616, D 30      T = 8192: C 8192, D 0
Candidates: every user x every layer x every chunk start on a grid of C tokens across the 126K-token prompt. Each
candidate's distinct-expert count sets the weight bytes a kernel must read (6 MiB per expert), so the candidate with
the median count is the typical cost ("median"). Real prefill chunks are very uneven (one expert often takes half of
the chunk's tokens), so for T = 7646 the candidate at the 90th percentile of the hottest-expert row count is kept too
("skewed"). The maximum is not used: it is a degenerate stretch of one prompt (every token on the same few experts),
which bench/check_prefill.py's "same8" routing already covers.

Writes:
  bench/op/qwen4_moe_prefill/routing.npz        topk_ids int32 [T, 8] per sample, key "<sample>_<T>"
  data/traces/<tag>-prefill-samples.json         chosen samples, distinct-expert and hottest-expert spreads
Usage: bench/trace/select_prefill_samples.py [--tag qwen4-config-p-longbench-v2] [--seed 0]
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SHAPES = [(2048, 0), (4096, 0), (7616, 30), (8192, 0)]  # (chunk rows, decode rows)
OUT = ROOT / "bench" / "op" / "qwen4_moe_prefill" / "routing.npz"


def pct(v, q):
    return int(np.percentile(v, q))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="qwen4-config-p-longbench-v2")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    pre = np.load(ROOT / "data" / "traces" / f"{a.tag}-prefill.npz")["topk_ids"]  # (users, rows, layers, 8)
    dec = np.load(ROOT / "data" / "traces" / f"{a.tag}.npz")["topk_ids"]  # (users, steps, layers, 8)
    users, rows, layers, _ = pre.shape
    arrays, report = {}, {"tag": a.tag, "seed": a.seed, "samples": {}}
    for C, D in SHAPES:
        T = C + D
        cands = []
        for u in range(users):
            for s in range(0, rows - C + 1, C):
                for L in range(layers):
                    cnt = np.bincount(pre[u, s:s + C, L].ravel(), minlength=256)
                    cands.append({"user": u, "start": s, "layer": L, "distinct": int((cnt > 0).sum()),
                                  "hottest": int(cnt.max())})
        distinct = np.array([c["distinct"] for c in cands])
        hottest = np.array([c["hottest"] for c in cands])
        picks = {"median": sorted(cands, key=lambda c: (c["distinct"], c["hottest"]))[len(cands) // 2]}
        if T == 7646:
            picks["skewed"] = sorted(cands, key=lambda c: (c["hottest"], c["distinct"]))[int(0.9 * len(cands))]
        for name, c in picks.items():
            ids = pre[c["user"], c["start"]:c["start"] + C, c["layer"]].astype(np.int32)
            dec_users = []
            if D:
                step = int(rng.integers(dec.shape[1]))
                dec_users = [int(x) for x in rng.permutation(dec.shape[0])[:D]]
                ids = np.concatenate([ids, dec[dec_users, step, c["layer"]].astype(np.int32)])
                c = dict(c, decode_step=step)
            assert ids.shape == (T, 8) and all(len(set(r)) == 8 for r in ids[:64].tolist())
            arrays[f"{name}_{T}"] = ids
            cnt = np.bincount(ids.ravel(), minlength=256)
            report["samples"][f"{name}_{T}"] = dict(c, tokens=T, chunk_rows=C, decode_rows=D, decode_users=dec_users,
                                                   distinct_with_decode=int((cnt > 0).sum()),
                                                   hottest_with_decode=int(cnt.max()))
        report["samples"][f"spread_{T}"] = {
            "candidates": len(cands), "distinct_p10": pct(distinct, 10), "distinct_median": pct(distinct, 50),
            "distinct_p90": pct(distinct, 90), "hottest_p10": pct(hottest, 10), "hottest_median": pct(hottest, 50),
            "hottest_p90": pct(hottest, 90), "hottest_max": int(hottest.max()), "uniform_hottest_mean": C * 8 / 256}
        print(json.dumps({k: v for k, v in report["samples"].items() if k.endswith(f"_{T}")}), flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, **arrays)
    (ROOT / "data" / "traces" / f"{a.tag}-prefill-samples.json").write_text(json.dumps(report, indent=1))
    print("wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
