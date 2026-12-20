#!/usr/bin/env python3
"""Summarize scripts/e2e_repeat.sh runs: per arm, across runs, the 61-user TTFT (P50, P99, max; TTFT includes queueing
for the prefill of the users ahead), per-request TPOT (time per output token after the first, (t_last - t_first) /
(tokens - 1), as vLLM's benchmark_serving defines it; P50 and P99 across requests), output tok/s, steady all-decoding
tok/s, and single-user TTFT. Each metric: mean over runs and [min-max] over runs.
With 61 requests, P99 is the slowest request (nearest rank); it is reported as P99 to match serving-benchmark tables.
Usage: scripts/e2e_summary.py [--prefix final] [--dir results/e2e]"""
import argparse, glob, json, math, os, re, statistics

ap = argparse.ArgumentParser()
ap.add_argument("--prefix", default="final")
ap.add_argument("--dir", default="results/e2e")
a = ap.parse_args()


def pct(xs, p):  # nearest rank
    xs = sorted(xs)
    return xs[max(0, math.ceil(p / 100 * len(xs)) - 1)]


def load(f):
    rows, summ = [], None
    for line in open(f):
        d = json.loads(line)
        if "summary" in d:
            summ = d["summary"]
        else:
            rows.append(d)
    return rows, summ


arms = {}
for d in sorted(glob.glob(os.path.join(a.dir, f"{a.prefix}-*-r*"))):
    m = re.fullmatch(rf"{re.escape(a.prefix)}-(.+)-r(\d+)", os.path.basename(d))
    f = os.path.join(d, "load61.jsonl")
    if not (m and os.path.isdir(d) and os.path.exists(f)):
        continue
    rows, s = load(f)
    if not s or s["users"] != 61:
        continue
    ttft = [r["ttft_s"] for r in rows]
    tpot = [1e3 * (r["t_last"] - r["t_first"]) / (r["tokens"] - 1) for r in rows if r["tokens"] > 1]
    single = []
    for g in sorted(glob.glob(os.path.join(d, "load1-r*.jsonl"))):
        rs, _ = load(g)
        single += [r["ttft_s"] for r in rs]
    arms.setdefault(m.group(1), []).append(dict(
        run=int(m.group(2)), ttft_p50=pct(ttft, 50), ttft_p99=pct(ttft, 99), ttft_max=max(ttft),
        tpot_p50=pct(tpot, 50), tpot_p99=pct(tpot, 99), out_tok_s=s["output_tok_s"],
        steady_tok_s=s.get("steady_decode_tok_s", float("nan")),
        single_ttft=statistics.median(single) if single else float("nan")))

cols = [("ttft_p50", "TTFT P50 s", 2), ("ttft_p99", "TTFT P99 s", 2), ("tpot_p50", "TPOT P50 ms", 1),
        ("tpot_p99", "TPOT P99 ms", 1), ("out_tok_s", "output tok/s", 0), ("steady_tok_s", "steady decode tok/s", 0),
        ("single_ttft", "1-user TTFT s", 2)]
print(f"# Whole-model runs: {a.dir}/{a.prefix}-*\n")
print("mean over runs [min-max over runs]; 61 users x 126K-token prompts x 4096 output tokens per run\n")
print("| arm | runs | " + " | ".join(c[1] for c in cols) + " |")
print("|---|---|" + "---|" * len(cols))
ref = {}
for arm in sorted(arms, key=lambda x: {"stock": 0, "triton": 1}.get(x, 2)):
    rs = arms[arm]
    cells = []
    for k, _, dp in cols:
        xs = [r[k] for r in rs]
        mu = statistics.mean(xs)
        ref.setdefault(arm, {})[k] = mu
        cells.append(f"{mu:.{dp}f} [{min(xs):.{dp}f}-{max(xs):.{dp}f}]")
    print(f"| {arm} | {len(rs)} | " + " | ".join(cells) + " |")
if "stock" in ref:
    print("\nchange vs stock (means): " + "; ".join(
        f"{arm}: " + ", ".join(f"{c[1]} {100 * (ref[arm][c[0]] / ref['stock'][c[0]] - 1):+.1f}%" for c in cols)
        for arm in ref if arm != "stock"))
