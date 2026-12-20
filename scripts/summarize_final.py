#!/usr/bin/env python3
"""Summarize a scripts/final_bench.sh folder: per implementation x shape, the median over rounds of each round's
median, the widest p10-p90 band seen in any round, the round-to-round spread, and K14a's speedup over every baseline.
Usage: scripts/summarize_final.py <out_dir> [--kernel K14a_prefill_skip_padding_rows]"""
import argparse, collections, glob, json, os, re, statistics

ap = argparse.ArgumentParser()
ap.add_argument("out_dir")
ap.add_argument("--kernel", default="K14a_prefill_skip_padding_rows")
a = ap.parse_args()

rows = collections.defaultdict(list)  # (name, shape) -> [row per round]
for f in sorted(glob.glob(os.path.join(a.out_dir, "r*-*.jsonl"))):
    for line in open(f):
        r = json.loads(line)
        name = os.path.basename(r["impl"][5:])[:-3] if r["impl"].startswith("file:") else r["impl"]
        rows[(name, r["shape"])].append(r)

shapes = sorted({s for _, s in rows}, key=int)
label = {}
for (_, s), rs in rows.items():
    label[s] = f'{rs[0]["n"]}{"" if rs[0]["sample"] == "median" else " " + rs[0]["sample"]}'
stat = {}
for k, rs in rows.items():
    med = statistics.median(r["us_median"] for r in rs)
    stat[k] = dict(us=med, p10=min(r["us_p10"] for r in rs), p90=max(r["us_p90"] for r in rs),
                   spread=100 * (max(r["us_median"] for r in rs) - min(r["us_median"] for r in rs)) / med,
                   rounds=len(rs), rel_l2=max(r["rel_l2"] for r in rs), floor3=rs[0]["floor_rung3_us"])

names = sorted({n for n, _ in rows}, key=lambda n: (not n[0].islower(), int(re.match(r"K(\d+)", n).group(1)) if n[0] == "K" else 0, n))
print(f"# Final clean bench: {a.out_dir}\n")
print("us = median over rounds of each round's median; [p10-p90] = widest band in any round; "
      "spread = max-min of round medians, % of us.\n")
print("| impl | " + " | ".join(label[s] for s in shapes) + " |")
print("|---|" + "---|" * len(shapes))
for n in names:
    cells = []
    for s in shapes:
        x = stat.get((n, s))
        cells.append("—" if x is None else f'{x["us"]:.1f} [{x["p10"]:.0f}-{x["p90"]:.0f}] ±{x["spread"]:.1f}% (r{x["rounds"]})')
    print(f"| {n} | " + " | ".join(cells) + " |")

if any(n == a.kernel for n in names):
    print(f"\n## {a.kernel} speedup (baseline us / kernel us)\n")
    print("| baseline | " + " | ".join(label[s] for s in shapes) + " |")
    print("|---|" + "---|" * len(shapes))
    for n in names:
        if not n[0].islower():
            continue
        cells = []
        for s in shapes:
            b, k = stat.get((n, s)), stat.get((a.kernel, s))
            cells.append("—" if not (b and k) else f'{b["us"] / k["us"]:.2f}x')
        print(f"| {n} | " + " | ".join(cells) + " |")
    best = []
    for s in shapes:
        cand = [(stat[(n, s)]["us"], n) for n in names if n.startswith("fi_") or n.startswith("flashinfer")
                if (n, s) in stat]
        k = stat.get((a.kernel, s))
        if cand and k:
            us, n = min(cand)
            best.append(f'{label[s]}: {us / k["us"]:.2f}x vs {n}')
    print("\nvs best FlashInfer backend: " + "; ".join(best))
    print("\n% of rung-3 byte floor: " + "; ".join(
        f'{label[s]}: {100 * stat[(a.kernel, s)]["floor3"] / stat[(a.kernel, s)]["us"]:.0f}%'
        for s in shapes if (a.kernel, s) in stat))
