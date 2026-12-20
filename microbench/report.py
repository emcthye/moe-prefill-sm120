#!/usr/bin/env python3
"""Summarise out/microbench/*.jsonl into markdown tables (stdout). Usage: microbench/report.py [out/microbench]"""
import json
import sys
from collections import defaultdict
from pathlib import Path

D = Path(sys.argv[1] if len(sys.argv) > 1 else "out/microbench")
SPEC_DRAM_GBPS = 512 / 8 * 28  # 512-bit GDDR7 at 28 Gbps per pin (vendor spec) = 1792 GB/s


def load(name):
    p = D / f"{name}.jsonl"
    if not p.exists():
        return [], {}
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    dev = next((r for r in rows if r.get("kind") == "device"), {})
    return [r for r in rows if r.get("kind") not in ("device", "end")], dev


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def mib(b):
    return f"{b / 2**20:g} MiB" if b >= 2**20 else f"{b / 1024:g} KiB"


print("# Microbenchmark Summary\n")
run = D / "run.json"
if run.exists():
    print("Run: `" + run.read_text().strip() + "`\n")

dram, dev = load("dram")
if dev:
    print(f"Device: {dev['name']}, sm_{dev['cc'].replace('.', '')}, {dev['sms']} SMs, L2 {mib(dev['l2_bytes'])}, "
          f"SM clock measured on device {dev['sm_mhz_measured']} MHz.\n")
if dram:
    print("## DRAM Bandwidth\n")
    print(f"Spec peak {SPEC_DRAM_GBPS:.0f} GB/s. Best measured per operation:\n")
    rows = []
    for op in ["read", "write", "copy"]:
        r = [x for x in dram if x["op"] == op and x["sweep"] in ("grid", "modifier")]
        if not r:
            continue
        b = max(r, key=lambda x: x["gbps"])
        rows.append([op, b["gbps"], f"{100 * b['gbps'] / SPEC_DRAM_GBPS:.1f}%", b["width"], b["ld"], b["u"], b["block"],
                     b["blocks_per_sm"] or "one pass", b["regs"]])
    print(table(["op", "GB/s", "% of spec", "width B", "load", "U", "block", "blocks/SM", "regs"], rows) + "\n")

    print("Read, best over block shapes, by load width and loads in flight per thread (U):\n")
    best = defaultdict(float)
    for x in dram:
        if x["op"] == "read" and x["sweep"] == "grid":
            best[(x["width"], x["u"])] = max(best[(x["width"], x["u"])], x["gbps"])
    us = sorted({u for _, u in best})
    print(table(["width B"] + [f"U={u}" for u in us],
                [[w] + [best.get((w, u), "") for u in us] for w in sorted({w for w, _ in best})]) + "\n")

    print("Read at 16 B by cache modifier (best over block shapes and U):\n")
    mods = defaultdict(float)
    for x in dram:
        if x["op"] == "read" and x["width"] == 16 and x["sweep"] in ("grid", "modifier"):
            mods[x["ld"]] = max(mods[x["ld"]], x["gbps"])
    print(table(["load", "GB/s"], sorted(mods.items(), key=lambda kv: -kv[1])) + "\n")

    sm = [x for x in dram if x["sweep"] == "sms"]
    if sm:
        print("Read bandwidth against active SMs (one block per SM):\n")
        cfgs = sorted({(x["block"], x["u"]) for x in sm})
        ns = sorted({x["active_sms"] for x in sm})
        get = {(x["block"], x["u"], x["active_sms"]): x for x in sm}
        print(table(["SMs"] + [f"{b} thr x U{u} ({b * u * 16 // 1024} KiB in flight/SM)" for b, u in cfgs],
                    [[n] + [f"{get[(b, u, n)]['gbps']} ({get[(b, u, n)]['gbps_per_sm']}/SM)"
                            if (b, u, n) in get else "" for b, u in cfgs] for n in ns]) + "\n")

    inf = [x for x in dram if x["sweep"] == "inflight"]
    if inf:
        print("Read bandwidth against bytes in flight per SM (all SMs, one block each):\n")
        inf.sort(key=lambda x: (x["bytes_in_flight_per_sm"], x["warps"]))
        print(table(["KiB in flight/SM", "warps", "U", "GB/s", "% of spec"],
                    [[x["bytes_in_flight_per_sm"] / 1024, x["warps"], x["u"], x["gbps"],
                      f"{100 * x['gbps'] / SPEC_DRAM_GBPS:.1f}%"] for x in inf]) + "\n")

lat, _ = load("latency")
if lat:
    print("## Load Latency (Random Pointer Chase, One Thread)\n")
    by = defaultdict(dict)
    for x in lat:
        by[x["working_set_bytes"]][x["ld"]] = x
    print(table(["working set", "ld.ca cycles", "ld.ca ns", "ld.cg cycles", "ld.cg ns"],
                [[mib(s), v["ld.global.ca"]["cycles_per_load"], v["ld.global.ca"]["ns_per_load"],
                  v["ld.global.cg"]["cycles_per_load"], v["ld.global.cg"]["ns_per_load"]]
                 for s, v in sorted(by.items())]) + "\n")

l2, _ = load("l2")
if l2:
    print("## L2 Bandwidth Against Working Set (ld.global.cg Re-Reads)\n")
    cfgs = sorted({(x["block"], x["blocks_per_sm"], x["u"]) for x in l2})
    get = {(x["block"], x["blocks_per_sm"], x["u"], x["working_set_bytes"]): x["gbps"] for x in l2}
    sizes = sorted({x["working_set_bytes"] for x in l2})
    print(table(["working set"] + [f"{b}x{n}/SM U{u} GB/s" for b, n, u in cfgs],
                [[mib(s)] + [get.get((b, n, u, s), "") for b, n, u in cfgs] for s in sizes]) + "\n")

sm, _ = load("smem")
if sm:
    print("## Shared Memory (One SM)\n")
    print(table(["sweep", "bytes/load", "threads", "stride (words)", "B/clk/SM", "cycles per warp load"],
                [[x["sweep"], x["vec_bytes"], x["threads"], x["stride_words"], x["bytes_per_clk_per_sm"],
                  x["cycles_per_warp_load"]] for x in sm]) + "\n")

mma, mdev = load("mma")
if mma:
    print("## Tensor Cores and FP32\n")
    print(table(["mma kind", "latency cycles (dependent chain)"],
                [[x["kind"], x["cycles_per_mma"]] for x in mma if x["sweep"] == "latency"]) + "\n")
    rows = []
    for kind in sorted({x["kind"] for x in mma if x["sweep"] in ("throughput", "ffma")}):
        r = [x for x in mma if x["kind"] == kind and x["sweep"] in ("throughput", "ffma")]
        b = max(r, key=lambda x: x["tflops"])
        rows.append([kind, b["tflops"], b["warps_per_sm"], b["ilp"]])
    print(table(["kind", "best dense TFLOP/s", "warps/SM", "independent accumulators"], rows) + "\n")
    print("Throughput by warps per SM x accumulators per warp (TFLOP/s):\n")
    for kind in sorted({x["kind"] for x in mma if x["sweep"] == "throughput"}):
        r = [x for x in mma if x["kind"] == kind and x["sweep"] == "throughput"]
        ilps = sorted({x["ilp"] for x in r})
        g = {(x["warps_per_sm"], x["ilp"]): x["tflops"] for x in r}
        print(f"{kind}:\n")
        print(table(["warps/SM"] + [f"ILP {i}" for i in ilps],
                    [[w] + [g.get((w, i), "") for i in ilps] for w in sorted({x["warps_per_sm"] for x in r})]) + "\n")

asy, _ = load("async")
if asy:
    print("## DRAM to Shared Memory Copy Paths (One CTA per SM)\n")
    rows = []
    for x in sorted(asy, key=lambda x: (x["path"], x["threads"], x["bytes_in_flight_per_sm"])):
        rows.append([x["path"], x["threads"], x["stages"], x["stage_bytes"] // 1024, x["bytes_in_flight_per_sm"] // 1024,
                     x["gbps"], f"{100 * x['gbps'] / SPEC_DRAM_GBPS:.1f}%"])
    print(table(["path", "threads", "stages", "KiB/stage", "KiB in flight/SM", "GB/s", "% of spec"], rows) + "\n")

lau, _ = load("launch")
if lau:
    print("## Launch Cost (Empty Kernel, One Block per SM)\n")
    print(table(["mode", "us per kernel"], [[x["mode"], x["us_per_kernel"]] for x in lau]) + "\n")
