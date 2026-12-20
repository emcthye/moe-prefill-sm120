#!/usr/bin/env python3
"""Per-kernel summary of Nsight Compute reports: the counters the worklog quotes before and after each change.

Usage: tools/ncu_summary.py profiles/<dir>/*.ncu-rep [--json]
Columns: duration, DRAM bytes read, achieved read bandwidth (GB/s and % of the measured 1537 GB/s peak, which is the
number the worklog uses; ncu's own % is against the datasheet peak), grid, block, registers, achieved occupancy,
and the two top stall reasons from PC sampling with their share of samples (the 'selected' state, i.e. issuing,
is left out).
"""
import csv
import io
import json
import os
import subprocess
import sys
from pathlib import Path

PEAK_GBPS = 1537.0
M = {
    "t_ns": "gpu__time_duration.sum",
    "dram_rd": "dram__bytes_op_read.sum",
    "dram_wr": "dram__bytes_op_write.sum",
    "dram_rd_pct_ncu": "dram__bytes_op_read.sum.pct_of_peak_sustained_elapsed",
    "grid": "launch__grid_size",
    "block": "launch__block_size",
    "regs": "launch__registers_per_thread",
    "smem_dyn_kb": "launch__shared_mem_per_block_dynamic",
    "occ_pct": "sm__warps_active.avg.pct_of_peak_sustained_active",
    "l2_hit_pct": "lts__t_sector_hit_rate.pct",
}
STALL_PREFIX = "smsp__pcsamp_warps_issue_stalled_"


def ncu():
    home = os.environ.get("CUDA_HOME", "/usr/local/cuda")
    return str(Path(home) / "bin" / "ncu")


def unit_scale(unit):
    """Scale to bytes or nanoseconds (ncu prints e.g. 'Mbyte', 'us', 'Kbyte/block')."""
    unit = unit.split("/")[0]
    return {"byte": 1, "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9, "ns": 1, "nsecond": 1, "us": 1e3, "usecond": 1e3,
            "ms": 1e6, "msecond": 1e6}.get(unit, 1)


def summarize(rep):
    raw = subprocess.run([ncu(), "-i", str(rep), "--csv", "--page", "raw"], capture_output=True, text=True,
                         check=True).stdout
    rows = list(csv.reader(io.StringIO(raw)))
    head, units = rows[0], rows[1]
    ix = {k: i for i, k in enumerate(head)}
    out = []
    for r in rows[2:]:
        def num(key):
            i = ix.get(key)
            if i is None or r[i] in ("", "n/a"):
                return None
            return float(r[i].replace(",", "")) * unit_scale(units[i])
        k = {"report": Path(rep).name, "kernel": r[ix["Kernel Name"]]}
        for name, key in M.items():
            k[name] = num(key)
        k["t_us"] = k.pop("t_ns") / 1e3
        k["smem_dyn_kb"] = (k["smem_dyn_kb"] or 0) / 1e3
        k["dram_rd_gbps"] = k["dram_rd"] / k["t_us"] / 1e3 if k["dram_rd"] else 0.0
        k["dram_rd_pct_measured"] = 100 * k["dram_rd_gbps"] / PEAK_GBPS
        stalls = {h[len(STALL_PREFIX):]: num(h) for h in head if h.startswith(STALL_PREFIX)
                  and not h.endswith("_not_issued") and h[len(STALL_PREFIX):] != "selected"}
        stalls = {s: v for s, v in stalls.items() if v}
        tot = sum(stalls.values())
        if tot:
            top = sorted(stalls.items(), key=lambda kv: -kv[1])[:2]
            k["top_stalls"] = [(s, round(100 * v / tot, 1)) for s, v in top]
        out.append(k)
    return out


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    as_json = "--json" in sys.argv
    for rep in args:
        ks = summarize(rep)
        if as_json:
            print(json.dumps(ks))
            continue
        tot_t = sum(k["t_us"] for k in ks)
        tot_rd = sum(k["dram_rd"] or 0 for k in ks)
        print(f"== {Path(rep).name}: {len(ks)} kernels, {tot_t:.1f} us, DRAM read {tot_rd / 2**20:.1f} MiB, "
              f"{tot_rd / tot_t / 1e3:.0f} GB/s = {100 * tot_rd / tot_t / 1e3 / PEAK_GBPS:.1f}% of measured peak")
        for k in ks:
            print(f"  {k['t_us']:8.1f} us  rd {(k['dram_rd'] or 0) / 2**20:7.2f} MiB  {k['dram_rd_gbps']:6.0f} GB/s "
                  f"({k['dram_rd_pct_measured']:5.1f}%)  grid {int(k['grid'] or 0):6d} blk {int(k['block'] or 0):4d} "
                  f"regs {int(k['regs'] or 0):3d} occ {k['occ_pct'] or 0:5.1f}%  "
                  f"stall {k.get('top_stalls', '')}  {k['kernel'][:70]}")


if __name__ == "__main__":
    main()
