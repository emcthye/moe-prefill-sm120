#!/usr/bin/env python3
"""Per-kernel step counters from ncu reports: time, DRAM, tensor pipe, L2, occupancy, top stalls.
Usage: ncu_step.py <rep.ncu-rep> [...]"""
import csv, io, os, subprocess, sys

NCU = os.path.join(os.environ.get("CUDA_HOME", "/usr/local/cuda-13.2"), "bin", "ncu")
M = {
    "t_us": "gpu__time_duration.sum",
    "dram_rd_MB": "dram__bytes_op_read.sum",
    "dram_wr_MB": "dram__bytes_op_write.sum",
    "dram_act%": "dram__cycles_active.avg.pct_of_peak_sustained_elapsed",
    "tensor%": "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
    "lts_thru%": "lts__throughput.avg.pct_of_peak_sustained_elapsed",
    "l1_thru%": "l1tex__throughput.avg.pct_of_peak_sustained_active",
    "l2_hit%": "lts__t_sector_hit_rate.pct",
    "warps%": "sm__warps_active.avg.pct_of_peak_sustained_active",
    "regs": "launch__registers_per_thread",
    "smem_B": "launch__shared_mem_per_block_dynamic",
}


def num(v):
    try:
        return float(v.replace(",", ""))
    except Exception:
        return None


for rep in sys.argv[1:]:
    out = subprocess.run([NCU, "--import", rep, "--page", "raw", "--csv"], capture_output=True, text=True, check=True).stdout
    rows = list(csv.reader(io.StringIO(out)))
    hdr, units, data = rows[0], rows[1], rows[2:]
    ix = {h: i for i, h in enumerate(hdr)}
    print(f"== {rep}")
    for r in data:
        name = r[ix["Kernel Name"]][:22]
        vals = {}
        for k, m in M.items():
            if m not in ix:
                vals[k] = "?"
                continue
            v = num(r[ix[m]])
            u = units[ix[m]]
            if v is None:
                vals[k] = "?"
                continue
            if k == "t_us":
                v = v / 1000 if u == "nsecond" else (v * 1000 if u == "msecond" else v)
            if k.endswith("_MB"):
                v = v / 1e6 * {"byte": 1, "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9}.get(u, 1)
            vals[k] = round(v, 1)
        st = []
        for h, i in ix.items():
            if h.startswith("smsp__pcsamp_warps_issue_stalled_") and not h.endswith("_not_issued"):
                v = num(r[i])
                if v:
                    st.append((v, h.replace("smsp__pcsamp_warps_issue_stalled_", "")))
        tot = sum(v for v, h in st if h != "selected") or 1
        top = sorted([x for x in st if x[1] != "selected"], reverse=True)[:4]
        print(name, vals, "stalls:", ", ".join(f"{h} {100*v/tot:.0f}%" for v, h in top))
