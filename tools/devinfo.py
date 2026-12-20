"""Print the card facts the kernels depend on, read from the device itself (not spec sheets).

Usage: python tools/devinfo.py [gpu_index]   -> JSON on stdout
"""
import json
import subprocess
import sys

from cuda.bindings import runtime as rt


def attr(name, dev):
    a = getattr(rt.cudaDeviceAttr, name, None)
    if a is None:
        return None
    err, val = rt.cudaDeviceGetAttribute(a, dev)
    return val if err == rt.cudaError_t.cudaSuccess else None


def main():
    dev = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    err, p = rt.cudaGetDeviceProperties(dev)
    assert err == rt.cudaError_t.cudaSuccess, err
    names = [
        "cudaDevAttrComputeCapabilityMajor", "cudaDevAttrComputeCapabilityMinor",
        "cudaDevAttrMultiProcessorCount", "cudaDevAttrL2CacheSize",
        "cudaDevAttrMaxPersistingL2CacheSize", "cudaDevAttrMaxSharedMemoryPerMultiprocessor",
        "cudaDevAttrMaxSharedMemoryPerBlockOptin", "cudaDevAttrMaxRegistersPerMultiprocessor",
        "cudaDevAttrMaxRegistersPerBlock", "cudaDevAttrMaxThreadsPerMultiProcessor",
        "cudaDevAttrMaxBlocksPerMultiprocessor", "cudaDevAttrWarpSize",
        "cudaDevAttrGlobalMemoryBusWidth", "cudaDevAttrMemoryClockRate", "cudaDevAttrClockRate",
        "cudaDevAttrClusterLaunch",
    ]
    out = {"name": p.name.decode().rstrip("\x00"), "total_mem_bytes": p.totalGlobalMem}
    for n in names:
        out[n.removeprefix("cudaDevAttr")] = attr(n, dev)
    q = "clocks.max.sm,clocks.max.mem,power.max_limit,driver_version"
    smi = subprocess.run(["nvidia-smi", "-i", str(dev), f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.strip().split(", ")
    out.update(dict(zip(["smi_max_sm_mhz", "smi_max_mem_mhz", "smi_power_limit_w", "driver"], smi)))
    # Theoretical DRAM bandwidth = bus width (bits) / 8 * effective data rate. GDDR7 data rate per pin
    # is not exposed by CUDA; this is the number to CHECK against the measured peak, not to quote.
    out["note"] = "Theoretical peak needs the GDDR7 per-pin rate (spec: 28 Gbps -> 512/8*28 = 1792 GB/s); measure it in microbench."
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
