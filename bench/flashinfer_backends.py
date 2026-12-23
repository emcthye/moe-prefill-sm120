#!/usr/bin/env python3
"""Time FlashInfer's BF16 MoE backends through its unified MoELayer, one backend per process.

Same inputs and timing as bench/prefill_bench.py: recorded routing, random weights, CUDA graph, 3 s of warm-up replays,
L2 cleared by a read-only pass before each of 50 timed replays. The backend is autotuned at each batch size first.

Backends:
  specialized   FlashInfer's specialized kernels. Needs a FlashInfer checkout that has bf16_prefill_sm120_qwen4
  cutlass, cutile, cudnn_frost, cudnn   the general BF16 backends, in any recent FlashInfer
Needs FlashInfer from source: env/setup_flashinfer_source.sh.  All backends, six runs: scripts/flashinfer_backends.sh
--mixed times the batches of bench/op/qwen4_moe_prefill/shapes-mixed.json instead: mixed prompts and even routing.

Usage: bench/flashinfer_backends.py <backend> [--mixed] [--shapes 0,1,...] [--out <file.jsonl>]
       bench/flashinfer_backends.py --summarize <dir>      (the table, from the .jsonl files in <dir>)
"""
import argparse
import collections
import importlib.metadata as md
import importlib.util
import json
import statistics
import sys
import time
from pathlib import Path

CONFIGS = {"specialized": "SpecializedMoEConfig", "cutlass": "CutlassBf16Config", "cutile": "CuTileBf16Config",
           "cudnn_frost": "CudnnFrostBf16Config", "cudnn": "CudnnGroupedGemmBf16Config"}
KERNEL = "flashinfer.fused_moe.backends.specialized.kernels.bf16_prefill_sm120_qwen4"
PACKAGES = ["torch", "nvidia-cudnn-frontend", "nvidia-cudnn-cu13", "nvidia-cutlass-dsl", "cuda-tile",
            "nvidia-cuda-tileiras"]


def versions():
    import flashinfer
    from flashinfer import _build_meta
    out = {"flashinfer": flashinfer.__version__, "flashinfer_commit": getattr(_build_meta, "__git_commit__", None)}
    for p in PACKAGES:
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            out[p] = None
    return out


def make_layer(F, name, w, w2):
    E, H, I = w2.shape
    layer = F.MoELayer(F.MoEConfig(
        routing=F.RoutingConfig(num_experts=E, top_k=8),
        quant=F.QuantConfig(weight=F.QuantFormat.BF16, activation=F.QuantFormat.BF16),
        experts=F.ExpertConfig(intermediate_size=I), activation=F.SwiGLU(),
        execution=F.ExecutionConfig(tune_max_num_tokens=8192),
        backend=F.BackendOptions(candidates=(getattr(F, CONFIGS[name])(),))))
    key, cfg = layer.runners[0].backend_key, getattr(F, CONFIGS[name])
    if name == "specialized":  # it reads the weights prepared for the CUTLASS backend
        key, cfg = "cutlass_bf16", F.CutlassBf16Config
    pack = F.MoEWeightPack()
    pack.prepare_for(key, cfg().prepare_weights(w, w2, num_local_experts=E, hidden_size=H, intermediate_size=I,
                                                activation=F.SwiGLU(), device=w.device))
    return layer, pack


def run(name, shape_file, shape_ids, reps, out):
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import common as mb
    import flashinfer.fused_moe as F
    from flashinfer.autotuner import autotune
    if not hasattr(F, CONFIGS[name]):
        sys.exit(f"this FlashInfer has no {CONFIGS[name]}: see env/setup_flashinfer_source.sh")
    if name == "specialized" and importlib.util.find_spec(KERNEL) is None:
        sys.exit("this FlashInfer has no bf16_prefill_sm120_qwen4 kernel: leave specialized out (BACKENDS in "
                 "scripts/flashinfer_backends.sh), or install a checkout that has it")
    mb.REPS = reps
    inp_mod, ref = mb.load(mb.OP / "input.py", "op_input"), mb.load(mb.OP / "reference.py", "op_reference").Model()
    shapes = json.loads((mb.OP / shape_file).read_text())
    ver = versions()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("")
    for sid in shape_ids or shapes:
        kw = shapes[sid]["input_kwargs"]
        inp = inp_mod._make_inputs(**kw)
        E, _, I = inp["w2"].shape
        want = ref(**inp)
        w = torch.cat([inp["w13"][:, I:], inp["w13"][:, :I]], dim=1).contiguous()  # FlashInfer's [up, gate] rows
        layer, pack = make_layer(F, name, w, inp["w2"])
        del w
        act = F.MoEActivationPack(inp["x"], None, inp["topk_ids"].int().contiguous(), inp["topk_weights"].float())

        def call():
            return layer(act, pack)

        with autotune(True):
            y = call()
        torch.cuda.synchronize()
        cnt = torch.bincount(inp["topk_ids"].flatten().long(), minlength=E)
        row = {"backend": name, "shape": sid, "n": kw["n"], "sample": kw["sample"],
               "distinct_experts": int((cnt > 0).sum()), "hottest_expert_rows": int(cnt.max()),
               **mb.errors(y, want), **mb.time_graph(call),
               "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "versions": ver}
        print(json.dumps(row), flush=True)
        with open(out, "a") as f:
            f.write(json.dumps(row) + "\n")
        del inp, want, layer, pack, act, call, y
        torch.cuda.empty_cache()


def summarize(folder):
    rows = collections.defaultdict(list)
    for f in sorted(Path(folder).glob("*.jsonl")):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            rows[(r["shape"], r["backend"])].append(r)
    names = [n for n in CONFIGS if any(b == n for _, b in rows)]
    print("| Tokens | Experts reached | Tokens on the busiest expert | " + " | ".join(names)
          + " | specialized vs the fastest other |")
    print("|---" * (4 + len(names)) + "|")
    for s in sorted({s for s, _ in rows}, key=int):
        mean = {n: statistics.mean(r["us_median"] for r in rows[(s, n)]) for n in names if rows.get((s, n))}
        r = next(rows[(s, n)][0] for n in mean)
        others = {n: v for n, v in mean.items() if n != "specialized"}
        gain = "-"
        if "specialized" in mean and others:
            best = min(others, key=others.get)
            gain = f"{others[best] / mean['specialized']:.2f}x ({best})"
        label = f"{r['n']:,}" + ("" if r["sample"] == "median" else ", " + r["sample"])
        print(f"| {label} | {r['distinct_experts']} | {r['hottest_expert_rows']:,} | "
              + " | ".join(f"{mean[n]:,.1f}" if n in mean else "-" for n in names) + f" | {gain} |")
    print("\nus per call; mean over runs of each run's median. Runs, largest gap between runs (max - min, % of the mean) "
          "and largest rel L2 error against the fp32 reference:")
    for n in names:
        gaps, errs, runs = [], [], set()
        for (_, b), rs in rows.items():
            if b == n:
                m = [r["us_median"] for r in rs]
                gaps.append(100 * (max(m) - min(m)) / statistics.mean(m))
                errs.append(max(r["rel_l2"] for r in rs))
                runs.add(len(rs))
        print(f"- {n}: {'/'.join(map(str, sorted(runs)))} runs, {max(gaps):.1f}%, {max(errs):.4f}")
    used = {json.dumps(r["versions"], sort_keys=True) for rs in rows.values() for r in rs if "versions" in r}
    for u in sorted(used):
        print("\nVersions: " + ", ".join(f"{k} {v}" for k, v in json.loads(u).items()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("backend", nargs="?", choices=list(CONFIGS))
    ap.add_argument("--mixed", action="store_true")
    ap.add_argument("--shapes", default=None)
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--summarize", metavar="DIR", default=None)
    a = ap.parse_args()
    if a.summarize:
        return summarize(a.summarize)
    if not a.backend:
        ap.error("give a backend, or --summarize DIR")
    out = a.out or Path(__file__).resolve().parents[1] / "out" / "bench" / f"flashinfer-{a.backend}.jsonl"
    run(a.backend, "shapes-mixed.json" if a.mixed else "shapes.json", a.shapes.split(",") if a.shapes else None, a.reps, out)


if __name__ == "__main__":
    sys.exit(main())
