#!/usr/bin/env python3
"""Time and check MoE prefill implementations on the qwen4_moe_prefill operator's own inputs.

Same method as bench/common.py (CUDA graph, L2 flushed by a read-only pass before every replay, flush outside
the timed window, median of REPS), on the prefill shapes (2048 / 4096 / 7646 / 8192 tokens, real routing).

Implementations:
  flashinfer_vllm        what vLLM runs in config P: flashinfer cutlass_fused_moe with the kernel variants vLLM's
                         start-up warm-up picked in the config P profile (FC1 Fused_Moe_Kernel_sm80 64x128x64
                         3-stage, FC2 MoeFCGemm 128x128x64), forced through profile_ids. Autotuning standalone picks
                         other, slower variants (32x128 tiles), so it is not used here.
  flashinfer_autotuned   cutlass_fused_moe autotuned standalone, for reference only (see above)
  vllm_triton            vLLM's Triton fused_experts with its default tiles
  vllm_triton_tuned      the same with the tiles bench/study/tune_triton_prefill.py found (nearest tuned token count)
  fi_<backend>[_tuned]   flashinfer's unified MoELayer (flashinfer.fused_moe.layer) with ONE BF16 backend that supports
                         sm_120: frost (cuDNN Frost CuTe DSL grouped GEMMs, the SM120 BF16 port and swap-AB of
                         flashinfer PRs #5762 and #6504), cutile (cuTile), cutlass (the CUTLASS backend behind
                         cutlass_fused_moe). Plain = the backend's default tactic; _tuned = tactics picked by
                         flashinfer's autotuner on the first call (it tunes on its own synthetic routing)
  sonicmoe               SonicMoE's forward (Guo et al., arXiv 2512.14080; sonic-moe 0.1.2.post1, QuACK CuTe DSL
                         grouped GEMMs that gather token rows on load), inference mode, w13 in its concatenated
                         [gate, up] layout. Installed outside the venv: SONICMOE_PATH=<pip --target folder>
  file:<path.py>         any module exposing class Model with the reference's forward signature (a kernel step)
Controls (must FAIL the correctness gate): ctl_swap_gate_up, ctl_drop_one_expert (bench/common.py).

Bytes and floors per shape (every byte counted, rates measured on this card at 2250 MHz):
  unique bytes   distinct experts x 6 MiB of weights + x read + out written
  floor rung 1   today's kernel split (permute, FC1, FC2, finalize), each at max(bytes / 1470 GB/s, FLOPs / 431.9
                 TFLOP/s), bytes including the permuted copies and the bf16 intermediate
  floor rung 2   FC1 gathers token rows from x in L2 (no permute pass and no permuted copy)
  floor rung 3   rung 2 and FC2 adds its rows into the output (no finalize pass)
Run under bench/run.sh.  Usage: bench/prefill_bench.py [--impl a,b,...] [--shapes 0,1,...]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as mb  # noqa: E402

OP = mb.ROOT / "bench" / "op" / "qwen4_moe_prefill"
MIXED_GBPS, MMA_TFLOPS = 1470.0, 431.9  # microbench: mixed read+write DRAM, dense bf16 mma.sync at 2250 MHz
FI_PROFILE_IDS = [4, 16]  # flashinfer tactic indices of vLLM's picks (results/study/prefill-moe/tactics-*.jsonl)


def floors(n, distinct, H=2048, I=512, topk=8):
    rows = n * topk
    w13, w2 = distinct * 2 * I * H * 2, distinct * H * I * 2
    a_in, inter, a_out, x, y = rows * H * 2, rows * I * 2, rows * H * 2, n * H * 2, n * H * 2
    f1, f2 = 2 * rows * H * 2 * I, 2 * rows * I * H
    us = lambda b: b / MIXED_GBPS / 1e3
    tf = lambda f: f / MMA_TFLOPS / 1e6
    fc2 = max(us(w2 + inter + a_out), tf(f2))
    r1 = us(x + a_in) + max(us(w13 + a_in + inter), tf(f1)) + fc2 + us(a_out + y)
    r2 = max(us(w13 + inter), tf(f1)) + fc2 + us(a_out + y)
    r3 = max(us(w13 + inter + w2 + inter + y), tf(f1 + f2))
    return {"floor_rung1_us": round(r1, 1), "floor_rung2_us": round(r2, 1), "floor_rung3_us": round(r3, 1)}


def _flashinfer(inp, profile_ids=None):
    from flashinfer.autotuner import autotune
    from flashinfer.fused_moe import cutlass_fused_moe
    inter = inp["w2"].shape[2]
    w31 = torch.cat([inp["w13"][:, inter:], inp["w13"][:, :inter]], dim=1).contiguous()  # vLLM swap_w13_to_w31
    out = torch.empty_like(inp["x"])
    ids = inp["topk_ids"].to(torch.int)
    extra = {"profile_ids": profile_ids} if profile_ids else {}

    def call():
        cutlass_fused_moe(input=inp["x"], token_selected_experts=ids, token_final_scales=inp["topk_weights"],
                          fc1_expert_weights=w31, fc2_expert_weights=inp["w2"], output_dtype=torch.bfloat16,
                          quant_scales=[], output=out, **extra)
        return out

    if profile_ids:
        call()
    else:
        with autotune(True):
            call()
    torch.cuda.synchronize()
    return call


def _fi_layer(inp, backend, tuned):
    from flashinfer.autotuner import autotune
    from flashinfer.fused_moe import api as A
    from flashinfer.fused_moe.layer import MoELayer
    cfg = {"frost": A.CudnnFrostBf16Config, "cutile": A.CuTileBf16Config, "cutlass": A.CutlassBf16Config}[backend]()
    E, H, I = inp["w2"].shape
    w31 = torch.cat([inp["w13"][:, I:], inp["w13"][:, :I]], dim=1).contiguous()  # canonical [up, gate] rows
    layer = MoELayer(A.MoEConfig(routing=A.RoutingConfig(num_experts=E, top_k=inp["topk_ids"].shape[1]),
                                 quant=A.QuantConfig(weight=A.QuantFormat.BF16, activation=A.QuantFormat.BF16),
                                 experts=A.ExpertConfig(intermediate_size=I),
                                 backend=A.BackendOptions(candidates=(cfg,))))
    wp = A.MoEWeightPack()
    for r in layer.runners:
        wp.prepare_for(r.backend_key, type(cfg).prepare_weights(w31, inp["w2"], num_local_experts=E, hidden_size=H,
                                                                intermediate_size=I, device=w31.device))
    del w31
    tw = inp["topk_weights"].float()  # PackedPrecomputed takes float32 weights (a no-op for float32 inputs)
    act = A.MoEActivationPack(inp["x"], None, inp["topk_ids"], tw)

    def call():
        if tw.data_ptr() != inp["topk_weights"].data_ptr():
            tw.copy_(inp["topk_weights"])
        return layer(act, wp)

    if tuned:
        with autotune(True):
            call()
    else:
        call()
    torch.cuda.synchronize()
    return call


def _sonicmoe(inp):
    import os
    if os.environ.get("SONICMOE_PATH"):
        sys.path.append(os.environ["SONICMOE_PATH"])  # appended: the venv's own packages (quack, cutlass-dsl) win
    from sonicmoe.enums import ActivationType
    from sonicmoe.functional import moe_general_routing_inputs
    n, k = inp["topk_ids"].shape
    E = inp["w2"].shape[0]
    tok = torch.arange(n, device=inp["x"].device, dtype=torch.int32).repeat_interleave(k)  # sorted token ids
    w1, w2 = inp["w13"].permute(1, 2, 0), inp["w2"].permute(1, 2, 0)  # SonicMoE keeps the expert dim last

    def call():
        with torch.inference_mode():
            return moe_general_routing_inputs(inp["x"], inp["topk_weights"].flatten().float(), tok,
                                              inp["topk_ids"].flatten(), w1, None, w2, None, E,
                                              torch.cuda.current_stream().cuda_stream, ActivationType.SWIGLU,
                                              is_inference_mode_enabled=True, concat_layout=True)[0]

    call()
    torch.cuda.synchronize()
    return call


IMPLS = {
    "flashinfer_vllm": lambda inp: _flashinfer(inp, FI_PROFILE_IDS),
    "flashinfer_autotuned": lambda inp: _flashinfer(inp),
    "vllm_triton": mb.make_vllm_triton,
    "vllm_triton_tuned": mb.make_vllm_triton_tuned,
    **{f"fi_{b}{t}": (lambda b, t: lambda inp: _fi_layer(inp, b, bool(t)))(b, t)
       for b in ["frost", "cutile", "cutlass"] for t in ["", "_tuned"]},
    "sonicmoe": _sonicmoe,
    "ctl_swap_gate_up": mb.IMPLS["ctl_swap_gate_up"],
    "ctl_drop_one_expert": mb.IMPLS["ctl_drop_one_expert"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", default="flashinfer_vllm,vllm_triton,vllm_triton_tuned,ctl_swap_gate_up,"
                                      "ctl_drop_one_expert")
    ap.add_argument("--shapes", default=None)
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--out", default=str(mb.ROOT / "out" / "bench" / "prefill_bench.jsonl"))
    a = ap.parse_args()
    mb.REPS = a.reps
    inp_mod, ref_mod = mb.load(OP / "input.py", "op_input"), mb.load(OP / "reference.py", "op_reference")
    shapes = json.loads((OP / "shapes.json").read_text())
    ids = a.shapes.split(",") if a.shapes else list(shapes)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fout = open(a.out, "a")
    ref_model = ref_mod.Model()
    for sid in ids:
        kw = shapes[sid]["input_kwargs"]
        inp = inp_mod._make_inputs(**kw)
        n = kw["n"]
        ref = ref_model(**inp)
        cnt = torch.bincount(inp["topk_ids"].flatten().long().clamp_min(0), minlength=256)
        distinct = int((cnt > 0).sum())
        H, I = inp["w2"].shape[1], inp["w2"].shape[2]
        nbytes = distinct * 3 * H * I * 2 + n * H * 2 * 2
        for name in a.impl.split(","):
            make = mb.make_file(name[5:]) if name.startswith("file:") else IMPLS[name]
            call = make(inp)
            out = call()
            torch.cuda.synchronize()
            row = {"impl": name, "shape": sid, "n": n, "sample": kw.get("sample"), "distinct_experts": distinct,
                   "hottest_expert_rows": int(cnt.max()), "unique_bytes": nbytes, **mb.errors(out, ref),
                   **floors(n, distinct, H, I)}
            if not name.startswith("ctl_"):
                row.update(mb.time_graph(call))
                row["pct_of_rung2_floor"] = round(100 * row["floor_rung2_us"] / row["us_median"], 1)
            row["time"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            print(json.dumps(row), flush=True)
            fout.write(json.dumps(row) + "\n")
            fout.flush()
            del call, out
        del inp, ref
        torch.cuda.empty_cache()


if __name__ == "__main__":
    sys.exit(main())
