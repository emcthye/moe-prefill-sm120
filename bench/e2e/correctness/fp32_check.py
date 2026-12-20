#!/usr/bin/env python3
"""FP32 check on in-model data: MoE inputs dumped from the K14a server (first 8192-token prefill step, layers 0, 13,
26, 39) run through the FP32 reference and each implementation; same verdict as the kernel gate (bench/gate.py).
Also: the output the server produced equals an offline rerun of the same kernel file bit for bit.
Usage: fp32_check.py DUMP_DIR K14a_packed.py K14a_prefill_given_layout.py
"""
import json, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "bench"))
import gate as cc, common as mb, prefill_bench as pb  # noqa: E402

cc.mb.OP = pb.OP
ref = mb.load(pb.OP / "reference.py", "op_reference").Model()
dump, packed, given = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
impls = {"K14a (packed)": mb.make_file(packed), "K14a (weights as passed)": mb.make_file(given),
         "tuned Triton": pb.IMPLS["vllm_triton_tuned"], "stock FlashInfer": pb.IMPLS["flashinfer_vllm"]}
for f in sorted(dump.glob("layer*.pt")):
    d = torch.load(f)
    inp = {k: d[k].cuda() for k in ["x", "w13", "w2", "topk_weights", "topk_ids"]}
    want = ref(**inp)
    row = {"layer": d["layer"], "n": d["n"], "x_rms": float(inp["x"].float().pow(2).mean().sqrt()),
           "in_server": cc.verdict(d["out"].cuda(), want)}
    for name, make in impls.items():
        out = make(dict(inp))()
        row[name] = cc.verdict(out, want)
        if name == "K14a (weights as passed)":
            row["server_equals_offline_bitwise"] = bool(torch.equal(out.cpu(), d["out"]))
        del out
    print(json.dumps(row), flush=True)
    del inp, want; torch.cuda.empty_cache()
