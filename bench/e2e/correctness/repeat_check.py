#!/usr/bin/env python3
"""Bitwise repeatability of K14a (weights as passed) and tuned Triton at the prefill sizes seen in the server."""
import sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "bench"))
import common as mb, prefill_bench as pb, gate as cc, check_prefill as cp  # noqa: E402
cc.mb.OP = pb.OP
im = mb.load(pb.OP / "input.py", "i"); base = im._make_inputs(n=2048)
cc._WEIGHTS.update(w13=base["w13"], w2=base["w2"])
rng = np.random.default_rng(5)
impls = {"K14a_given": mb.make_file(str(ROOT / "out/e2ek/K14a_given.py")), "triton": pb.IMPLS["vllm_triton_tuned"]}
for n in [65, 100, 1456, 1771, 2507, 3001, 5231, 7205, 7424, 7448, 7680, 7851, 8000, 8191, 8192]:
    inp = cc.make_inputs(im, n, cp.trace_routing(n, rng), seed=n)
    res = []
    for name, mk in impls.items():
        call = mk(dict(inp)); o = call().clone()
        same = all(torch.equal(o, call()) for _ in range(4))
        res.append(f"{name} {'same' if same else 'DIFF'}")
    print(n, *res, flush=True)
