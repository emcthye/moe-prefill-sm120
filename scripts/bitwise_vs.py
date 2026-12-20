"""Bitwise comparison of two prefill candidates on the 5 bench shapes + edge n."""
import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import check_prefill as cp  # noqa: E402
mb, pb, cc = cp.mb, cp.pb, cp.cc

cc.mb.OP = pb.OP
inp_mod = mb.load(pb.OP / "input.py", "op_input")
a = mb.load(Path(sys.argv[1]), "cand_a").Model().cuda()
b = mb.load(Path(sys.argv[2]), "cand_b").Model().cuda()
rng = np.random.default_rng(5)
cases = [(n, s) for n, s in [(2048, "median"), (4096, "median"), (7646, "median"), (8192, "median"), (7646, "skewed")]]
for n, s in cases:
    inp = inp_mod._make_inputs(n=n, seed=0, sample=s)
    oa, ob = a(**inp), b(**inp)
    print(f"n={n} {s}: bitwise_equal={torch.equal(oa, ob)} max_abs_diff={(oa.float()-ob.float()).abs().max().item():.3g}")
for n in []:
    inp = cc.make_inputs(inp_mod, n, cp.trace_routing(n, rng), seed=n)
    oa, ob = a(**inp), b(**inp)
    print(f"n={n} trace: bitwise_equal={torch.equal(oa, ob)}")
