#!/usr/bin/env python3
"""Out-of-band gate for a prefill candidate kernel (qwen4_moe_prefill): every check a kernel step had to pass before
its numbers were recorded. Verdict: bench/gate.py (metadata.json tolerances), on prefill sizes and prefill routing:

  shapes      n = 1, 2, 7, 64, 127, 128, 129, 1000, 2047, 2048, 2049, 4095, 4097, 7646, 8192 (tile edges and the
              benchmark sizes), each with real routing drawn fresh from the prefill trace (consecutive tokens of one
              prompt at one layer)
  routing     at n = 2048 and 7646: (a) every token picks the SAME 8 experts (8 experts with n rows each, 248 empty);
              (b) tokens spread over all 256 experts as evenly as possible; (c) expert 0 in every token plus 7 random
              (one expert with n rows, as in real prefill chunks); (d) slot order reversed (ids and weights permuted
              together: output must not change beyond rounding)
  empty slots the last rows of a real chunk with every slot set to -1: those rows must come out exactly 0 and the
              other rows must match (reference.py: a -1 slot contributes nothing). REPORTED, NOT REQUIRED: vLLM marks
              CUDA-graph padding rows -1, but config P captures graphs only up to 64 tokens
              (--max-cudagraph-capture-size 64), so a prefill step runs eagerly, unpadded, and never carries -1 rows.
              vLLM's Triton fused_experts fails this check (it reads expert -1's weights) and is still correct in
              production
  values      x * 8 and x / 8 at n = 2048, judged on rel L2 only (the elementwise atol is calibrated for x ~ N(0, 1))
  determinism the same inputs twice at n = 7646 (and the skewed sample) -> bitwise identical output
  graph       at n = 2048 and 7646, the call captured in a CUDA graph and replayed with NEW routing written into the
              same input buffers gives the reference for the new routing (catches host-side decisions baked in at
              capture time, e.g. per-expert row counts)

Usage: bench/check_prefill.py <candidate.py | impl:<name>> [--quick] [--skip-reported]
       impl:<name> gates one of bench/prefill_bench.py's implementations, e.g. impl:vllm_triton_tuned (a baseline,
       must pass) or impl:ctl_swap_gate_up (a control, must fail)
Exit code 0 = every required check passed (the summary line comes before the reported-only checks; a fault in those
leaves the summary standing). One JSON line per check on stdout.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gate as cc  # noqa: E402
import common as mb  # noqa: E402
import prefill_bench as pb  # noqa: E402

E, TOPK = 256, 8
TRACE = mb.ROOT / "data" / "traces" / "qwen4-config-p-longbench-v2-prefill.npz"
SIZES = [1, 2, 7, 64, 127, 128, 129, 1000, 2047, 2048, 2049, 4095, 4097, 7646, 8192]
_TRACE = {}


def trace_routing(n, rng):
    """n consecutive prompt tokens of a random user at a random layer and start."""
    if not _TRACE:
        _TRACE["t"] = np.load(TRACE)["topk_ids"]  # (users, rows, layers, 8)
    t = _TRACE["t"]
    u, rows, layers, _ = t.shape
    s = int(rng.integers(rows - n + 1))
    return torch.from_numpy(t[rng.integers(u), s:s + n, rng.integers(layers)].astype(np.int32))


class ImplModel:
    """Wraps a prefill_bench implementation factory (make(inp) -> call) in the Model calling convention. The call is
    built once per set of input buffers (a factory may warm up and synchronize, which is illegal inside a CUDA-graph
    capture) and reused while the buffers are the same, as the graph check rewrites them in place."""

    def __init__(self, name):
        self.make = pb.IMPLS[name]
        self.key, self.call = None, None

    def cuda(self):
        return self

    def __call__(self, **inp):
        key = tuple((k, v.data_ptr(), tuple(v.shape)) for k, v in sorted(inp.items()) if torch.is_tensor(v))
        if key != self.key:  # the cached call holds the old buffers, so their addresses cannot be reused meanwhile
            self.key, self.call = None, None
            self.call, self.key = self.make(inp), key
        return self.call()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("candidate")
    ap.add_argument("--quick", action="store_true", help="n in {1, 129, 2048, 7646} only, for sanitizer runs")
    ap.add_argument("--skip-reported", action="store_true", help="skip the reported-only checks (empty slots)")
    a = ap.parse_args()
    cc.mb.OP = pb.OP  # gate() reads the operator's tolerances from mb.OP / metadata.json
    inp_mod = mb.load(pb.OP / "input.py", "op_input")
    base = inp_mod._make_inputs(n=2048)  # the one weight set every check shares (cc.make_inputs reuses it)
    cc._WEIGHTS.update(w13=base["w13"], w2=base["w2"])
    del base
    ref = mb.load(pb.OP / "reference.py", "op_reference").Model()
    if a.candidate.startswith("impl:"):
        model = ImplModel(a.candidate[5:])
    else:
        model = mb.load(Path(a.candidate), "candidate").Model().cuda()
    rng = np.random.default_rng(11)
    failed = 0
    mk = lambda n, ids, seed, sc=1.0: cc.make_inputs(inp_mod, n, ids, seed=seed, x_scale=sc)

    def report(name, res, required=True):
        nonlocal failed
        failed += required and not res["pass"]
        print(json.dumps({"check": name, **res, **({} if required else {"required": False})}), flush=True)

    for n in ([1, 129, 2048, 7646] if a.quick else SIZES):
        inp = mk(n, trace_routing(n, rng), n)
        report(f"shapes n={n}", cc.verdict(model(**inp), ref(**inp)))
    for n in [2048, 7646]:
        if a.quick and n != 7646:
            continue
        for kind in ["same8", "spread", "hot"]:
            inp = mk(n, cc.adversarial(kind, n, rng), 100 + n)
            report(f"routing {kind} n={n}", cc.verdict(model(**inp), ref(**inp)))
        inp = mk(n, trace_routing(n, rng), 200 + n)
        rev = dict(inp, topk_ids=inp["topk_ids"].flip(1).contiguous(),
                   topk_weights=inp["topk_weights"].flip(1).contiguous())
        report(f"routing slot-order n={n}", cc.verdict(model(**rev), ref(**inp)))
    for sc in [8.0, 0.125]:
        inp = mk(2048, trace_routing(2048, rng), 300, sc)
        report(f"values x*{sc} n=2048", cc.verdict(model(**inp), ref(**inp), scale_free=True))
    for label, ids in [("trace", trace_routing(7646, rng)), ("skewed", inp_mod.routing(7646, "skewed"))]:
        inp = mk(7646, ids, 400)
        o1, o2 = model(**inp).clone(), model(**inp).clone()
        same = bool(torch.equal(o1, o2))
        failed += not same
        print(json.dumps({"check": f"determinism {label} n=7646", "pass": same}), flush=True)
    for n in [2048, 7646]:
        inp = mk(n, trace_routing(n, rng), 500 + n)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                model(**inp)
        torch.cuda.current_stream().wait_stream(s)
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph):
                gout = model(**inp)
        except Exception as e:  # noqa: BLE001  not capturable is a failure: vLLM may capture the MoE call
            report(f"graph replay new-routing n={n}", {"pass": False, "error": str(e).splitlines()[0][:200]})
            continue
        new = mk(n, trace_routing(n, rng), 600 + n)
        for k in ["x", "topk_ids", "topk_weights"]:
            inp[k].copy_(new[k])
        graph.replay()
        torch.cuda.synchronize()
        report(f"graph replay new-routing n={n}", cc.verdict(gout, ref(**new)))
    print(json.dumps({"summary": "PASS" if failed == 0 else f"FAIL ({failed} checks)"}), flush=True)
    # Reported-only checks run after the summary: a kernel that does not support -1 ids may fault (an illegal
    # address ends the CUDA context), which must not hide the required checks. The exit code is the required result.
    for n, r in [(2048, 2000), (7646, 7616)]:
        if a.skip_reported:
            break
        ids = trace_routing(n, rng)
        ids[r:] = -1
        inp = mk(n, ids, 700 + n)
        out, want = model(**inp), ref(**inp)
        res = cc.verdict(out, want)
        res["empty_rows_zero"] = bool((out[r:] == 0).all())
        res["pass"] = res["pass"] and res["empty_rows_zero"]
        report(f"empty slots {n - r} of {n} rows", res, required=False)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
