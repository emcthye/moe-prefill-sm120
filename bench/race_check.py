"""Data race check of a prefill kernel with compute-sanitizer's racecheck, plus a check of the output it produced.
usage: python bench/race_check.py kernels/cute_dsl/K14c_prefill_skip_padding_rows.py [tokens,tokens,...]

Every token picks the same 8 experts, so n tokens give 8 experts of n rows each. The default token counts cover all
four tile sizes (32, 64, 96 and 128 rows), each with and without a wholly-padding 16-row fragment. The checker makes a
kernel hundreds of times slower and keeps many CPU threads busy, so only the kernel calls run under it. The inputs and
the FP32 reference are made before it starts, and the outputs are compared after it ends.
COMPUTE_SANITIZER overrides the path of the tool. Run one check at a time: several at once can overload a machine."""
import os
import subprocess
import sys
from pathlib import Path

import torch

import common as mb

ROOT = Path(__file__).resolve().parents[1]
TOKENS = [1, 20, 40, 60, 80, 90, 104, 120, 128]


def make(folder, tokens):
    import gate as cc
    import prefill_bench as pb
    cc.mb.OP = pb.OP
    inputs, reference = mb.load(pb.OP / "input.py", "op_input"), mb.load(pb.OP / "reference.py", "op_reference").Model()
    g = torch.Generator("cuda").manual_seed(0)
    for name, shape in (("w13", (256, 1024, 2048)), ("w2", (256, 2048, 512))):
        cc._WEIGHTS[name] = (torch.randn(shape, generator=g, device="cuda") / 45).to(torch.bfloat16)
    cases = {}
    for n in tokens:
        i = cc.make_inputs(inputs, n, torch.arange(8, dtype=torch.int32).repeat(n, 1), seed=n)
        cases[n] = ({k: v.cpu() for k, v in i.items() if not k.startswith("w")}, reference(**i).cpu())
    torch.save({k: v.cpu() for k, v in cc._WEIGHTS.items()}, folder / "weights.pt")
    torch.save(cases, folder / "cases.pt")


def run(folder, kernel):
    """The only part that runs under the checker."""
    weights = {k: v.cuda() for k, v in torch.load(folder / "weights.pt", mmap=True).items()}
    model = mb.load(Path(kernel), "kernel").Model().cuda()
    out = {n: model(**{k: v.cuda() for k, v in i.items()}, **weights).cpu()
           for n, (i, _) in torch.load(folder / "cases.pt").items()}
    torch.save(out, folder / "out.pt")


def main(kernel, tokens):
    import gate as cc
    import prefill_bench as pb
    folder = ROOT / "out/race" / Path(kernel).stem
    folder.mkdir(parents=True, exist_ok=True)
    make(folder, tokens)
    torch.cuda.empty_cache()
    (folder / "out.pt").unlink(missing_ok=True)
    cuda = os.environ.get("CUDA_HOME", "/usr/local/cuda")
    tool = os.environ.get("COMPUTE_SANITIZER", f"{cuda}/bin/compute-sanitizer")
    # --report-api-errors no: libraries probe for newer CUDA versions and get an error code back by design
    r = subprocess.run([tool, "--tool", "racecheck", "--error-exitcode", "99", "--report-api-errors", "no",
                        sys.executable, __file__, "--under-checker", str(folder), kernel],
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    (folder / "racecheck.log").write_text(r.stdout)
    summary = [line.strip("= ") for line in r.stdout.splitlines() if "RACECHECK SUMMARY" in line]
    print(summary[-1] if summary else f"no summary, see {folder / 'racecheck.log'}")
    ok = r.returncode == 0 and bool(summary) and (folder / "out.pt").exists()
    if (folder / "out.pt").exists():
        cc.mb.OP = pb.OP
        out, cases = torch.load(folder / "out.pt"), torch.load(folder / "cases.pt")
        v = {n: cc.verdict(out[n], cases[n][1]) for n in out}
        ok &= all(x["pass"] for x in v.values())
        print(f"output: {sum(x['pass'] for x in v.values())} of {len(v)} token counts correct, "
              f"worst relative L2 error {max(x['rel_l2'] for x in v.values()):.1e}")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    if sys.argv[1] == "--under-checker":
        run(Path(sys.argv[2]), sys.argv[3])
    else:
        sys.exit(main(sys.argv[1], [int(t) for t in sys.argv[2].split(",")] if len(sys.argv) > 2 else TOKENS))
