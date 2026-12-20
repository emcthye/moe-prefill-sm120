#!/usr/bin/env python3
"""One call of one implementation on one shape, for Nsight Compute / Nsight Systems.

The timed call sits inside the NVTX range "moe" after warm-up and an L2 flush, so a profiler can select exactly its
kernels. Implementations are bench/prefill_bench.py's (flashinfer_vllm, vllm_triton_tuned, fi_cutile, ...,
file:<path.py>); shape ids are bench/op/qwen4_moe_prefill/shapes.json's (2 = 7646 tokens).
    tools/ncu.sh --nvtx --nvtx-include "moe/" --set full -o profiles/<name>/s2 \
        python bench/profile_target.py file:kernels/cute_dsl/K14a_prefill_skip_padding_rows.py 2
"""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as mb  # noqa: E402
import prefill_bench as pb  # noqa: E402


def main():
    impl, sid = sys.argv[1], sys.argv[2]
    inp_mod = mb.load(pb.OP / "input.py", "op_input")
    kw = json.loads((pb.OP / "shapes.json").read_text())[sid]["input_kwargs"]
    inp = inp_mod._make_inputs(**kw)
    call = mb.make_file(impl[5:])(inp) if impl.startswith("file:") else pb.IMPLS[impl](inp)
    for _ in range(3):
        call()
    flush = torch.empty(mb.FLUSH_MIB << 20, dtype=torch.uint8, device="cuda")
    flush.sum(dtype=torch.int32)
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_push("moe")
    call()
    torch.cuda.nvtx.range_pop()
    torch.cuda.synchronize()


if __name__ == "__main__":
    main()
