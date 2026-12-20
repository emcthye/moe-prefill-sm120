# like bench/profile_target.py, but repeats (flush, call) N times so 200 kHz GPU-metrics bursts catch whole calls
import json, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path("bench").resolve()))
import moe_bench as mb
import prefill_bench as pb
impl, sid, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
op = pb.OP
inp_mod = mb.load(op / "input.py", "op_input")
kw = json.loads((op / "shapes.json").read_text())[sid]["input_kwargs"]
inp = inp_mod._make_inputs(**kw)
call = mb.make_file(impl[5:])(inp)
for _ in range(3): call()
flush = torch.empty(mb.FLUSH_MIB << 20, dtype=torch.uint8, device="cuda")
torch.cuda.synchronize()
for _ in range(n):
    flush.sum(dtype=torch.int32)
    call()
torch.cuda.synchronize()
