"""Make out/correct/dump_plugin: the repo plugin plus an input dump for the FP32 check (env MOE_DUMP_DIR)."""
import shutil, sys
from pathlib import Path
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
shutil.rmtree(dst, ignore_errors=True); shutil.copytree(src, dst)
f = dst / "moe_candidate" / "__init__.py"
s = f.read_text()
old = '''        output.copy_(state["model"](hidden_states, w1, w2, wts, ids))
'''
new = '''        output.copy_(state["model"](hidden_states, w1, w2, wts, ids))
        # the first full-size step after the run script creates <dir>/ARM (start-up warm-up passes are skipped),
        # layers in call order
        # (n >= MOE_DUMP_N; with HiSparse a prefill step is not exactly 8192 rows); all 40 calls of that one step
        if (dump["dir"] and dump["seen"] < 40 and n >= dump["n"] and dump.get("step_n", n) == n
                and os.path.exists(dump["dir"] + "/ARM")):
            dump["step_n"] = n
            L = dump["seen"]; dump["seen"] += 1
            if L in dump["layers"]:
                torch.save({"layer": L, "n": n, "w13_ptr": w1.data_ptr(), "x": hidden_states.cpu(), "w13": w1.cpu(),
                            "w2": w2.cpu(), "topk_ids": ids.cpu(), "topk_weights": wts.cpu(), "out": output.cpu()},
                           f"{dump['dir']}/layer{L:02d}.pt")
                logger.info("dumped MoE call %d of the first n=%d step", L, n)
'''
assert s.count(old) == 1; s = s.replace(old, new)
old2 = '''    state = {"model": None}
'''
new2 = '''    state = {"model": None}
    dump = {"dir": os.environ.get("MOE_DUMP_DIR"), "n": int(os.environ.get("MOE_DUMP_N", "4096")), "seen": 0,
            "layers": {int(v) for v in os.environ.get("MOE_DUMP_LAYERS", "0,13,26,39").split(",")}}
'''
assert s.count(old2) == 1; s = s.replace(old2, new2)
f.write_text(s)
print("patched", f)
