#!/usr/bin/env python3
"""Capture real MoE routing from Qwen4-35B-A3B decoding under config P (bench/trace/serve_config_p.sh started with
--enable-return-routed-experts).

N users arrive at once, as in the config P capacity proof, but each prompt is a real document instead of random
token ids: one LongBench-v2 question per user, its document cut in the middle (LongBench's own rule) so the whole
chat prompt is about PROMPT tokens. Each user then decodes GEN tokens with the model's default sampling and a fixed
seed per user; ignore_eos keeps every user decoding to the end, so the batch stays full like the capacity proof.

vLLM records the top-k expert ids inside the served forward pass (CUDA graphs and all) and returns them per token.
Only decode tokens are kept: routing_prompt_start = prompt length drops the prefill rows.

Output (data/traces/<tag>.npz + .json):
  topk_ids    uint8 [users, GEN-1, layers, top_k]  expert ids per decode token (the last sampled token is never
                                                   forwarded, so it has no row)
  prompt_len  int32 [users]
  JSON: per-user source item, seed, timings, the first output characters, and the server's version.

--prefill keeps the PROMPT rows instead (routed_experts_prompt_start = 0, gen 1): the routing of real prefill
chunks, for the prefill MoE operator. Output topk_ids uint8 [users, prompt rows, layers, top_k], tag suffix -prefill.

Usage: bench/trace/collect_routing.py MODEL_DIR [--port 8410] [--users 61] [--prompt 126000] [--gen 1024] [--prefill]
"""
import argparse
import base64
import hashlib
import io
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "longbench-v2" / "data.json"

# LongBench-v2's zero-shot prompt (its pred.py template), unchanged.
TEMPLATE = """Please read the following text and answer the question below.

<text>
$DOC$
</text>

What is the correct answer to this question: $Q$
Choices:
(A) $C_A$
(B) $C_B$
(C) $C_C$
(D) $C_D$

Format your response as follows: "The correct answer is (insert answer here)"."""


def chat_ids(tok, text):
    ids = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=True,
                                  return_dict=True)["input_ids"]
    return ids[0] if ids and isinstance(ids[0], list) else list(ids)


def fill(item, doc):
    return (TEMPLATE.replace("$DOC$", doc).replace("$Q$", item["question"]).replace("$C_A$", item["choice_A"])
            .replace("$C_B$", item["choice_B"]).replace("$C_C$", item["choice_C"]).replace("$C_D$", item["choice_D"]))


def build_prompts(tok, n, target):
    items = sorted(json.loads(DATA.read_text()), key=lambda x: x["_id"])
    out = []
    for it in items:
        overhead = len(chat_ids(tok, fill(it, "")))
        budget = target - overhead
        doc = tok.encode(it["context"], add_special_tokens=False)
        if len(doc) < budget:  # only documents long enough to fill the prompt, so every user carries ~target tokens
            continue
        doc = doc[: budget // 2] + doc[len(doc) - (budget - budget // 2):]  # LongBench-v2: cut the middle
        ids = chat_ids(tok, fill(it, tok.decode(doc)))
        out.append({"id": it["_id"], "domain": it["domain"], "sub_domain": it["sub_domain"], "ids": ids})
        if len(out) == n:
            return out
    raise SystemExit(f"only {len(out)} LongBench-v2 items reach {target} tokens")


def post(url, body, timeout=7200):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--port", type=int, default=8410)
    ap.add_argument("--users", type=int, default=61)
    ap.add_argument("--prompt", type=int, default=126000)
    ap.add_argument("--gen", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--tag", default="qwen4-config-p-longbench-v2")
    ap.add_argument("--prefill", action="store_true", help="keep the prompt rows (prefill routing), gen = 1")
    a = ap.parse_args()
    if a.prefill:
        a.gen, a.tag = 1, a.tag + "-prefill"
    base = f"http://127.0.0.1:{a.port}"

    tok = AutoTokenizer.from_pretrained(a.model_dir, trust_remote_code=True)
    t0 = time.time()
    prompts = build_prompts(tok, a.users, a.prompt)
    print(f"built {len(prompts)} prompts in {time.time() - t0:.0f} s, lengths "
          f"{min(len(p['ids']) for p in prompts)}-{max(len(p['ids']) for p in prompts)}", flush=True)

    def one(i):
        p = prompts[i]
        body = {"model": "qwen4-35b-a3b", "prompt": p["ids"], "max_tokens": a.gen, "ignore_eos": True,
                "seed": a.seed + i, "routed_experts_prompt_start": 0 if a.prefill else len(p["ids"])}
        s = time.time()
        r = post(base + "/v1/completions", body)
        c = r["choices"][0]
        re = np.load(io.BytesIO(base64.b64decode(c["routed_experts"])))
        return i, re, {"user": i, "id": p["id"], "domain": p["domain"], "sub_domain": p["sub_domain"],
                       "prompt_len": len(p["ids"]), "seed": a.seed + i, "start_s": round(s - start, 2),
                       "total_s": round(time.time() - s, 2), "completion_tokens": r["usage"]["completion_tokens"],
                       "routing_rows": int(re.shape[0]), "text_head": c["text"][:300]}

    start = time.time()
    with ThreadPoolExecutor(a.users) as ex:
        res = sorted(ex.map(one, range(len(prompts))), key=lambda x: x[0])
    wall = time.time() - start

    rows = min(r[1].shape[0] for r in res)
    topk = np.stack([r[1][:rows] for r in res]).astype(np.uint8)
    out = ROOT / "data" / "traces"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{a.tag}.npz", topk_ids=topk,
                        prompt_len=np.array([len(p["ids"]) for p in prompts], np.int32))
    meta = {"tag": a.tag, "users": a.users, "prompt_target": a.prompt, "gen": a.gen, "wall_s": round(wall, 1),
            "topk_ids_shape": list(topk.shape), "dataset_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
            "server_version": json.loads(urllib.request.urlopen(base + "/version").read()),
            "sampling": "model defaults (generation_config.json), per-user seed, ignore_eos", "per_user": [r[2] for r in res]}
    (out / f"{a.tag}.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: meta[k] for k in ("users", "gen", "wall_s", "topk_ids_shape")}), flush=True)


if __name__ == "__main__":
    main()
