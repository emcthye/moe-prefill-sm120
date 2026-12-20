#!/usr/bin/env python3
"""Server correctness client: greedy LongBench-v2 answers, one request at a time, against a running config P server.

Prompts: LongBench-v2 items in _id order, the benchmark's zero-shot template, chat template with thinking OFF (the
answer comes straight after the prefill, so it depends directly on the prefill). Documents longer than --cap tokens are
cut in the middle (LongBench-v2's own rule); shorter ones are kept whole, so the last prefill chunk varies in size.
Concurrency 1: each prompt is prefilled alone in 8192-token chunks, so every arm sees the same MoE call sizes and the
same batch composition. Temperature 0, top-20 logprobs at every generated token, a cache_salt per run so a repeated
run cannot be served from the prefix cache.

Usage: client.py MODEL_DIR --out f.jsonl [--port 8410] [--items 200] [--start 0] [--cap 48000] [--gen 96] [--salt r1]
"""
import argparse, json, re, sys, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "bench" / "trace"))
import collect_routing as cr  # noqa: E402  (LongBench-v2 template and data path)

ANSWER = re.compile(r"correct answer is \(?([ABCD])\)?", re.I)


def build(model_dir, items, start, cap):
    cache = Path(__file__).resolve().parent / f"prompts-nothink-{start}-{items}-{cap}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    def ids_of(text):
        ids = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=True,
                                      enable_thinking=False, return_dict=True)["input_ids"]
        return list(ids[0]) if ids and isinstance(ids[0], list) else list(ids)
    data = sorted(json.loads(cr.DATA.read_text()), key=lambda x: x["_id"])[start:start + items]
    out = []
    for it in data:
        budget = cap - len(ids_of(cr.fill(it, "")))
        doc = tok.encode(it["context"], add_special_tokens=False)
        if len(doc) > budget:
            doc = doc[: budget // 2] + doc[len(doc) - (budget - budget // 2):]
        out.append({"id": it["_id"], "answer": it["answer"], "length": it["length"],
                    "ids": ids_of(cr.fill(it, tok.decode(doc)))})
    cache.write_text(json.dumps(out))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir"); ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=8410); ap.add_argument("--items", type=int, default=200)
    ap.add_argument("--start", type=int, default=0); ap.add_argument("--cap", type=int, default=48000)
    ap.add_argument("--gen", type=int, default=96); ap.add_argument("--salt", default="r1")
    ap.add_argument("--limit", type=int, default=0, help="only the first N of the built items")
    ap.add_argument("--build-only", action="store_true")
    a = ap.parse_args()
    ps = build(a.model_dir, a.items, a.start, a.cap)
    if a.build_only:
        print(json.dumps({"items": len(ps), "prompt_len_min": min(len(p["ids"]) for p in ps),
                          "prompt_len_max": max(len(p["ids"]) for p in ps),
                          "prompt_tokens": sum(len(p["ids"]) for p in ps)}))
        return
    if a.limit:
        ps = ps[:a.limit]
    url = f"http://127.0.0.1:{a.port}/v1/completions"
    t_all = time.time()
    with open(a.out, "w") as f:
        for i, p in enumerate(ps):
            body = {"model": "qwen4-35b-a3b", "prompt": p["ids"], "max_tokens": a.gen, "temperature": 0.0,
                    "logprobs": 20, "return_token_ids": True, "cache_salt": a.salt}
            t0 = time.time()
            r = json.loads(urllib.request.urlopen(urllib.request.Request(
                url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=3600).read())
            c = r["choices"][0]
            lp = c["logprobs"]
            m = ANSWER.findall(c["text"])
            row = {"i": i, "id": p["id"], "length": p["length"], "prompt_len": len(p["ids"]), "s": time.time() - t0,
                   "token_ids": c.get("token_ids"), "text": c["text"], "token_logprobs": lp["token_logprobs"],
                   "top_logprobs": lp["top_logprobs"], "usage": r.get("usage"),
                   "pred": m[0].upper() if m else None, "answer": p["answer"]}
            row["correct"] = row["pred"] == p["answer"]
            f.write(json.dumps(row) + "\n"); f.flush()
    print(json.dumps({"out": a.out, "items": len(ps), "wall_s": round(time.time() - t_all, 1)}), flush=True)


if __name__ == "__main__":
    main()
