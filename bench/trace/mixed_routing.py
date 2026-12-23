#!/usr/bin/env python3
"""Record Qwen4-35B-A3B's routing on many kinds of prompts, and build the mixed prefill batches from it.

The batches in bench/op/qwen4_moe_prefill/routing.npz come from 8 long documents, one document per batch. This script
checks how far that carries over: it records 80 other documents (4 from each LongBench-v2 category) and 300 GSM8K
questions, and builds batches that mix prompts.

capture  runs the prompts through vLLM and keeps the expert ids of every prompt token at every layer:
         ids uint8 [tokens, layers, 8], lens (tokens per prompt), tag (category per prompt)  -> data/traces/mixed-routing.npz
         A document is cut to its first 7,616 tokens; a GSM8K question is one chat message without worked examples.
select   prints how uneven each kind of prompt is, and writes the batches:
         bench/op/qwen4_moe_prefill/routing-mixed.npz   topk_ids int32 [T, 8], key "<sample>_<T>", T = 2048 and 7616
           math       GSM8K questions back to back
           mixed      256-token pieces of different documents
           mixedeven  the same, among the most even: the 5th percentile of the busiest expert's share
           even       synthetic, every expert equally likely
         math and mixed are the median candidate by the busiest expert's share. Candidates: 12 batches x every layer.

Usage: bench/trace/mixed_routing.py capture MODEL_DIR GSM8K_TEST_JSONL     (GPU, vLLM, bench/trace/fetch_longbench.sh)
       bench/trace/mixed_routing.py select                                (CPU, numpy)
GSM8K_TEST_JSONL is test.jsonl from https://github.com/openai/grade-school-math
"""
import collections
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "traces" / "mixed-routing.npz"
OUT = ROOT / "bench" / "op" / "qwen4_moe_prefill" / "routing-mixed.npz"
FIRST = ROOT / "data" / "traces" / "qwen4-config-p-longbench-v2-prefill.json"  # the 8 documents recorded before
DOC, PIECE, E, K = 7616, 256, 256, 8


def capture(model, gsm8k):
    from vllm import LLM, SamplingParams
    llm = LLM(model, trust_remote_code=True, max_model_len=32768, max_num_seqs=64, max_num_batched_tokens=8192, seed=0,
              enable_prefix_caching=True, enable_return_routed_experts=True, language_model_only=True)
    tok = llm.get_tokenizer()

    def chat(s):
        return list(tok.apply_chat_template([{"role": "user", "content": s}], add_generation_prompt=True,
                                            tokenize=True, return_dict=False))

    seen = {u["id"] for u in json.loads(FIRST.read_text())["per_user"]}
    taken, prompts, tag = collections.Counter(), [], []
    for d in json.loads((ROOT / "data" / "longbench-v2" / "data.json").read_text()):
        name = f"{d['domain']} / {d['sub_domain']}"
        if d["_id"] in seen or taken[name] >= 4:
            continue
        ids = chat("Please read the following text and answer the question below.\n\n<text>\n" + d["context"][:60000]
                   + "\n</text>\n\n" + d["question"])
        if len(ids) >= DOC:
            taken[name] += 1
            prompts.append(ids[:DOC])
            tag.append(name)
    for line in Path(gsm8k).read_text().splitlines()[:300]:
        prompts.append(chat(json.loads(line)["question"]))
        tag.append("GSM8K")
    out = llm.generate([{"prompt_token_ids": p} for p in prompts], SamplingParams(max_tokens=1, temperature=0))
    rows = [o.outputs[0].routed_experts[:len(p)].astype(np.uint8) for o, p in zip(out, prompts)]
    assert all(len(r) == len(p) for r, p in zip(rows, prompts))
    RAW.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(RAW, ids=np.concatenate(rows), lens=np.array([len(r) for r in rows]), tag=np.array(tag))
    print(f"wrote {RAW}: {len(rows)} prompts, {sum(map(len, rows))} tokens")


def spread(batch):
    """[layers, 2]: the busiest expert's share of the tokens (%) and the experts reached."""
    return np.array([(100 * np.bincount(b.ravel(), minlength=E).max() / len(b), np.unique(b).size)
                     for b in batch.transpose(1, 0, 2)])


def show(name, s):
    s = np.asarray(s).reshape(-1, 2)
    q = np.percentile(s[:, 0], [0, 10, 50, 90, 100])
    print(f"| {name} | {len(s):,} | " + " | ".join(f"{v:.0f}%" for v in q) + f" | {np.median(s[:, 1]):.0f} |")


def select():
    z = np.load(RAW)
    ids, lens, tag = z["ids"], z["lens"], z["tag"]
    end = np.cumsum(lens)
    prompts = [ids[e - n:e] for e, n in zip(end, lens)]
    docs, math = np.flatnonzero(tag != "GSM8K"), np.flatnonzero(tag == "GSM8K")
    print("Share of a batch's tokens that the busiest expert receives; one row of the count is one batch at one layer.\n")
    print("| Batch | Count | Lowest | 10th pct. | Median | 90th pct. | Highest | Experts reached (median) |")
    print("|---" * 8 + "|")
    per_doc = {i: spread(prompts[i]) for i in docs}
    show("One document, 7,616 tokens, all categories", list(per_doc.values()))
    for t in sorted(set(tag[docs])):
        show(t, [per_doc[i] for i in docs if tag[i] == t])

    rng, arrays, chosen = np.random.default_rng(0), {}, []

    def pack(pool, total, piece):
        parts, n = [], 0
        while n < total:
            p = prompts[rng.choice(pool)]
            if piece:
                s = rng.integers(0, len(p) - piece + 1)
                p = p[s:s + piece]
            parts.append(p[:total - n])
            n += len(parts[-1])
        return np.concatenate(parts)

    for total in (2048, 7616):
        for name, pool, piece in (("math", math, None), ("mixed", docs, PIECE)):
            batches = [pack(pool, total, piece) for _ in range(12)]
            s = np.array([spread(b) for b in batches])
            show(f"{'GSM8K questions' if name == 'math' else '256-token pieces of documents'}, {total:,} tokens", s)
            order = np.argsort(s[..., 0], axis=None, kind="stable")
            for key, at in ((name, 50),) + (((name + "even", 5),) if name == "mixed" else ()):
                b, layer = np.unravel_index(order[len(order) * at // 100], s.shape[:2])
                arrays[f"{key}_{total}"] = batches[b][:, layer].astype(np.int32)
                chosen.append((f"{key}_{total}", int(layer), s[b, layer, 0]))
        arrays[f"even_{total}"] = np.argsort(rng.random((total, E)), axis=1)[:, :K].astype(np.int32)
    np.savez_compressed(OUT, **arrays)
    print("\nBatches kept (layer, busiest expert's share): "
          + ", ".join(f"{k} (layer {la}, {v:.0f}%)" for k, la, v in chosen))


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "capture":
        capture(*sys.argv[2:])
    elif sys.argv[1:] == ["select"]:
        select()
    else:
        sys.exit(__doc__)
