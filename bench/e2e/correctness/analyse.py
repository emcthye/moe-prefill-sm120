#!/usr/bin/env python3
"""Compare greedy runs pairwise: identical tokens, where they first split, first-token logprobs, answers, accuracy."""
import json, math, re, sys
from pathlib import Path

# The client's pattern missed "the correct answer is **(B)**"; score again from the saved text, first statement wins.
ANSWER = re.compile(r"correct answer is\W*\(?([ABCD])\b", re.I)

def rows(p):
    out = []
    for r in map(json.loads, open(p)):
        m = ANSWER.search(r["text"])
        r["pred"] = m.group(1).upper() if m else None
        r["correct"] = r["pred"] == r["answer"]
        out.append(r)
    return out

def load(p):
    return {r["id"]: r for r in rows(p)}

def first_split(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))

def first_tok_lp(r):
    return r["top_logprobs"][0] if r["top_logprobs"] else {}

def pair(pa, pb, name):
    A, B = load(pa), load(pb)
    ks = [k for k in A if k in B]
    same = [A[k]["token_ids"] == B[k]["token_ids"] for k in ks]
    splits = [first_split(A[k]["token_ids"], B[k]["token_ids"]) for k in ks]
    splits = [s for s in splits if s is not None]
    first_same = sum(A[k]["token_ids"][:1] == B[k]["token_ids"][:1] for k in ks)
    dlp = []
    for k in ks:
        la, lb = first_tok_lp(A[k]), first_tok_lp(B[k])
        dlp += [abs(la[t] - lb[t]) for t in la if t in lb and la[t] > -10]
    agree = sum(A[k]["pred"] == B[k]["pred"] for k in ks)
    flips_ab = sum(A[k]["correct"] and not B[k]["correct"] for k in ks)
    flips_ba = sum(B[k]["correct"] and not A[k]["correct"] for k in ks)
    dlp.sort()
    return {"pair": name, "items": len(ks), "identical_tokens": sum(same), "first_token_same": first_same,
            "split_token_median": sorted(splits)[len(splits) // 2] if splits else None,
            "first_token_top20_abs_dlogprob_median": round(dlp[len(dlp) // 2], 5) if dlp else None,
            "first_token_top20_abs_dlogprob_max": round(dlp[-1], 5) if dlp else None,
            "same_answer": agree, "only_a_correct": flips_ab, "only_b_correct": flips_ba}

def acc(p):
    rs = rows(p); n = len(rs); c = sum(r["correct"] for r in rs)
    q = c / n
    return {"run": Path(p).parent.name + "/" + Path(p).name, "items": n, "correct": c, "accuracy": round(q, 4),
            "ci95": round(1.96 * math.sqrt(q * (1 - q) / n), 4), "no_answer": sum(r["pred"] is None for r in rs)}

if __name__ == "__main__":
    d = Path(sys.argv[1])
    for arm in ["K14a", "triton", "stock"]:
        print(json.dumps(acc(d / arm / "r1.jsonl")))
    for a, b in [("K14a", "triton"), ("stock", "triton"), ("K14a", "stock")]:
        print(json.dumps(pair(d / a / "r1.jsonl", d / b / "r1.jsonl", f"{a} vs {b}")))
    for arm in ["K14a", "triton", "stock"]:
        print(json.dumps(pair(d / arm / "r1.jsonl", d / arm / "r2.jsonl", f"{arm} r1 vs r2 (same server)")))
