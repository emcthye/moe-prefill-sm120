#!/usr/bin/env python3
"""Compare two greedy runs of bench/e2e/load.py (--mode greedy) item by item.

For each item: identical text or not, and if not, the character where the two completions first differ. Two
different correct kernels round differently, so greedy outputs can split after a near-tie between two tokens; the
stock-vs-triton pair (two vLLM kernels) gives the size of that effect for comparison with stock-vs-candidate.
Also prints both accuracies on the LongBench-v2 answers.

Usage: bench/e2e/compare.py A.jsonl B.jsonl
"""
import json
import sys


def load(p):
    rows = [json.loads(line) for line in open(p)]
    return {r["id"]: r for r in rows if "id" in r}, next(r["summary"] for r in rows if "summary" in r)


def main():
    (a, sa), (b, sb) = load(sys.argv[1]), load(sys.argv[2])
    common = sorted(set(a) & set(b))
    same, splits = 0, []
    for k in common:
        ta, tb = a[k]["text"], b[k]["text"]
        if ta == tb:
            same += 1
        else:
            i = next((j for j, (x, y) in enumerate(zip(ta, tb)) if x != y), min(len(ta), len(tb)))
            splits.append(i)
    agree = sum(a[k]["pred"] == b[k]["pred"] for k in common)
    print(json.dumps({"a": sa["label"], "b": sb["label"], "items": len(common), "identical_text": same,
                      "first_diff_char_median": sorted(splits)[len(splits) // 2] if splits else None,
                      "same_answer": agree, "accuracy_a": sa["accuracy"], "accuracy_b": sb["accuracy"]}))


if __name__ == "__main__":
    main()
