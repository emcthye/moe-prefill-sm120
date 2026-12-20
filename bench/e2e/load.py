#!/usr/bin/env python3
"""Whole-model measurement against a running config P server (bench/e2e/serve_config.sh, or bench/e2e/serve.sh).

Two modes, both with real LongBench-v2 prompts built exactly as in the routing trace (bench/trace/collect_routing.py):

  load    (default) U users arrive at once, each with a ~P-token prompt, and decode G tokens with the model's
          default sampling, a fixed seed per user and ignore_eos, streamed. This is the config P capacity shape
          (61 users x 126K) and, with --users 1, the single-user latency case.
          Per user: TTFT (request sent -> first token) and decode rate ((tokens - 1) / (last token - first token)).
          Whole run: output tokens / wall time, and the STEADY decode throughput = tokens produced by all users in the
          window when every user is decoding (from the last user's first token to the first user's last token)
          divided by that window, counted from each token's own arrival time (decode runs far slower while other
          users' prompts are still being prefilled, so spreading a user's tokens evenly over first..last token
          under-counts this window). The steady number is the one that maps to the n = U MoE kernel shape.
  greedy  temperature 0, stop at EOS (max --gen tokens), one request per item, --concurrency at a time. Saves every
          completion text so two server builds can be compared token for token (bench/e2e/compare.py), and scores
          the LongBench-v2 answer ("The correct answer is (X)") for the accuracy check.

  --profile-seconds S (load mode): once every user has its first token (all users decoding), POST /start_profile,
          wait S seconds, POST /stop_profile. Needs a server started with vLLM's torch profiler
          (bench/e2e/serve.sh with PROFILE_DIR set); bench/e2e/moe_share.py reads the trace.
  --profile-after-first K: start the profiler once K users (not all) have their first token instead, i.e. in the
          middle of the prefill phase, where chunked prefills of the remaining users run mixed with K decoding users.

Usage: bench/e2e/load.py MODEL_DIR --label <arm> --out results/e2e/<file>.jsonl [--port 8410]
                         [--users 61] [--prompt 126000] [--gen 1024] [--mode load|greedy] [--concurrency 16]
                         [--profile-seconds 0] [--profile-after-first K]
Prompts are cached in data/e2e/ (tokenising 61 x 126K-token documents takes minutes).
Output: one JSON line per user/item, then one summary line {"summary": ...}.
"""
import argparse
import json
import re
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench" / "trace"))
import collect_routing as cr  # noqa: E402  (same prompt builder as the trace)

FIRST = set()  # users that have received their first token
ANSWER = re.compile(r"correct answer is \(?([ABCD])\)?", re.I)


def prompts(model_dir, n, target):
    cache = ROOT / "data" / "e2e" / f"prompts-{n}x{target}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    ps = cr.build_prompts(tok, n, target)
    items = {it["_id"]: it for it in json.loads(cr.DATA.read_text())}
    for p in ps:
        p["answer"] = items[p["id"]]["answer"]
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(ps))
    return ps


def post(url):
    urllib.request.urlopen(urllib.request.Request(url, data=b"", method="POST"), timeout=600).read()


def stream(base, body, user=None):
    """POST a streaming completion; return (t_sent, [arrival time of each token], text)."""
    body = dict(body, stream=True, stream_options={"include_usage": True})
    req = urllib.request.Request(base + "/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    times, text, usage = [], [], None
    with urllib.request.urlopen(req, timeout=7200) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            ev = json.loads(line[6:])
            if ev.get("usage"):
                usage = ev["usage"]
            for c in ev.get("choices", []):
                if c.get("text"):
                    now = time.time()
                    n_tok = len(c.get("token_ids") or []) or 1
                    times.extend([now] * n_tok)
                    FIRST.add(user)
                    text.append(c["text"])
    return t0, times, "".join(text), usage


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=8410)
    ap.add_argument("--users", type=int, default=61)
    ap.add_argument("--prompt", type=int, default=126000)
    ap.add_argument("--gen", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--mode", choices=["load", "greedy"], default="load")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--profile-seconds", type=float, default=0.0)
    ap.add_argument("--profile-after-first", type=int, default=0)
    ap.add_argument("--offset", type=int, default=0,
                    help="use prompts [offset, offset + users) of the same ordered set (repeat single-user runs on "
                         "different, cold prompts: prefix caching would serve a repeated prompt)")
    a = ap.parse_args()
    base = f"http://127.0.0.1:{a.port}"
    ps = prompts(a.model_dir, a.users + a.offset, a.prompt)[a.offset:]

    # warm-up: one short request so first-use costs do not land in user 0's TTFT
    urllib.request.urlopen(urllib.request.Request(base + "/v1/completions", data=json.dumps(
        {"model": "qwen4-35b-a3b", "prompt": "Hello", "max_tokens": 8}).encode(),
        headers={"Content-Type": "application/json"}), timeout=600).read()

    def one(i):
        p = ps[i]
        body = {"model": "qwen4-35b-a3b", "prompt": p["ids"], "max_tokens": a.gen, "return_token_ids": True}
        if a.mode == "load":
            body.update(ignore_eos=True, seed=a.seed + i)
        else:
            body.update(temperature=0.0)
        t0, times, text, usage = stream(base, body, i)
        row = {"label": a.label, "mode": a.mode, "user": i, "id": p["id"], "prompt_len": len(p["ids"]),
               "tokens": len(times), "t_sent": t0, "t_first": times[0] if times else None,
               "t_last": times[-1] if times else None, "ttft_s": (times[0] - t0) if times else None,
               "decode_tok_s": ((len(times) - 1) / (times[-1] - times[0])) if len(times) > 1 else None,
               "usage": usage, "_times": times}
        if a.mode == "greedy":
            m = ANSWER.findall(text)
            row.update(text=text, pred=m[-1].upper() if m else None, answer=p["answer"],
                       correct=bool(m) and m[-1].upper() == p["answer"])
        return row

    prof = {}

    def profiler():
        while len(FIRST) < (a.profile_after_first or len(ps)):
            time.sleep(0.2)
        prof["start"] = time.time()
        post(base + "/start_profile")
        time.sleep(a.profile_seconds)
        post(base + "/stop_profile")
        prof["stop"] = time.time()

    if a.profile_seconds > 0 and a.mode == "load":
        threading.Thread(target=profiler, daemon=True).start()
    start = time.time()
    workers = len(ps) if a.mode == "load" else a.concurrency
    with ThreadPoolExecutor(workers) as ex:
        rows = list(ex.map(one, range(len(ps))))
    wall = time.time() - start

    if a.mode == "load":
        w0, w1 = max(r["t_first"] for r in rows), min(r["t_last"] for r in rows)
        for r in rows:  # tokens that arrived inside the all-decoding window
            r["tokens_in_steady_window"] = sum(w0 <= t <= w1 for t in r["_times"]) if w1 > w0 else 0
    for r in rows:
        del r["_times"]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
        tot = sum(r["tokens"] for r in rows)
        s = {"label": a.label, "mode": a.mode, "users": len(rows), "offset": a.offset, "prompt_target": a.prompt,
             "gen": a.gen,
             "wall_s": wall, "output_tok_s": tot / wall,
             "ttft_s_median": sorted(r["ttft_s"] for r in rows)[len(rows) // 2],
             "ttft_s_max": max(r["ttft_s"] for r in rows),
             "decode_tok_s_per_user_median": sorted(r["decode_tok_s"] for r in rows)[len(rows) // 2]}
        if prof:
            s.update(profile_window=[prof["start"], prof.get("stop")])
        if a.mode == "load":
            if w1 > w0:
                in_win = sum(r["tokens_in_steady_window"] for r in rows)
                s.update(steady_window_s=w1 - w0, steady_decode_tok_s=in_win / (w1 - w0))
        else:
            s.update(accuracy=sum(r["correct"] for r in rows) / len(rows),
                     no_answer=sum(r["pred"] is None for r in rows))
        f.write(json.dumps({"summary": s}) + "\n")
    print(json.dumps(s), flush=True)


if __name__ == "__main__":
    main()
