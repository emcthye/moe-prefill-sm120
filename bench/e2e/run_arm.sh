#!/usr/bin/env bash
# Whole-model measurement of one arm (bench/e2e/serve.sh). Each phase gets its OWN fresh server start, so no memory,
# cache or KV-residency state carries from one phase into the next (on one shared start the triton arm ran out of
# GPU memory in the attention prefill staging at the start of a second 61-user wave; the stock arm did not):
#   clean  1. 61 users x 126K-token prompts x 4096 tokens -> TTFT (cold cache), output tok/s, steady decode tok/s
#          2. 1 user x 126K x 1024, 5 runs on prompts 1-5 -> single-user TTFT and decode tok/s, median + range.
#             Single-user decode is noisy (85-144 tok/s across prompts in one session; 122-137 for one prompt
#             across two starts), so arms are compared on the same prompts, run back to back with the host
#             otherwise idle (no other GPU job); the 61-user steady number (reproducible within 1%)
#             is the primary result.
#   prof   3. 61 users x 4096, vLLM torch profiler (CUDA only) for 2 s once every user is decoding -> MoE share at 61
#             (4096, not 1024: with 1024 the first users finish before the last prefill, so the batch would be < 61)
#          4. 1 user (prompt 0), profiled for 2 s -> MoE share at 1
# The clean phase comes first and runs without the profiler, so no profiler overhead touches the reported numbers.
# 4096 tokens per user: the 61 prefills take ~6 min, during which the first users already decode ~1700 tokens.
# Output: results/e2e/<label>/{load61,load1-r1..5,load61-prof,load1-prof}.jsonl, share61.txt, share1.txt,
#         server-<phase>.log; raw traces in out/e2e/prof-<label>/
# Usage: bench/e2e/run_arm.sh <arm> <label> [gpu=1] [port=8410]   (one server per GPU: arms on two GPUs can run at once)
# Env: MODEL_DIR (required); PHASES="clean prof" (default both; e.g. PHASES=prof re-runs only the profiled phase)
set -euo pipefail
cd "$(dirname "$0")/../.."
ARM=$1; LABEL=$2; GPU=${3:-1}; PORT=${4:-8410}
OUT=results/e2e/$LABEL; PROF=out/e2e/prof-$LABEL
PHASES=${PHASES:-clean prof}
mkdir -p "$OUT" "$PROF"
export NAME=moe-e2e-g$GPU
. env/activate.sh
L="python bench/e2e/load.py $MODEL_DIR --port $PORT --label $LABEL --prompt 126000"

start() {  # fresh server for one phase; its log is saved and the container stopped when the phase ends
  PHASE=$1
  while docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; do sleep 5; done
  bench/e2e/serve.sh "$ARM" "$GPU" "$PORT"
  trap 'docker logs $NAME > "$OUT/server-$PHASE.log" 2>&1; docker stop -t 60 $NAME > /dev/null || true' EXIT
}
stop() { docker logs "$NAME" > "$OUT/server-$PHASE.log" 2>&1; docker stop -t 60 "$NAME" > /dev/null || true; trap - EXIT; }
share() {  # newest trace written since the marker -> MoE share
  local t; t=$(find "$PROF" -name '*.json*' -newer "$1" | sort | tail -1)
  python bench/e2e/moe_share.py "$t" | tee "$2"
}

if [[ $PHASES == *clean* ]]; then
  start clean
  $L --users 61 --gen 4096 --out "$OUT/load61.jsonl" | tail -1
  for r in 1 2 3 4 5; do  # single-user runs on prompts 1-5; check each ttft_s is cold (seconds, not ~0.3 s)
    $L --users 1 --offset $r --gen 1024 --out "$OUT/load1-r$r.jsonl" | tail -1
  done
  stop
fi
if [[ $PHASES == *prof* ]]; then
  rm -rf "$PROF"; mkdir -p "$PROF"  # old traces go only when new ones are taken
  PROFILE_DIR=$PROF start prof
  touch "$PROF/.m1"; $L --users 61 --gen 4096 --profile-seconds 2 --out "$OUT/load61-prof.jsonl" | tail -1
  sleep 30; share "$PROF/.m1" "$OUT/share61.txt" | tail -11
  touch "$PROF/.m2"; $L --users 1 --gen 1024 --profile-seconds 2 --out "$OUT/load1-prof.jsonl" | tail -1
  sleep 30; share "$PROF/.m2" "$OUT/share1.txt" | tail -11
  stop
fi
