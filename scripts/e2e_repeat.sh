#!/usr/bin/env bash
# Whole-model comparison for the write-up: the stock, tuned-Triton and K14c arms, RUNS times each, arm order rotated
# every run (run 1: S T K, run 2: T K S, run 3: K S T) so slow drift is spread over all arms. Each arm run is the clean
# phase of bench/e2e/run_arm.sh (own fresh server; 61 users x 126K-token prompts x 4096 output tokens, then 5
# single-user runs). Summary with P50/P99 TTFT and TPOT: scripts/e2e_summary.py.
# Usage: scripts/e2e_repeat.sh <gpu> [runs=3] [port=8410] [prefix=final]
# Env:   MODEL_DIR (default ~/models/qwen4-35b-a3b)  KERNEL (kernels/cute_dsl/K14c_prefill_given_layout.py)
set -uo pipefail
cd "$(dirname "$0")/.."
GPU=$1; RUNS=${2:-3}; PORT=${3:-8410}; P=${4:-final}
export MODEL_DIR=${MODEL_DIR:-$HOME/models/qwen4-35b-a3b} PHASES=clean
K=${KERNEL:-kernels/cute_dsl/K14c_prefill_given_layout.py}
ARMS=(stock triton "cand-prefill:$K"); KN=$(basename "$K"); TAGS=(stock triton "$(echo "${KN%%_*}" | tr A-Z a-z)")
for run in $(seq "$RUNS"); do
  for j in 0 1 2; do
    i=$(( (run - 1 + j) % 3 ))
    label=$P-${TAGS[$i]}-r$run
    echo "$(date -u +%FT%TZ) start $label (${ARMS[$i]})"
    bench/e2e/run_arm.sh "${ARMS[$i]}" "$label" "$GPU" "$PORT" > "results/e2e/$label.run.log" 2>&1 \
      || echo "$(date -u +%FT%TZ) FAILED $label (see results/e2e/$label.run.log)"
    echo "$(date -u +%FT%TZ) done $label: $(tail -1 "results/e2e/$label/load61.jsonl" 2>/dev/null | cut -c1-200)"
  done
done
python3 scripts/e2e_summary.py --prefix "$P" | tee "results/e2e/$P-summary.md"
echo E2E_DONE
