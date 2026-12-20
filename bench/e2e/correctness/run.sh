#!/usr/bin/env bash
# Server correctness run, three arms one after another on GPU 1 (config P, one fresh server each):
#   K14a (weights as passed) on prefill-size MoE calls + input dump of 4 layers, tuned Triton, stock.
# Per arm: r1 = 200 LongBench-v2 items greedy (salt r1); r2 = the first 40 again with a new salt (same-server repeat).
# Then the FP32 check on the dumped inputs and the pairwise analysis.
set -uo pipefail
cd "$(dirname "$0")/../../.."
. env/activate.sh
export MODEL_DIR=${MODEL_DIR:?set MODEL_DIR to the Qwen4-35B-A3B checkpoint} NAME=moe-e2e
S=bench/e2e/correctness; C=${OUT:-out/correct}; R=$PWD; GPU=${GPU:-1}; PORT=${PORT:-8410}
mkdir -p $C
CL="python $S/client.py $MODEL_DIR --port $PORT --items 200 --cap 48000 --gen 96"
$CL --out /dev/null --build-only
python $S/dump_patch.py bench/e2e/plugin $C/dump_plugin
mkdir -p $C/dump && rm -f $C/dump/*.pt

arm() {  # arm <label> <extra vllm args...>   (DOCKER_ARGS set by the caller)
  L=$1; shift; mkdir -p $C/$L
  while docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; do sleep 5; done
  echo "$(date +%T) start $L"
  if bench/e2e/serve_config.sh "$GPU" "$PORT" "$@"; then
    echo "$(date +%T) serving $L"
    $CL --out $C/$L/r1.jsonl --salt r1
    $CL --out $C/$L/r2.jsonl --salt r2 --limit 40
  else
    echo "$(date +%T) $L failed to start"
  fi
  docker logs $NAME > $C/$L/server.log 2>&1; docker stop -t 60 $NAME > /dev/null
  echo "$(date +%T) done $L"
}

DOCKER_ARGS="-v $R/bench/configs:/moe/configs:ro -e VLLM_TUNED_CONFIG_FOLDER=/moe/configs
  -v $R/$C/dump_plugin:/moe/plugin:ro -e PYTHONPATH=/moe/plugin
  -v $R/kernels/cute_dsl/K14a_prefill_given_layout.py:/moe/kernel.py:ro -e MOE_CANDIDATE=/moe/kernel.py
  -e MOE_CANDIDATE_MIN_N=65 -e MOE_CANDIDATE_MAX_N=8192
  -v $R/$C/dump:/moe/dump -e MOE_DUMP_DIR=/moe/dump" arm K14a --moe-backend triton
DOCKER_ARGS="-v $R/bench/configs:/moe/configs:ro -e VLLM_TUNED_CONFIG_FOLDER=/moe/configs" arm triton --moe-backend triton
DOCKER_ARGS="" arm stock

echo "$(date +%T) fp32 check"
CUDA_VISIBLE_DEVICES=$GPU python $S/fp32_check.py $C/dump kernels/cute_dsl/K14a_prefill_skip_padding_rows.py \
  kernels/cute_dsl/K14a_prefill_given_layout.py > $C/fp32.jsonl 2> $C/fp32.err
python $S/analyse.py $C > $C/analysis.jsonl
echo "$(date +%T) ALL DONE"
