#!/usr/bin/env bash
# Start vLLM in "config P": the single-card Qwen4-35B-A3B setup that holds 61.2 users at 128K context at native
# precision (BF16 weights and KV). Every config P setting below is fixed; extra vLLM flags can be appended.
#   one GPU (TP1), BF16 KV, gpu-memory-utilization 0.97, 64 sequences, prefill chunk 8192, CUDA graphs up to 64,
#   HiSparse attention with its pool in host RAM (160 GiB) and a 2051-row hot buffer, prefix caching on.
# Host RAM needed: about 160 GiB pool + 72 GiB n-gram table and shared memory, plus headroom.
#
# Usage: bench/e2e/serve_config.sh [gpu=0] [port=8410] [extra vllm args ...]
# Env:   MODEL_DIR (required) Qwen4-35B-A3B checkpoint; VLLM_IMAGE; NAME (container name);
#        DOCKER_ARGS (extra docker run arguments, e.g. mounts and -e settings for bench/e2e/serve.sh)
# Waits until /health answers, then prints the container name.
set -euo pipefail
GPU=${1:-0}; PORT=${2:-8410}
shift $(( $# > 2 ? 2 : $# ))
MODEL_DIR=${MODEL_DIR:?set MODEL_DIR to the Qwen4-35B-A3B checkpoint directory}
IMAGE=${VLLM_IMAGE:-vllm/vllm-openai:qwen4-x86_64-cu132}
NAME=${NAME:-moe-config-p}

docker run -d --rm --init --name "$NAME" --gpus "\"device=$GPU\"" --ipc=host --shm-size 32g \
  -p "127.0.0.1:$PORT:8000" -v "$MODEL_DIR:/model:ro" \
  -e HF_HUB_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 -e DO_NOT_TRACK=1 ${DOCKER_ARGS:-} \
  "$IMAGE" /model --served-model-name qwen4-35b-a3b --trust-remote-code --host 0.0.0.0 --port 8000 \
  --tensor-parallel-size 1 --max-model-len 131072 --enable-prefix-caching \
  --kv-cache-dtype bfloat16 --gpu-memory-utilization 0.97 \
  --max-num-seqs 64 --max-num-batched-tokens 8192 --max-cudagraph-capture-size 64 \
  --attention-config '{"hisparse_config":{"device_buffer_size":2051}}' \
  --kv-transfer-config '{"kv_connector":"HiSparseConnector","kv_role":"kv_both","kv_connector_extra_config":{"host_pool_gib":160}}' \
  "$@" > /dev/null

for _ in $(seq 1 180); do   # up to 30 min: weights load, compile, CUDA-graph capture, pinning the host pool
  if curl -sf "127.0.0.1:$PORT/health" > /dev/null; then echo "$NAME"; exit 0; fi
  if ! docker inspect "$NAME" > /dev/null 2>&1; then echo "error: $NAME exited during start-up" >&2; exit 1; fi
  sleep 10
done
echo "error: $NAME not healthy after 30 min (docker logs $NAME)" >&2
exit 1
