#!/usr/bin/env bash
# Start the serving config (bench/e2e/serve_config.sh, every setting unchanged) in one of four arms:
#   stock              exactly the serving config: vLLM picks FlashInferExperts (flashinfer cutlass_fused_moe) for the MoE
#   triton             + --moe-backend triton with this card's tuned tiles (bench/configs)
#   cand:<kernel.py>   the triton arm + bench/e2e/plugin: decode MoE calls with n <= 64 run the kernel file,
#                      everything larger (prefill chunks) stays on the tuned Triton path of the triton arm
#   cand-prefill:<kernel.py>  the same, but prefill-size MoE calls (65 <= n <= 8192) run the kernel file and decode
#                      batches (n <= 64) stay on the tuned Triton path
# The plugin logs which route every batch size took ("moe_candidate" lines in docker logs).
# PROFILE_DIR=<dir>: also start vLLM's torch profiler (CUDA activities only) writing to <dir>; a profile is only
#   recorded between POST /start_profile and /stop_profile (bench/e2e/load.py --profile-seconds).
# Usage: bench/e2e/serve.sh <arm> [gpu=1] [port=8410]      Env: MODEL_DIR (required), NAME, PROFILE_DIR, VLLM_IMAGE
set -euo pipefail
cd "$(dirname "$0")/../.."
ARM=$1; GPU=${2:-1}; PORT=${3:-8410}
R=$PWD
export NAME=${NAME:-moe-e2e}
case "$ARM" in
  stock)  export DOCKER_ARGS=""; EXTRA=() ;;
  triton) export DOCKER_ARGS="-v $R/bench/configs:/moe/configs:ro -e VLLM_TUNED_CONFIG_FOLDER=/moe/configs"
          EXTRA=(--moe-backend triton) ;;
  cand:*|cand-prefill:*)
          K=$(realpath "${ARM#*:}")
          RANGE="-e MOE_CANDIDATE_MIN_N=1 -e MOE_CANDIDATE_MAX_N=64"
          [ "${ARM%%:*}" = cand-prefill ] && RANGE="-e MOE_CANDIDATE_MIN_N=65 -e MOE_CANDIDATE_MAX_N=8192"
          export DOCKER_ARGS="-v $R/bench/configs:/moe/configs:ro -e VLLM_TUNED_CONFIG_FOLDER=/moe/configs
            -v $R/bench/e2e/plugin:/moe/plugin:ro -e PYTHONPATH=/moe/plugin
            -v $K:/moe/kernel.py:ro -e MOE_CANDIDATE=/moe/kernel.py $RANGE"
          EXTRA=(--moe-backend triton) ;;
  *) echo "arm must be stock, triton, cand:<kernel.py> or cand-prefill:<kernel.py>" >&2; exit 2 ;;
esac
if [ -n "${PROFILE_DIR:-}" ]; then
  mkdir -p "$PROFILE_DIR"
  export DOCKER_ARGS="$DOCKER_ARGS -v $(realpath "$PROFILE_DIR"):/moe/prof"
  EXTRA+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"/moe/prof","torch_profiler_activities":["CUDA"]}')
fi
bench/e2e/serve_config.sh "$GPU" "$PORT" "${EXTRA[@]+"${EXTRA[@]}"}"
