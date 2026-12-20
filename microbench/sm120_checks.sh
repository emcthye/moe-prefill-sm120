#!/usr/bin/env bash
# sm_120 capability checks for the prefill MoE kernel, each built for sm_120a and run on one GPU:
#   tma_gather4_check  TMA row gather (cp.async.bulk.tensor .tile::gather4): runs, and the right rows land?
#   cache_hint_check   L2::evict_first policy on cp.async (with and without src-size), ld.global, cp.async.bulk
# Each cache-hint form runs in its own process (a faulting launch would kill the context).
# Usage: microbench/sm120_checks.sh [gpu=0]      Output: out/microbench/sm120-checks.jsonl
set -uo pipefail
cd "$(dirname "$0")/.."
. env/activate.sh > /dev/null
mkdir -p build/microbench out/microbench
export CUDA_VISIBLE_DEVICES=${1:-0}
for c in tma_gather4_check cache_hint_check; do
  nvcc -O3 -std=c++17 -arch=sm_120a -o "build/microbench/$c" "microbench/$c.cu" -lcuda || exit 1
done
{
  build/microbench/tma_gather4_check
  for f in cpasync_nohint cpasync cpasync_srcsize ldg bulk; do build/microbench/cache_hint_check "$f"; done
} | tee out/microbench/sm120-checks.jsonl
