#!/usr/bin/env bash
# DRAM / SM timeline of one MoE call at 200 kHz GPU-metrics sampling.
# usage: scripts/dram_timeline.sh <kernel.py> <shape-id> <tag>   Env: GPU (0); clock locked 2250 MHz
set -euo pipefail
. env/activate.sh
K=$1; S=$2; T=$3; mkdir -p out/tl
cd "$(dirname "$0")/.."; G=${GPU:-0}
export CUDA_VISIBLE_DEVICES=$G
tools/clocks.sh lock $G 2250 >/dev/null
trap "tools/clocks.sh reset $G >/dev/null" EXIT
sudo --preserve-env=PATH,CUDA_HOME,CUDA_DEVICE_ORDER,CUDA_VISIBLE_DEVICES,TRITON_CACHE_DIR,MOE_ROOT,HOME \
  /usr/local/cuda/bin/nsys profile -f true -o out/tl/$T --trace=cuda,nvtx --gpu-metrics-devices=$G \
  --gpu-metrics-set=gb20x --gpu-metrics-frequency=200000 python scripts/tl_target.py file:$K $S ${N:-2000} > out/tl/$T.log 2>&1
sudo chown -R "$(id -u):$(id -g)" out/tl
/usr/local/cuda/bin/nsys export --type sqlite -f true -o out/tl/$T.sqlite out/tl/$T.nsys-rep >/dev/null
