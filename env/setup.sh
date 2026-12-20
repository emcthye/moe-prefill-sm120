#!/usr/bin/env bash
# Build .venv for the kernel bench: the pinned packages, vLLM at the commit the numbers come from (only its Triton
# fused_experts is used, as the vllm_triton baselines), and SonicMoE in its own folder (it pins other versions of
# QuACK and CuTe DSL; appended to sys.path only for the sonicmoe baseline, so the venv's own packages win).
# Needs: Python 3.14, CUDA Toolkit 13.2 (CUDA_HOME), driver >= 595. Usage: env/setup.sh
set -euo pipefail
cd "$(dirname "$0")/.."
VLLM_COMMIT=${VLLM_COMMIT:-f247de72b}
python3.14 -m venv .venv
. .venv/bin/activate
pip install -U pip
pip install -r env/requirements.txt
# vLLM from source at the measured commit, against the torch above (no build isolation, no dependency resolution)
pip install --no-build-isolation --no-deps "vllm @ git+https://github.com/vllm-project/vllm@$VLLM_COMMIT"
pip install --target .venv/sonic-target --no-deps sonic-moe==0.1.2.post1
echo "done: . env/activate.sh; export SONICMOE_PATH=$PWD/.venv/sonic-target for the sonicmoe baseline"
