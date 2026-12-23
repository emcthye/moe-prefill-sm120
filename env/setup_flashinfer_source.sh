#!/usr/bin/env bash
# Build .venv-flashinfer for scripts/flashinfer_backends.sh: a FlashInfer checkout, installed from source, with the pinned
# packages in env/requirements-flashinfer-source.txt. It is separate from .venv, which holds the FlashInfer 0.7.8 release.
# Needs: Python 3.14, CUDA Toolkit 13.2 (CUDA_HOME). Usage: env/setup_flashinfer_source.sh <flashinfer checkout>
set -euo pipefail
SRC=$(cd "$1" && pwd)
cd "$(dirname "$0")/.."
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.2}"
git -C "$SRC" submodule update --init --recursive 3rdparty/cutlass 3rdparty/cccl 3rdparty/spdlog
python3.14 -m venv .venv-flashinfer
. .venv-flashinfer/bin/activate
pip install -U pip
pip install -r env/requirements-flashinfer-source.txt
# BUILD_NVEP=0: the multi-GPU parts are not needed here
BUILD_NVEP=0 pip install --no-build-isolation -e "$SRC"
echo "done: scripts/flashinfer_backends.sh <gpu>"
