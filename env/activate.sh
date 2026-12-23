# Source this: . env/activate.sh   (after env/setup.sh has built .venv)
_R="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"
export MOE_ROOT="$_R"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.2}"
export PATH="${MOE_VENV:-$_R/.venv}/bin:$CUDA_HOME/bin:$PATH"  # MOE_VENV: another venv, see scripts/flashinfer_backends.sh
export TRITON_CACHE_DIR="$_R/.cache/triton"
export CUDA_DEVICE_ORDER=PCI_BUS_ID  # CUDA indices = nvidia-smi indices
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
unset _R
