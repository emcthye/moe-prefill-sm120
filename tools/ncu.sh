#!/usr/bin/env bash
# Run Nsight Compute as root (the driver has RmProfilingAdminOnly=1), keeping the project env.
# Usage: tools/ncu.sh -o profiles/<name> [ncu args] -- python bench/run.py ...
# Reports land owned by you, not root.
set -euo pipefail
. "$(dirname "$0")/../env/activate.sh"
sudo --preserve-env=PATH,CUDA_HOME,CUDA_DEVICE_ORDER,CUDA_VISIBLE_DEVICES,TRITON_CACHE_DIR,MOE_ROOT,HOME \
  "$CUDA_HOME/bin/ncu" "$@"
sudo chown -R "$(id -u):$(id -g)" "$MOE_ROOT/profiles" "$MOE_ROOT/.cache" 2>/dev/null || true
