#!/usr/bin/env bash
# The prefill routing trace bench/check_prefill.py draws its windows from (298 MB, too large for git): vLLM
# --enable-return-routed-experts on 8 LongBench-v2 prompts of ~126K tokens, every prompt row x 40 layers.
# The 5 bench shapes do NOT need it (bench/op/qwen4_moe_prefill/routing.npz is in the repo).
# Usage: data/fetch_traces.sh        Env: RELEASE_URL (the GitHub release that carries the asset)
set -euo pipefail
cd "$(dirname "$0")"
: "${RELEASE_URL:?set RELEASE_URL to the release download folder, e.g. https://github.com/<owner>/moe-prefill-sm120/releases/download/v1.0}"
mkdir -p traces
F=qwen4-config-p-longbench-v2-prefill.npz
curl -fL -o "traces/$F" "$RELEASE_URL/$F"
sha256sum -c traces.sha256
