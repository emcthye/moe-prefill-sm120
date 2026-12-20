#!/usr/bin/env bash
# Download LongBench-v2 (THUDM, 503 long-context questions over real documents) into data/longbench-v2/ and check it
# against the copy the traces were made from. Usage: bench/trace/fetch_longbench.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
D=data/longbench-v2
SHA=15d61c22d92c96900b3c4948b6aeea218d3214b676a65df48e7b8555604c7fe2
mkdir -p "$D"
[ -f "$D/data.json" ] || curl -fL -o "$D/data.json" https://huggingface.co/datasets/THUDM/LongBench-v2/resolve/main/data.json
echo "$SHA  $D/data.json" | sha256sum -c -
