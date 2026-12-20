#!/usr/bin/env bash
# Run one benchmark command on one GPU with its SM clock locked (same policy as microbench/run.sh) and telemetry
# sampled every 100 ms to out/bench/telemetry-<tag>.csv.
# Usage: bench/run.sh <gpu> <tag> <command ...>      e.g. bench/run.sh 0 baseline python bench/moe_bench.py
# Env:   SM_MHZ (default 2250: held steadily on this card; a 2430 lock wanders 2302-2430 MHz; "default" = no lock,
#        the driver's own boost policy, for the default-clock row)
set -euo pipefail
cd "$(dirname "$0")/.."
. env/activate.sh
GPU=$1; TAG=$2; shift 2
MHZ=${SM_MHZ:-2250}
mkdir -p out/bench
export CUDA_VISIBLE_DEVICES=$GPU   # CUDA_DEVICE_ORDER=PCI_BUS_ID (activate.sh) makes this match nvidia-smi -i
[ "$MHZ" = default ] || tools/clocks.sh lock "$GPU" "$MHZ" > /dev/null
nvidia-smi -i "$GPU" --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,clocks_event_reasons.active \
  --format=csv,nounits -lms 100 > "out/bench/telemetry-$TAG.csv" &
TELEM=$!
trap 'kill $TELEM 2>/dev/null || true; tools/clocks.sh reset "$GPU" > /dev/null' EXIT
"$@"
