#!/usr/bin/env bash
# Build and run every microbenchmark on one GPU with its SM clock locked; telemetry sampled every 100 ms.
# Usage: microbench/run.sh [gpu=0] [sm_mhz=2250] [bench ...]
# Output: out/microbench/<bench>.jsonl, telemetry-<benches>.csv, run.json, sass/<bench>.sass
set -euo pipefail
cd "$(dirname "$0")/.."
. env/activate.sh
GPU=${1:-0}
MHZ=${2:-2250}   # held steadily on this card; a 2430 lock wanders 2302-2430 MHz. Kernels record the measured clock.
shift $(( $# > 2 ? 2 : $# ))
BENCHES=${*:-"dram latency l2 smem mma async launch"}
OUT=out/microbench
mkdir -p "$OUT/sass"

make -C microbench -s
for b in $BENCHES; do
  cuobjdump -sass "build/microbench/$b" > "$OUT/sass/$b.sass"
  if cuobjdump -elf "build/microbench/$b" | grep -qiE "syscall"; then
    echo "error: $b contains a driver syscall (check bulk-copy destinations)" >&2; exit 1
  fi
done

export CUDA_VISIBLE_DEVICES=$GPU   # CUDA_DEVICE_ORDER=PCI_BUS_ID (activate.sh) makes this match nvidia-smi -i
tools/clocks.sh lock "$GPU" "$MHZ" >/dev/null
trap 'kill $TELEM 2>/dev/null || true; tools/clocks.sh reset "$GPU" >/dev/null' EXIT
TAG=$(echo $BENCHES | tr " " "-")
nvidia-smi -i "$GPU" --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,clocks_event_reasons.active \
  --format=csv,nounits -lms 100 > "$OUT/telemetry-$TAG.csv" &
TELEM=$!

{
  printf '{"gpu":%s,"sm_lock_mhz":%s,"started":"%s","nvcc":"%s","driver":"%s"}\n' "$GPU" "$MHZ" \
    "$(date -u +%FT%TZ)" "$(nvcc --version | tail -2 | head -1 | sed 's/.*release //')" \
    "$(nvidia-smi -i "$GPU" --query-gpu=driver_version --format=csv,noheader)"
} > "$OUT/run.json"

for b in $BENCHES; do
  echo "running $b"
  start=$(date +%s)
  "build/microbench/$b" > "$OUT/$b.jsonl"
  echo "  $(( $(date +%s) - start )) s, $(wc -l < "$OUT/$b.jsonl") lines"
done
