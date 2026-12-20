#!/usr/bin/env bash
# Lock or reset GPU clocks for repeatable timing outside ncu (ncu locks to base clock itself).
# Usage: tools/clocks.sh lock <gpu> <MHz> | tools/clocks.sh reset <gpu> | tools/clocks.sh show <gpu>
set -euo pipefail
case "${1:-}" in
  lock)  sudo nvidia-smi -i "$2" -lgc "$3","$3" ;;
  reset) sudo nvidia-smi -i "$2" -rgc ;;
  show)  nvidia-smi -i "$2" --query-gpu=clocks.sm,clocks.mem,clocks.max.sm,power.draw,temperature.gpu --format=csv ;;
  *) echo "usage: $0 lock <gpu> <MHz> | reset <gpu> | show <gpu>"; exit 2 ;;
esac
