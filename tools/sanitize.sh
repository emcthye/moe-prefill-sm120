#!/usr/bin/env bash
# Run a command under compute-sanitizer's four tools (memcheck, racecheck, synccheck, initcheck), one after another.
# Usage: tools/sanitize.sh <command ...>   e.g. tools/sanitize.sh python bench/check_candidate.py kernels/x.py --quick
# Output: $SANITIZE_OUT/<tool>.log (default out/sanitize); exit code 0 only if every tool reports 0 errors.
set -uo pipefail
cd "$(dirname "$0")/.."
. env/activate.sh
OUTDIR=${SANITIZE_OUT:-out/sanitize}
mkdir -p "$OUTDIR"
rc=0
for tool in memcheck racecheck synccheck initcheck; do
  # --report-api-errors no: libraries probe for CUDA versions newer than the driver (13.2) and get "invalid
  # value" back by design; those API return codes are not kernel bugs. Device-side errors are still all reported.
  "$CUDA_HOME/bin/compute-sanitizer" --tool "$tool" --error-exitcode 99 --target-processes all --report-api-errors no \
    "$@" > "$OUTDIR/$tool.log" 2>&1
  r=$?
  echo "$tool: exit $r, $(grep -E 'ERROR SUMMARY|RACECHECK SUMMARY' $OUTDIR/$tool.log | tail -1 | sed 's/^=* *//')"
  [ $r -eq 0 ] || rc=1
done
exit $rc
