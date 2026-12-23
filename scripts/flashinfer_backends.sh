#!/usr/bin/env bash
# Time every BF16 backend of a source build of FlashInfer on one GPU (bench/flashinfer_backends.py): ROUNDS rounds, each
# in forward and then reverse order, a fresh process per run, SM clock locked by bench/run.sh.
# Usage: scripts/flashinfer_backends.sh <gpu> [out_dir=out/flashinfer-backends]
# Env:   ROUNDS (3, so 6 runs per backend)  SM_MHZ (2250)  MOE_VENV (.venv-flashinfer)
#        ARGS (extra arguments for the benchmark, e.g. --mixed)
#        BACKENDS ("cutlass specialized cutile cudnn_frost cudnn"; leave out specialized on a FlashInfer without it)
set -uo pipefail
cd "$(dirname "$0")/.."
GPU=$1; OUT=${2:-out/flashinfer-backends}
export MOE_VENV=${MOE_VENV:-$PWD/.venv-flashinfer}
L=${BACKENDS:-cutlass specialized cutile cudnn_frost cudnn}
R=""; for x in $L; do R="$x $R"; done
mkdir -p "$OUT"; fail=0
for r in $(seq "${ROUNDS:-3}"); do for d in f b; do
  if [ $d = f ]; then O=$L; else O=$R; fi
  for x in $O; do
    bench/run.sh "$GPU" "fi-$x-$r$d" python -W ignore bench/flashinfer_backends.py "$x" ${ARGS:-} --out "$OUT/$x-$r$d.jsonl" \
      > "$OUT/$x-$r$d.log" 2>&1
    rc=$?; [ $rc = 0 ] || fail=1
    echo "$x $r$d exit=$rc $(python3 -c "import json,sys; print([round(json.loads(l)['us_median'],1) for l in open(sys.argv[1])])" \
      "$OUT/$x-$r$d.jsonl" 2>/dev/null)"
  done
done; done
python3 bench/flashinfer_backends.py --summarize "$OUT" | tee "$OUT/table.md"
exit $fail
