#!/usr/bin/env bash
# Dump the SASS of every kernel in an Nsight Compute report, as it ran, with per-instruction stall samples.
# Writes, per kernel k: <out>/<name>-k<k>.csv (ncu source page: address, instruction, samples, executions)
#                        <out>/<name>-k<k>.sass (instructions only, one per line)
# Usage: tools/sass_dump.sh profiles/<dir>/<name>.ncu-rep [out-dir=profiles/sass]
set -euo pipefail
. "$(dirname "$0")/../env/activate.sh"
REP=$1; OUT=${2:-$MOE_ROOT/profiles/sass}
NAME=$(basename "$REP" .ncu-rep)
mkdir -p "$OUT"
N=$("$CUDA_HOME/bin/ncu" -i "$REP" --csv --page raw --metrics gpu__time_duration.sum | tail -n +3 | wc -l)
for ((k = 0; k < N; k++)); do
  "$CUDA_HOME/bin/ncu" -i "$REP" --page source --print-source sass --csv --launch-skip "$k" --launch-count 1 \
    > "$OUT/$NAME-k$k.csv"
  python3 - "$OUT/$NAME-k$k.csv" "$OUT/$NAME-k$k.sass" <<'EOF'
import csv, sys
rows = list(csv.reader(open(sys.argv[1])))
kernel = rows[0][1] if len(rows[0]) > 1 else ""
with open(sys.argv[2], "w") as f:
    f.write(f"// {kernel}\n")
    for r in rows[2:]:
        if len(r) > 1:
            f.write(f"{r[0]}  {r[1].strip()}\n")
EOF
  echo "$OUT/$NAME-k$k.sass  $(($(wc -l < "$OUT/$NAME-k$k.sass") - 1)) instructions"
done
