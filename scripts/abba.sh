#!/usr/bin/env bash
# One kernel step's gain against its seed, the way every step in the worklog was accepted:
#   1. correctness gate on the candidate (bench/check_prefill.py; must print "summary": "PASS")
#   2. bitwise comparison with the seed on the 5 bench shapes (scripts/bitwise_vs.py; a pure speed change stays equal)
#   3. ROUNDS rounds of A B B A timing on ONE GPU (seed, candidate, candidate, seed; bench/prefill_bench.py under
#      bench/run.sh), so slow drift of the card hits both kernels equally
#   4. per shape: mean of the round medians for each kernel, the gain, and the spread of the candidate's runs
# Usage: scripts/abba.sh <seed.py> <candidate.py> <gpu> [rounds=2] [out_dir=out/abba/<candidate>]
set -uo pipefail
cd "$(dirname "$0")/.."
. env/activate.sh
S=$1; K=$2; G=$3; ROUNDS=${4:-2}
D=${5:-out/abba/$(basename "$K" .py)}; mkdir -p "$D"
CUDA_VISIBLE_DEVICES=$G python bench/check_prefill.py "$K" > "$D/check.jsonl" 2> "$D/check.err"
echo "gate exit=$? $(grep summary "$D/check.jsonl")"
CUDA_VISIBLE_DEVICES=$G python scripts/bitwise_vs.py "$S" "$K" | tee "$D/bitwise.txt"
for i in $(seq "$ROUNDS"); do
  j=0
  for k in "$S" "$K" "$K" "$S"; do
    j=$((j + 1)); n=$(basename "$k" .py)
    bench/run.sh "$G" abba python bench/prefill_bench.py --impl "file:$k" --out "$D/$n-$i-$j.jsonl" > /dev/null 2>&1 \
      || echo "run failed: $n round $i"
  done
done
python3 - "$D" "$(basename "$S" .py)" "$(basename "$K" .py)" <<'PY' | tee "$D/summary.txt"
import glob, json, statistics as st, sys
d, s, k = sys.argv[1:]
def runs(n):
    out = {}
    for f in sorted(glob.glob(f"{d}/{n}-*.jsonl")):
        for line in open(f):
            r = json.loads(line)
            out.setdefault((r["n"], r["sample"]), []).append(r["us_median"])
    return out
a, b = runs(s), runs(k)
print(f"{'shape':>14} {s[:22]:>22} {k[:22]:>22}   gain   candidate spread")
for key in a:
    ma, mb = st.mean(a[key]), st.mean(b[key])
    print(f"{key[0]:>6} {key[1]:>7} {ma:>22.1f} {mb:>22.1f} {100 * (ma / mb - 1):+6.1f}%   "
          f"{100 * (max(b[key]) - min(b[key])) / mb:.1f}% over {len(b[key])} runs")
PY
