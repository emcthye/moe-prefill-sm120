#!/usr/bin/env bash
# Final clean bench for the write-up: every baseline the post compares against and every milestone kernel, on one GPU,
# in one session, ROUNDS rounds (even rounds run the list in reverse, so slow drift does not favour either end).
# Each row (bench/prefill_bench.py): median, p10 and p90 of REPS CUDA-graph replays, read-only L2 flush between replays,
# SM clock locked by bench/run.sh. Real routing (bench/op/qwen4_moe_prefill), shapes 2048/4096/7646/8192/7646-skewed.
# Usage: scripts/final_bench.sh <gpu> [out_dir=results/prefill/final-<UTC date>]
# Env:   ROUNDS (2)  REPS (50)  SHAPES (all; e.g. 2 = 7646 tokens)  SM_MHZ (2250; "default" = no lock)
#        IMPLS (default: all baselines + all milestones)  SONICMOE_PATH (~/sonic-target)
set -uo pipefail
cd "$(dirname "$0")/.."
GPU=$1; OUT=${2:-results/prefill/final-$(date -u +%Y%m%d)}
ROUNDS=${ROUNDS:-2}; REPS=${REPS:-50}
export SONICMOE_PATH=${SONICMOE_PATH:-$HOME/sonic-target}
BASELINES="flashinfer_vllm flashinfer_autotuned vllm_triton vllm_triton_tuned fi_cutlass fi_cutlass_tuned fi_cutile
  fi_cutile_tuned fi_frost fi_frost_tuned sonicmoe"
MILESTONES=""
for k in K0_prefill_plain K1_prefill_stages3 K2_prefill_8warps K3a_prefill_two_class_tiles K4a_prefill_last_arriver_sum \
         K5a_prefill_packed_slot_stores K6a_prefill_fc1_mbarrier K7b_prefill_parallel_route K8a_prefill_fc2_mbarrier \
         K9b_prefill_fc1_fc2_overlap K10a_prefill_weight_repack K12a_prefill_fc2_256_threads K14a_prefill_skip_padding_rows \
         K14c_prefill_given_layout; do
  MILESTONES="$MILESTONES file:kernels/cute_dsl/$k.py"
done
L=$(echo ${IMPLS:-$BASELINES $MILESTONES})
R=""; for x in $L; do R="$x $R"; done
mkdir -p "$OUT"
{ echo "started $(date -u +%FT%TZ) gpu=$GPU rounds=$ROUNDS reps=$REPS shapes=${SHAPES:-all} sm_mhz=${SM_MHZ:-2250}"
  nvidia-smi -i "$GPU" --query-gpu=name,pci.bus_id,driver_version,vbios_version,clocks.max.sm,power.limit,persistence_mode \
    --format=csv
  (. env/activate.sh; python -c "import torch, triton, flashinfer, cutlass; print('torch', torch.__version__, 'cuda', \
    torch.version.cuda, 'triton', triton.__version__, 'flashinfer', flashinfer.__version__, 'cutlass-dsl', cutlass.__version__)")
  sha256sum kernels/cute_dsl/K*_prefill_*.py bench/prefill_bench.py bench/moe_bench.py; } > "$OUT/env.txt" 2>&1
for round in $(seq "$ROUNDS"); do
  if [ $((round % 2)) = 1 ]; then O="$L"; else O="$R"; fi
  for x in $O; do
    n=$(basename "${x#file:}" .py)
    bench/run.sh "$GPU" "final-r$round-$n" python bench/prefill_bench.py --impl "$x" --reps "$REPS" \
      ${SHAPES:+--shapes "$SHAPES"} --out "$OUT/r$round-$n.jsonl" > "$OUT/r$round-$n.log" 2>&1
    rc=$?
    echo "r$round $n exit=$rc $(python3 -c "import json,sys; print([round(json.loads(l)['us_median'],1) for l in open(sys.argv[1])])" \
      "$OUT/r$round-$n.jsonl" 2>/dev/null)"
  done
done
python3 scripts/summarize_final.py "$OUT" | tee "$OUT/summary.md"
echo "FINAL_DONE $OUT"
