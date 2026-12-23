# FlashInfer's benchmark tool against this repo's harness: results/flashinfer-tool/20261222

One RTX PRO 6000 Blackwell Server Edition (driver 620.85.02), SM clock locked at 2,250 MHz, flashinfer-python 0.7.8. All times are µs
per call on the tool's own inputs, where every expert gets the same number of rows.

- **Tool rows:** `benchmarks/flashinfer_benchmark.py --routine unified_moe` from the v0.7.8 tag, median of the tool's own
  iterations, without `--autotune`. With `--autotune` the times change by 6 µs at most (`fi-tool-n*-autotune.log`).
- **Harness rows:** `bench/balanced_bench.py`, with 3 seconds of warm-up replays, 50 timed replays and the L2 cache cleared before
  each. Mean of two runs' medians (`harness-K14c/`).

| Source | Kernel | 2,048 | 4,096 | 7,646 | 8,192 |
|---|---|---|---|---|---|
| Tool | CUTLASS | 1,307 | 1,627 | 2,799 | 2,869 |
| Tool | cuTile | 1,285 | 1,503 | 2,242 | 2,325 |
| Tool | cuDNN Frost | 1,315 | 1,530 | 1,941 | 1,995 |
| Harness | fi_cutile | 1,264.1 | 1,493.0 | 2,194.4 | 2,285.8 |
| Harness | fi_cutlass | 1,307.3 | 1,619.0 | 2,795.5 | 2,876.4 |
| Harness | fi_frost | 1,316.3 | 1,526.3 | 1,941.5 | 1,990.8 |
| Harness | flashinfer_vllm | 1,312.2 | 1,539.0 | 2,120.5 | 2,196.8 |
| Harness | vllm_triton_tuned | 1,236.4 | 1,416.6 | 1,861.6 | 1,914.2 |
| Harness | K14a_prefill_given_layout | 1,147.7 | 1,230.5 | 1,464.9 | 1,501.7 |
| Harness | K14c_prefill_given_layout | 1,148.0 | 1,232.1 | 1,478.0 | 1,513.1 |
