# Final clean bench: results/prefill/final-20261219-default-clock

us = median over rounds of each round's median; [p10-p90] = widest band in any round; spread = max-min of round medians, % of us.

| impl | 7646 |
|---|---|
| fi_cutile_tuned | 2096.4 [2090-2112] ±0.0% (r2) |
| fi_cutlass_tuned | 2738.6 [2733-2819] ±0.0% (r2) |
| fi_frost_tuned | 2032.0 [2022-2089] ±0.2% (r2) |
| flashinfer_autotuned | 2730.9 [2725-2740] ±0.0% (r2) |
| flashinfer_vllm | 2178.9 [2171-2234] ±0.2% (r2) |
| sonicmoe | 1983.2 [1977-1990] ±0.0% (r2) |
| vllm_triton_tuned | 1992.8 [1989-2058] ±0.1% (r2) |
| K14a_prefill_skip_padding_rows | 1284.1 [1281-1352] ±0.1% (r2) |

## K14a_prefill_skip_padding_rows speedup (baseline us / kernel us)

| baseline | 7646 |
|---|---|
| fi_cutile_tuned | 1.63x |
| fi_cutlass_tuned | 2.13x |
| fi_frost_tuned | 1.58x |
| flashinfer_autotuned | 2.13x |
| flashinfer_vllm | 1.70x |
| sonicmoe | 1.54x |
| vllm_triton_tuned | 1.55x |

vs best FlashInfer backend: 7646: 1.58x vs fi_frost_tuned

% of rung-3 byte floor: 7646: 83%
