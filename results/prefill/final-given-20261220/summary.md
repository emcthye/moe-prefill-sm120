# Final clean bench: results/prefill/final-given-20261220

us = median over rounds of each round's median; [p10-p90] = widest band in any round; spread = max-min of round medians, % of us.

| impl | 2048 | 4096 | 7646 | 8192 | 7646 skewed |
|---|---|---|---|---|---|
| flashinfer_vllm | 1097.1 [1095-1100] ±0.1% (r2) | 1488.7 [1487-1493] ±0.0% (r2) | 2247.1 [2236-2259] ±0.5% (r2) | 2366.7 [2358-2379] ±0.3% (r2) | 2398.9 [2387-2422] ±0.3% (r2) |
| vllm_triton_tuned | 1021.0 [1018-1025] ±0.0% (r2) | 1364.8 [1362-1367] ±0.0% (r2) | 2050.1 [2044-2075] ±0.1% (r2) | 2134.6 [2129-2142] ±0.4% (r2) | 2182.2 [2179-2186] ±0.0% (r2) |
| K14a_given | 903.4 [898-907] ±0.1% (r2) | 1005.1 [1002-1009] ±0.1% (r2) | 1388.0 [1385-1391] ±0.1% (r2) | 1469.3 [1430-1473] ±0.0% (r2) | 1411.2 [1376-1415] ±0.0% (r2) |
| K14a_prefill_skip_padding_rows | 895.2 [891-899] ±0.0% (r2) | 999.5 [997-1004] ±0.0% (r2) | 1361.9 [1359-1365] ±0.0% (r2) | 1439.0 [1401-1442] ±0.1% (r2) | 1386.7 [1381-1390] ±0.0% (r2) |

## K14a_prefill_skip_padding_rows speedup (baseline us / kernel us)

| baseline | 2048 | 4096 | 7646 | 8192 | 7646 skewed |
|---|---|---|---|---|---|
| flashinfer_vllm | 1.23x | 1.49x | 1.65x | 1.64x | 1.73x |
| vllm_triton_tuned | 1.14x | 1.37x | 1.51x | 1.48x | 1.57x |

vs best FlashInfer backend: 2048: 1.23x vs flashinfer_vllm; 4096: 1.49x vs flashinfer_vllm; 7646: 1.65x vs flashinfer_vllm; 8192: 1.64x vs flashinfer_vllm; 7646 skewed: 1.73x vs flashinfer_vllm

% of rung-3 byte floor: 2048: 97%; 4096: 95%; 7646: 78%; 8192: 73%; 7646 skewed: 74%
