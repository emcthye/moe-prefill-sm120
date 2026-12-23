# Final clean bench: results/prefill/final-K14c-20261222

One RTX PRO 6000 Blackwell Server Edition (driver 620.85.02), SM clock locked at 2,250 MHz. `bench/prefill_bench.py` replays a CUDA graph for 3 seconds to warm up, then
times 50 replays with the L2 cache cleared before each. Every run is a fresh process. Three rounds, each in
forward and then reverse order, so six runs per kernel. FlashInfer rows use flashinfer-python 0.7.8.

us = mean over rounds of each round's median; [p10-p90] = widest band in any round; spread = max-min of round medians, % of us.

| impl | 2048 | 4096 | 7646 | 8192 | 7646 skewed |
|---|---|---|---|---|---|
| fi_cutile_tuned | 1074.0 [1065-1087] ±0.3% (r6) | 1326.2 [1322-1341] ±0.3% (r6) | 2200.2 [2188-2255] ±0.3% (r6) | 2323.3 [2310-2386] ±0.4% (r6) | 2188.1 [2178-2252] ±0.2% (r6) |
| fi_cutlass_tuned | 1130.0 [1126-1134] ±0.1% (r6) | 1691.4 [1686-1698] ±0.0% (r6) | 2857.7 [2852-2862] ±0.1% (r6) | 3039.0 [3033-3044] ±0.1% (r6) | 3000.2 [2993-3009] ±0.1% (r6) |
| fi_frost_tuned | 1179.5 [1174-1187] ±0.2% (r6) | 1440.2 [1437-1446] ±0.1% (r6) | 2088.1 [2082-2097] ±0.1% (r6) | 2224.4 [2219-2230] ±0.1% (r6) | 2293.7 [2288-2300] ±0.1% (r6) |
| flashinfer_vllm | 1096.8 [1094-1100] ±0.1% (r6) | 1484.7 [1481-1489] ±0.0% (r6) | 2250.0 [2244-2256] ±0.1% (r6) | 2357.8 [2352-2364] ±0.1% (r6) | 2408.3 [2398-2418] ±0.1% (r6) |
| sonicmoe | 1074.0 [1068-1080] ±0.1% (r6) | 1419.8 [1414-1426] ±0.1% (r6) | 2084.4 [2078-2091] ±0.1% (r6) | 2211.8 [2205-2221] ±0.1% (r6) | 2286.1 [2278-2297] ±0.1% (r6) |
| vllm_triton | 1059.5 [1057-1063] ±0.1% (r6) | 1450.8 [1448-1454] ±0.1% (r6) | 2143.7 [2140-2148] ±0.1% (r6) | 2291.4 [2288-2296] ±0.1% (r6) | 2372.3 [2368-2375] ±0.0% (r6) |
| vllm_triton_tuned | 1021.2 [1018-1025] ±0.1% (r6) | 1361.9 [1359-1365] ±0.0% (r6) | 2057.4 [2054-2061] ±0.1% (r6) | 2139.8 [2137-2144] ±0.1% (r6) | 2186.3 [2182-2189] ±0.1% (r6) |
| K14a_prefill_given_layout | 901.3 [897-906] ±0.3% (r6) | 1003.3 [998-1007] ±0.1% (r6) | 1356.8 [1353-1442] ±0.2% (r6) | 1435.3 [1431-1520] ±0.1% (r6) | 1380.6 [1376-1460] ±0.1% (r6) |
| K14c_prefill_given_layout | 903.5 [899-908] ±0.3% (r6) | 1003.8 [1000-1007] ±0.1% (r6) | 1387.0 [1381-1450] ±0.4% (r6) | 1469.5 [1465-1541] ±0.2% (r6) | 1412.3 [1407-1467] ±0.1% (r6) |

## K14c_prefill_given_layout speedup (baseline us / kernel us)

| baseline | 2048 | 4096 | 7646 | 8192 | 7646 skewed |
|---|---|---|---|---|---|
| fi_cutile_tuned | 1.19x | 1.32x | 1.59x | 1.58x | 1.55x |
| fi_cutlass_tuned | 1.25x | 1.68x | 2.06x | 2.07x | 2.12x |
| fi_frost_tuned | 1.31x | 1.43x | 1.51x | 1.51x | 1.62x |
| flashinfer_vllm | 1.21x | 1.48x | 1.62x | 1.60x | 1.71x |
| sonicmoe | 1.19x | 1.41x | 1.50x | 1.51x | 1.62x |
| vllm_triton | 1.17x | 1.45x | 1.55x | 1.56x | 1.68x |
| vllm_triton_tuned | 1.13x | 1.36x | 1.48x | 1.46x | 1.55x |

vs best FlashInfer backend: 2048: 1.19x vs fi_cutile_tuned; 4096: 1.32x vs fi_cutile_tuned; 7646: 1.51x vs fi_frost_tuned; 8192: 1.51x vs fi_frost_tuned; 7646 skewed: 1.55x vs fi_cutile_tuned

% of rung-3 byte floor: 2048: 96%; 4096: 95%; 7646: 76%; 8192: 72%; 7646 skewed: 72%

## Clock and power at the end of the warm-up

Median SM clock in MHz and board power in W over the last 1.5 s of each warm-up, sampled every 100 ms. The card lowers its
clock by itself when it reaches the 600 W limit.

| impl | 2,048 | 4,096 | 7,646 | 8,192 | 7,646 skewed |
|---|---|---|---|---|---|
| K14a_prefill_given_layout | 2227 / 529 | 2062 / 600 | 1897 / 600 | 1897 / 600 | 1912 / 600 |
| K14c_prefill_given_layout | 2235 / 486 | 2160 / 601 | 1995 / 600 | 1995 / 599 | 2010 / 600 |
| fi_cutile_tuned | 2212 / 537 | 2017 / 600 | 2017 / 600 | 2010 / 600 | 2002 / 600 |
| fi_cutlass_tuned | 2227 / 503 | 2227 / 549 | 2235 / 566 | 2235 / 566 | 2227 / 542 |
| fi_frost_tuned | 2220 / 433 | 2205 / 580 | 2182 / 600 | 2178 / 601 | 2194 / 583 |
| flashinfer_vllm | 2227 / 465 | 2212 / 518 | 2220 / 557 | 2220 / 565 | 2220 / 533 |
| flashinfer_vllm_fi076 | 2227 / 465 | 2212 / 518 | 2220 / 558 | 2220 / 565 | 2220 / 533 |
| sonicmoe | 2227 / 488 | 2220 / 531 | 2220 / 569 | 2220 / 571 | 2212 / 535 |
| vllm_triton | 2235 / 483 | 2227 / 512 | 2227 / 541 | 2220 / 537 | 2220 / 507 |
| vllm_triton_tuned | 2220 / 483 | 2205 / 552 | 2197 / 596 | 2175 / 600 | 2190 / 568 |
