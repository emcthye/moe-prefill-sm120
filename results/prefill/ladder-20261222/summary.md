# Final clean bench: results/prefill/ladder-20261222

One RTX PRO 6000 Blackwell Server Edition (driver 620.85.02), SM clock locked at 2,250 MHz. `bench/prefill_bench.py` replays a CUDA graph for 3 seconds to warm up, then
times 50 replays with the L2 cache cleared before each. Every run is a fresh process. Three rounds, each in
forward and then reverse order, so six runs per kernel.

us = mean over rounds of each round's median; [p10-p90] = widest band in any round; spread = max-min of round medians, % of us.

| impl | 7646 |
|---|---|
| K0_prefill_plain | 2479.6 [2461-2502] ±0.2% (r6) |
| K1_prefill_stages3 | 2332.8 [2321-2350] ±0.2% (r6) |
| K2_prefill_8warps | 2347.8 [2338-2362] ±0.1% (r6) |
| K3a_prefill_two_class_tiles | 1886.3 [1881-1895] ±0.2% (r6) |
| K4a_prefill_last_arriver_sum | 1773.0 [1768-1780] ±0.2% (r6) |
| K5a_prefill_packed_slot_stores | 1558.8 [1553-1577] ±0.1% (r6) |
| K6a_prefill_fc1_mbarrier | 1514.3 [1509-1548] ±0.2% (r6) |
| K7b_prefill_parallel_route | 1463.1 [1456-1510] ±0.2% (r6) |
| K8a_prefill_fc2_mbarrier | 1439.5 [1433-1498] ±0.3% (r6) |
| K9b_prefill_fc1_fc2_overlap | 1407.1 [1402-1470] ±0.1% (r6) |
| K10a_prefill_weight_repack | 1382.2 [1378-1432] ±0.1% (r6) |
| K12a_prefill_fc2_256_threads | 1362.0 [1358-1424] ±0.1% (r6) |
| K14a_prefill_skip_padding_rows | 1332.9 [1329-1400] ±0.1% (r6) |
| K14c_prefill_given_layout | 1384.7 [1381-1447] ±0.2% (r6) |

## K14c_prefill_given_layout speedup (baseline us / kernel us)

| baseline | 7646 |
|---|---|

vs best FlashInfer backend: 

% of rung-3 byte floor: 7646: 77%
