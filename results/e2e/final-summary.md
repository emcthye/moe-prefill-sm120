# Whole-model runs: results/e2e/final-*

mean over runs [min-max over runs]; 61 users x 126K-token prompts x 4096 output tokens per run

| arm | runs | TTFT P50 s | TTFT P99 s | TPOT P50 ms | TPOT P99 ms | output tok/s | steady decode tok/s | 1-user TTFT s |
|---|---|---|---|---|---|---|---|---|
| stock | 3 | 177.93 [177.79-178.08] | 352.74 [351.69-354.20] | 93.9 [92.9-94.8] | 136.0 [129.6-143.3] | 432 [431-434] | 1029 [1016-1039] | 5.53 [5.52-5.54] |
| triton | 3 | 174.64 [174.15-175.20] | 345.20 [344.40-346.44] | 92.1 [91.0-92.8] | 137.6 [129.2-142.8] | 439 [434-444] | 1039 [1026-1062] | 5.47 [5.38-5.63] |
| k14a | 3 | 161.14 [161.09-161.19] | 321.86 [319.91-322.97] | 91.0 [89.5-92.0] | 127.0 [121.4-137.2] | 456 [454-460] | 1035 [1029-1046] | 5.03 [4.95-5.17] |

change vs stock (means): triton: TTFT P50 s -1.9%, TTFT P99 s -2.1%, TPOT P50 ms -2.0%, TPOT P99 ms +1.2%, output tok/s +1.5%, steady decode tok/s +1.0%, 1-user TTFT s -1.1%; k14a: TTFT P50 s -9.4%, TTFT P99 s -8.8%, TPOT P50 ms -3.1%, TPOT P99 ms -6.6%, output tok/s +5.5%, steady decode tok/s +0.6%, 1-user TTFT s -9.0%
