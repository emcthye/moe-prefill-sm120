# Whole-model runs: results/e2e/k14csession-*

These runs used flashinfer-python 0.7.6. The kernel timings in the README's result table use 0.7.8, where stock
FlashInfer's BF16 kernel has the same variant list. All 73 requests in each run returned successfully.

mean over runs [min-max over runs]; 61 users x 126K-token prompts x 4096 output tokens per run

| arm | runs | TTFT P50 s | TTFT P99 s | TPOT P50 ms | TPOT P99 ms | output tok/s | steady decode tok/s | 1-user TTFT s |
|---|---|---|---|---|---|---|---|---|
| stock | 3 | 180.14 [179.69-181.02] | 355.49 [355.05-356.15] | 95.1 [93.7-95.9] | 132.9 [130.7-136.6] | 427 [426-429] | 1015 [1006-1024] | 5.63 [5.54-5.74] |
| triton | 3 | 176.78 [175.96-178.16] | 348.60 [347.45-350.03] | 94.6 [92.3-96.0] | 146.3 [135.0-155.3] | 431 [428-433] | 1015 [1005-1028] | 5.43 [5.43-5.44] |
| k14c | 3 | 163.57 [162.94-164.65] | 323.34 [322.75-323.94] | 91.1 [90.1-91.6] | 135.6 [125.6-152.0] | 452 [449-455] | 1019 [1015-1022] | 5.01 [4.98-5.02] |

change vs stock (means): triton: TTFT P50 s -1.9%, TTFT P99 s -1.9%, TPOT P50 ms -0.6%, TPOT P99 ms +10.1%, output tok/s +0.9%, steady decode tok/s -0.1%, 1-user TTFT s -3.5%; k14c: TTFT P50 s -9.2%, TTFT P99 s -9.0%, TPOT P50 ms -4.3%, TPOT P99 ms +2.1%, output tok/s +5.9%, steady decode tok/s +0.3%, 1-user TTFT s -11.1%
