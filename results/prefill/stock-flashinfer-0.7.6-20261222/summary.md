# Final clean bench: results/prefill/stock-flashinfer-0.7.6-20261222

The same stock call as in `../final-K14c-20261222/`, timed in the same rounds but with flashinfer-python 0.7.6, the version the
server runs use. The two versions are within 0.1% of each other at every shape.

us = mean over rounds of each round's median; [p10-p90] = widest band in any round; spread = max-min of round medians, % of us.

| impl | 2048 | 4096 | 7646 | 8192 | 7646 skewed |
|---|---|---|---|---|---|
| flashinfer_vllm | 1096.7 [1094-1100] ±0.1% (r6) | 1484.8 [1482-1489] ±0.1% (r6) | 2250.4 [2243-2257] ±0.1% (r6) | 2357.7 [2352-2365] ±0.1% (r6) | 2408.1 [2396-2418] ±0.1% (r6) |
