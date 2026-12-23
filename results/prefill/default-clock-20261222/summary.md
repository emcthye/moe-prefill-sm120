# Final clean bench: results/prefill/default-clock-20261222

One RTX PRO 6000 Blackwell Server Edition (driver 620.85.02), no clock lock. `bench/prefill_bench.py` replays a CUDA graph for 3 seconds to warm up, then
times 50 replays with the L2 cache cleared before each. Every run is a fresh process. Two rounds, each in forward and
then reverse order, so four runs per kernel. FlashInfer rows use flashinfer-python 0.7.8.

us = mean over rounds of each round's median; [p10-p90] = widest band in any round; spread = max-min of round medians, % of us.

| impl | 7646 |
|---|---|
| fi_cutile_tuned | 2133.6 [2123-2215] ±0.2% (r4) |
| fi_frost_tuned | 2049.4 [2043-2085] ±0.0% (r4) |
| flashinfer_vllm | 2189.8 [2182-2208] ±0.2% (r4) |
| sonicmoe | 1989.6 [1983-2020] ±0.1% (r4) |
| vllm_triton_tuned | 2012.8 [2009-2043] ±0.1% (r4) |
| K14c_prefill_given_layout | 1358.5 [1354-1434] ±0.2% (r4) |

## K14c_prefill_given_layout speedup (baseline us / kernel us)

| baseline | 7646 |
|---|---|
| fi_cutile_tuned | 1.57x |
| fi_frost_tuned | 1.51x |
| flashinfer_vllm | 1.61x |
| sonicmoe | 1.46x |
| vllm_triton_tuned | 1.48x |

vs best FlashInfer backend: 7646: 1.51x vs fi_frost_tuned

% of rung-3 byte floor: 7646: 78%

## Clock and power at the end of the warm-up

Median SM clock in MHz and board power in W over the last 1.5 s of each warm-up, sampled every 100 ms. The card lowers its
clock by itself when it reaches the 600 W limit.

| impl | 7,646 |
|---|---|
| K14c_prefill_given_layout | 2002 / 600 |
| fi_cutile_tuned | 2040 / 600 |
| fi_frost_tuned | 2227 / 600 |
| flashinfer_vllm | 2340 / 600 |
| sonicmoe | 2295 / 600 |
| vllm_triton_tuned | 2250 / 602 |
