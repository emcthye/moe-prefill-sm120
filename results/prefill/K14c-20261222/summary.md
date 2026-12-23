# K14c against K14a: results/prefill/K14c-20261222

K14c is K14a with a hand-off of the shared-memory buffers that compute-sanitizer's racecheck reports no errors on. These
runs measure what that costs.

These runs were taken before the harness had its 3-second warm-up, so K14c's times at 7,646 tokens and above are a few
percent higher here than in the result table. That table's numbers are in `../final-K14c-20261222/`. The stock rows here are
FlashInfer 0.7.6.

One RTX PRO 6000 Blackwell Server Edition, SM clock locked at 2,250 MHz, `bench/prefill_bench.py` with 50 CUDA-graph
replays per shape and the L2 cache cleared before each. Three rounds, each run forward and then backward, so six runs per
kernel (`-1f` to `-3b`). Each cell is the mean of the six medians in µs. The brackets give the smallest and largest
change among the six pairs. The kernel was timed under a working file name; the file names and labels here were changed to
K14c afterwards, and the code is the same.

| Packed weights | 2,048 | 4,096 | 7,646 | 8,192 | 7,646 skewed |
|---|---|---|---|---|---|
| FlashInfer CUTLASS (stock) | 1,098.4 | 1,488.4 | 2,250.3 | 2,357.5 | 2,407.3 |
| K14a | 895.4 | 998.9 | 1,360.5 | 1,430.1 | 1,379.9 |
| K14c | 897.6 | 1,000.7 | 1,404.6 | 1,487.2 | 1,427.4 |
| K14c time against K14a | +0.3% [+0.1, +0.4] | +0.2% [+0.1, +0.2] | +3.2% [+2.2, +5.1] | +4.0% [+2.7, +5.8] | +3.5% [+2.1, +4.9] |
| K14c vs stock | 1.22× | 1.49× | 1.60× | 1.59× | 1.69× |

| Weights as vLLM passes them | 2,048 | 4,096 | 7,646 | 8,192 | 7,646 skewed |
|---|---|---|---|---|---|
| K14a | 902.0 | 1,006.3 | 1,388.7 | 1,487.1 | 1,411.2 |
| K14c | 904.7 | 1,007.5 | 1,426.9 | 1,512.8 | 1,440.9 |
| K14c time against K14a | +0.3% [+0.1, +0.5] | +0.1% [+0.1, +0.2] | +2.8% [+1.5, +4.7] | +1.7% [-0.9, +4.9] | +2.1% [-0.7, +4.7] |
| K14c vs stock | 1.21× | 1.48× | 1.58× | 1.56× | 1.67× |
