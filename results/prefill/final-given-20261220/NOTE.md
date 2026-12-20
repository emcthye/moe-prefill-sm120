# K14a as the server ran it (given weight layout) vs packed K14a, 20 Dec 2026

Same GPU (bus 5d:00.0) as final-20261219, same method (scripts/final_bench.sh, 2 rounds, 50 replays, SM 2,250 MHz).
Rows with impl `file:out/e2ek/K14a_given.py` are the kernel file the server runs loaded: its code is identical
(AST, docstrings and comments ignored) to `kernels/cute_dsl/K14a_prefill_given_layout.py` in this repo; only the
docstrings were edited for publication. sha256 of the timed file: 932b7885d8104363499426998fcd3e0984c840b6f781ce7da0fec5a40485fd25.

| µs, median of 2 rounds | 2,048 | 4,096 | 7,646 | 8,192 | 7,646 skewed |
|---|---|---|---|---|---|
| FlashInfer CUTLASS (stock) | 1,097.1 | 1,488.7 | 2,247.1 | 2,366.7 | 2,398.9 |
| vLLM Triton, tuned tiles | 1,021.0 | 1,364.8 | 2,050.1 | 2,134.6 | 2,182.2 |
| K14a, packed weights | 895.2 | 999.5 | 1,361.9 | 1,439.0 | 1,386.7 |
| K14a, weights as vLLM passes them | 903.4 | 1,005.1 | 1,388.0 | 1,469.3 | 1,411.2 |
| as passed vs packed | +0.9% | +0.6% | +1.9% | +2.1% | +1.8% |

Packed K14a, stock and tuned Triton reproduce final-20261219 within 0.2%. Max rel_l2 0.00323 for both K14a forms.
