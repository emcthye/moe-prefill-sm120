# FlashInfer's BF16 MoE backends, through MoELayer

- **GPU:** RTX PRO 6000 Blackwell Server Edition, SM clock locked at 2,250 MHz, 600 W power limit, driver 620.85.02
- **FlashInfer:** built from source at `2a56e6ea1`, plus the specialized kernel `bf16_prefill_sm120_qwen4`
- **CUDA Toolkit:** 13.2. Python 3.14.4.
- **Date:** 23 December 2026
- **Command:** `scripts/flashinfer_backends.sh <gpu>`: six runs of each backend, each in a fresh process, with the order reversed every other run. The kernel caches were empty at the start.
- **Setup:** FlashInfer was built from a fresh checkout with the command in `env/setup_flashinfer_source.sh`. The Python packages, at the pinned versions, were already on the machine, so their download was not part of this run.

"Skewed" is a recorded batch in which one expert receives 91% of the tokens.

| Tokens | Experts reached | Tokens on the busiest expert | specialized | cutlass | cutile | cudnn_frost | cudnn | specialized vs the fastest other |
|---|---|---|---|---|---|---|---|---|
| 2,048 | 197 | 1,061 | 903.8 | 1,137.0 | 1,055.5 | 1,092.0 | 1,738.1 | 1.17x (cutile) |
| 4,096 | 209 | 3,394 | 1,001.5 | 1,515.3 | 1,324.7 | 1,405.8 | 2,097.6 | 1.32x (cutile) |
| 7,646 | 223 | 4,206 | 1,393.7 | 2,227.9 | 2,113.3 | 1,985.0 | 3,107.6 | 1.42x (cudnn_frost) |
| 8,192 | 220 | 4,624 | 1,478.1 | 2,381.6 | 2,212.5 | 2,107.4 | 3,275.5 | 1.43x (cudnn_frost) |
| 7,646, skewed | 214 | 6,954 | 1,420.3 | 2,359.8 | 2,123.0 | 2,181.5 | 3,337.2 | 1.49x (cutile) |

us per call; mean over runs of each run's median. Runs, largest gap between runs (max - min, % of the mean) and largest rel L2 error against the fp32 reference:
- specialized: 6 runs, 0.4%, 0.0032
- cutlass: 6 runs, 2.2%, 0.0032
- cutile: 6 runs, 3.3%, 0.0042
- cudnn_frost: 6 runs, 0.2%, 0.0032
- cudnn: 6 runs, 2.8%, 0.0045

Versions: cuda-tile 1.8.1, flashinfer 0.7.8, flashinfer_commit 2a56e6ea1e4745ba2dfe129267356e1cf6c64b79, nvidia-cuda-tileiras 13.3.36, nvidia-cudnn-cu13 9.24.0.43, nvidia-cudnn-frontend 1.35.1, nvidia-cutlass-dsl 4.8.0, torch 2.14.0+cu132
