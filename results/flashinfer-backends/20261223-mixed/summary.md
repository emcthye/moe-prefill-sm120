# FlashInfer's BF16 MoE backends on mixed prompts and even routing

This run checks whether the result in `../20261223/` depends on its routing, which was recorded from 8 long documents, with all but at most 30 tokens of a batch from one document.

- **GPU:** RTX PRO 6000 Blackwell Server Edition, SM clock locked at 2,250 MHz, 600 W power limit, driver 620.85.02
- **FlashInfer:** built from source at `2a56e6ea1`, plus the specialized kernel `bf16_prefill_sm120_qwen4`
- **CUDA Toolkit:** 13.2. Python 3.14.4.
- **Date:** 23 December 2026
- **Command:** `ROUNDS=1 ARGS=--mixed scripts/flashinfer_backends.sh <gpu>`: two runs of each backend, each in a fresh process, the second in reverse order
- **Routing:** recorded by `bench/trace/mixed_routing.py` with a source checkout of vLLM at `61fffbc9c` and its default MoE backend. The checkout had local changes that add an optional MoE backend, which was not used. `routing-by-prompt.md` lists how uneven each kind of prompt is. The full recording is not in the repo; the script makes it again.

The batches:

- **math:** GSM8K questions back to back
- **mixed:** 256-token pieces of different documents, from all LongBench-v2 categories
- **mixedeven:** the same, among the most even of the 480 candidates
- **even:** synthetic, with every expert equally likely

| Tokens | Experts reached | Tokens on the busiest expert | specialized | cutlass | cutile | cudnn_frost | cudnn | specialized vs the fastest other |
|---|---|---|---|---|---|---|---|---|
| 2,048, math | 219 | 1,127 | 994.2 | 1,215.2 | 1,142.8 | 1,172.2 | 1,753.1 | 1.15x (cutile) |
| 2,048, mixed | 243 | 504 | 1,097.3 | 1,280.6 | 1,223.8 | 1,264.7 | 1,733.9 | 1.12x (cutile) |
| 2,048, mixedeven | 228 | 331 | 1,030.1 | 1,228.8 | 1,164.4 | 1,201.7 | 1,730.1 | 1.13x (cutile) |
| 2,048, even | 256 | 87 | 1,164.3 | 1,316.9 | 1,270.3 | 1,320.2 | 1,673.9 | 1.09x (cutile) |
| 7,616, math | 235 | 4,249 | 1,400.3 | 2,239.5 | 2,104.3 | 2,002.3 | 3,138.3 | 1.43x (cudnn_frost) |
| 7,616, mixed | 254 | 1,698 | 1,433.3 | 2,269.9 | 2,126.0 | 2,035.6 | 3,170.6 | 1.42x (cudnn_frost) |
| 7,616, mixedeven | 253 | 1,103 | 1,430.4 | 2,239.5 | 2,132.9 | 2,008.9 | 3,094.0 | 1.40x (cudnn_frost) |
| 7,616, even | 256 | 285 | 1,401.6 | 2,119.4 | 2,104.3 | 1,959.3 | 2,499.6 | 1.40x (cudnn_frost) |

us per call; mean over runs of each run's median. Runs, largest gap between runs (max - min, % of the mean) and largest rel L2 error against the fp32 reference:
- specialized: 2 runs, 0.2%, 0.0032
- cutlass: 2 runs, 3.1%, 0.0032
- cutile: 2 runs, 0.2%, 0.0042
- cudnn_frost: 2 runs, 0.1%, 0.0032
- cudnn: 2 runs, 0.2%, 0.0045

Versions: cuda-tile 1.8.1, flashinfer 0.7.8, flashinfer_commit 2a56e6ea1e4745ba2dfe129267356e1cf6c64b79, nvidia-cuda-tileiras 13.3.36, nvidia-cudnn-cu13 9.24.0.43, nvidia-cudnn-frontend 1.35.1, nvidia-cutlass-dsl 4.8.0, torch 2.14.0+cu132
