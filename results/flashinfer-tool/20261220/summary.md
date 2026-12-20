# FlashInfer benchmark tool vs our harness on the tool inputs, 20 Dec 2026

GPU bus 5d:00.0 (the final-bench card), SM clock locked at 2,250 MHz (bench/run.sh). FlashInfer benchmarks/ at the
v0.7.6 tag (ebf047a4), flashinfer-python 0.7.6. Tool: --routine unified_moe --quant-variant bf16 --hidden_size 2048
--intermediate_size 512 --num_experts 256 --top_k 8 --activation-type Swiglu, backends cutlass cutile cudnn_frost,
with and without --autotune (fi-tool-n*.log, tool.csv): CUDA graph, cold L2, median of 30. Harness: bench/balanced_bench.py
on the same inputs (round-robin routing, seed 42), median of 50 replays, 2 rounds (harness-r1/r2.jsonl).

| us per call | 2,048 | 4,096 | 7,646 | 8,192 |
|---|---|---|---|---|
| tool cutlass | 1,306 | 1,627 | 2,801 | 2,872 |
| tool cutile | 1,279 | 1,502 | 2,211 | 2,293 |
| tool cudnn_frost | 1,316 | 1,531 | 1,940 | 1,997 |
| harness flashinfer_vllm (stock, vLLM tactics) | 1,312.1 | 1,536.7 | 2,119.0 | 2,184.7 |
| harness fi_cutlass / fi_cutile / fi_frost | 1,307.3 / 1,260.2 / 1,314.1 | 1,620.2 / 1,491.5 / 1,523.8 | 2,797.8 / 2,179.0 / 1,936.2 | 2,865.2 / 2,268.2 / 1,989.2 |
| harness vllm_triton_tuned | 1,237.0 | 1,415.5 | 1,841.1 | 1,894.8 |
| harness K14a | 1,140.6 | 1,216.7 | 1,427.1 | 1,472.6 |
| rung-3 floor (all 256 experts active) | 1,124.2 | 1,152.7 | 1,202.2 | 1,209.8 |

--autotune moved no tool median by more than 1 us. Max rel_l2 vs the FP32 reference: 0.0032 (K14a, stock, CUTLASS,
Frost), 0.0042 (cuTile), 0.0046 (Triton). An earlier run of the tool alone on GPU 1 (bus 3b:00.0) gave the same
medians within 2%; its files were lost in a repo rebuild and it is superseded by this one.
