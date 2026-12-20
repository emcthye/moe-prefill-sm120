# MoE Prefill Kernel for RTX PRO 6000 Blackwell Server Edition (sm_120)

A BF16 fused-MoE prefill kernel in CuTe DSL for Qwen4-35B-A3B's routed experts (256 experts, top-8, hidden 2048,
expert intermediate 512, SiLU-gated) on one RTX PRO 6000 Blackwell Server Edition. At a 7,646-token prefill step it
takes **1,362 µs vs 2,245 µs** for what vLLM runs by default (FlashInfer `cutlass_fused_moe`): **1.65× faster**, and
1.50× faster than vLLM's Triton path with tiles tuned for this card, the strongest baseline measured.

Built with agent-driven kernel optimization; every step was gated, timed and kept or rejected by the harness in this
repo, and the write-up explains the method.

## Result

![Time per MoE layer call at five batch sizes](figures/fig1-shapes.svg)

Time per MoE call on one RTX PRO 6000 Blackwell Server Edition (µs, median of 2 rounds × 50 CUDA-graph replays, L2 flushed before each, SM clock locked at
2,250 MHz; `results/prefill/final-20261219/summary.md` has p10-p90 for every cell). Lower is better.

| Implementation | 2,048 tok | 4,096 | 7,646 | 8,192 | 7,646 skewed |
|---|---|---|---|---|---|
| FlashInfer CUTLASS as vLLM runs it (stock) | 1,097.5 | 1,489.0 | 2,245.2 | 2,364.8 | 2,398.0 |
| vLLM Triton, tuned tiles (`bench/configs`) | 1,021.2 | 1,363.4 | 2,046.7 | 2,132.4 | 2,184.0 |
| FlashInfer cuTile, autotuned | 1,072.0 | 1,320.2 | 2,132.7 | 2,269.2 | 2,134.6 |
| FlashInfer cuDNN Frost, autotuned | 1,178.7 | 1,440.9 | 2,075.6 | 2,209.0 | 2,287.4 |
| SonicMoE 0.1.2.post1 | 1,073.1 | 1,418.4 | 2,082.3 | 2,210.9 | 2,284.0 |
| **K14a (this repo)** | **895.0** | **1,000.1** | **1,361.9** | **1,438.1** | **1,386.0** |
| K14a vs stock | 1.23× | 1.49× | 1.65× | 1.64× | 1.73× |
| K14a vs best baseline | 1.14× | 1.32× | 1.50× | 1.48× | 1.54× |

- **Run-to-run noise** is about 2.5% for the kernel steps and under 0.3% for the baselines (spread of round medians in
  the summary). The two GPUs measured differ by about 4.5%, so every comparison here is within one GPU.
- **Default clocks** (no lock, `results/prefill/final-20261219-default-clock/`): at 7,646 tokens K14a takes
  1,284.1 µs vs 2,178.9 for stock (1.70×) and 1,992.8 for tuned Triton (1.55×).
- **FlashInfer's own benchmark** (`flashinfer_benchmark.py --routine unified_moe`, v0.7.6, round-robin routing; K14a
  timed by `bench/balanced_bench.py` on the tool's inputs, `results/flashinfer-tool/20261220/`): K14a is 1.12× / 1.23× /
  1.36× / 1.36× the best FlashInfer backend at 2,048 / 4,096 / 7,646 / 8,192 tokens. Balanced routing narrows the margin.
- **Byte floor:** K14a reaches 97 / 95 / 78 / 73 / 74% of the rung-3 floor (every distinct expert's weights read
  once, the intermediate written and read once, the output written once, at the measured 1,470 GB/s mixed
  read/write DRAM rate; `bench/prefill_bench.py` `floors()`).
- **Accuracy:** rel L2 vs the fp32 reference ≤ 0.0033 on every shape, the same as stock (gate: rel L2 ≤ 0.01,
  |err| ≤ 0.01 + 0.02 |ref|).
- **Whole model:** see "Server runs" below.

### How it got there (7,646 tokens)

| Step | What changed | µs | vs stock |
|---|---|---|---|
| K0 | plain CuTe DSL grouped GEMM: route, FC1, FC2, finalize as separate kernels | 2,497.1 | 0.90× |
| K1 | multi-stage cp.async mainloop | 2,340.5 | 0.96× |
| K2 | 8 warps per FC1 block | 2,353.1 | 0.95× |
| K3a | per-expert M tiles: full 128-row tiles plus one 32/64/96-row remainder | 1,875.7 | 1.20× |
| K4a | finalize fused into FC2 (deterministic "last arriver sums" epilogue) | 1,782.2 | 1.26× |
| K5a | FC2 per-slot stores packed, one 32-bit store per bf16 pair | 1,588.8 | 1.41× |
| K6a | FC1 mainloop synchronised by per-stage mbarriers | 1,526.5 | 1.47× |
| K7b | routing spread over many blocks | 1,482.0 | 1.51× |
| K8a | FC2 mainloop synchronised by per-stage mbarriers | 1,451.7 | 1.55× |
| K9b | an FC2 tile starts as soon as its FC1 rows are done | 1,438.2 | 1.56× |
| K10a | weights repacked once into contiguous 8 KiB tiles | 1,410.3 | 1.59× |
| K12a | FC2 at 256 threads per CTA (16 warps per SM) | 1,372.8 | 1.64× |
| K14a | MMA row granularity 16: no tensor-core work on padding rows | 1,361.9 | 1.65× |

K8a, K9b, K10a and K14a each gain less than the ~2.5% run-to-run noise in this table; the per-step ABBA runs
(`results/prefill/<step>/abba-*`) are what accepted them. The other files in `kernels/cute_dsl/` are the side steps
that were measured and rejected (K3b, K4b, K5b, K6b, K7a, K9a) and second attempts.
`kernels/cute_dsl/K14a_prefill_given_layout.py` is K14a with the weights used as vLLM passes them (no load-time
repack), the form the server runs used.

## Reproduce

Laid out as an artifact appendix (hardware → software → data → install → workflow → expected results).

**Hardware.** One sm_120 GPU; the numbers are for the RTX PRO 6000 Blackwell Server Edition. Root or sudo for clock
locking (`tools/clocks.sh`) and GPU counters (`tools/ncu.sh`). The server runs need about 240 GiB of host RAM plus headroom
(the serving config's 160 GiB host KV pool and its n-gram table).

**Software.** `env/versions.md` (driver 595.112.07, CUDA 13.2, Python 3.14, torch 2.14.0+cu132, nvidia-cutlass-dsl
4.8.0, flashinfer-python 0.7.6, vLLM at `f247de72b`).

**Data.** The kernel bench needs nothing downloaded: weights are random BF16 with a fixed seed and the routing is
real, captured from vLLM serving LongBench-v2 prompts (`bench/op/qwen4_moe_prefill/routing.npz`). The correctness
gate draws fresh windows from the full routing trace (311 MB, an asset of the [v1.0 release](https://github.com/emcthye/moe-prefill-sm120/releases/tag/v1.0): `data/fetch_traces.sh`). The server
runs need the Qwen4-35B-A3B checkpoint and LongBench-v2 (`bench/trace/fetch_longbench.sh`).

**Install.**
```bash
env/setup.sh && . env/activate.sh
```

**Workflow** (each a single command; `<gpu>` is an nvidia-smi index):

| What | Command |
|---|---|
| Correctness gate (must print `"summary": "PASS"`) | `python bench/check_prefill.py kernels/cute_dsl/K14a_prefill_skip_padding_rows.py` |
| Same gate as pytest | `pytest tests/` |
| Result table above (every baseline + every step, 2 rounds) | `scripts/final_bench.sh <gpu>` |
| Default-clock row | `SM_MHZ=default SHAPES=2 scripts/final_bench.sh <gpu> <out_dir>` |
| One step's gain against its seed (gate, bitwise, ABBA) | `scripts/abba.sh kernels/cute_dsl/K12a_prefill_fc2_256_threads.py kernels/cute_dsl/K14a_prefill_skip_padding_rows.py <gpu>` |
| Nsight Compute for one call | `tools/ncu.sh --nvtx --nvtx-include "moe/" --set full -o profiles/K14a/s2 python bench/profile_target.py file:kernels/cute_dsl/K14a_prefill_skip_padding_rows.py 2` |
| Microbenchmarks behind the ceilings | `microbench/run.sh <gpu> 2250` |
| Server runs, 3 per arm | `MODEL_DIR=<checkpoint> scripts/e2e_repeat.sh <gpu> 3` |
| Server correctness (greedy answers, FP32 check) | `MODEL_DIR=<checkpoint> bench/e2e/correctness/run.sh` |

**Expected results.** The result table within about 2.5% on an RTX PRO 6000 Blackwell Server Edition at 2,250 MHz.
Another card of the same model can sit about 4.5% off in absolute time; the ratios hold within one card.

**Raw data.** `results/prefill/` (JSONL per step and per final run; each row has median, p10, p90, error metrics
and floors), `results/e2e/`, `results/correctness/`, `results/study/` (baseline studies: tactic sweeps, routing
statistics). Nsight Compute reports for every kept step at shapes 2 and 4 (38 `.ncu-rep` files, 1.3 GB; host name and IP
fields blanked) are assets of the [v1.0 release](https://github.com/emcthye/moe-prefill-sm120/releases/tag/v1.0).

## Server runs

`bench/e2e/` serves Qwen4-35B-A3B on one RTX PRO 6000 Blackwell Server Edition (`bench/e2e/serve_config.sh`: TP1, BF16 weights and KV,
128K context, chunked prefill of 8,192 tokens, CUDA graphs up to 64) and loads it with 61 users × 126K-token prompts ×
4,096 output tokens. The K14a arm reaches vLLM through a small plugin (`bench/e2e/plugin/moe_candidate`) that sends
prefill-size MoE calls (65-8,192 rows) to the kernel file and leaves decode on tuned Triton.

Three runs per arm, rotated order; mean [min-max over runs] (`results/e2e/final-summary.md`). TTFT includes queueing:
all 61 requests arrive at once and the load generator runs on the same host. P99 over 61 users is the slowest user.

| Arm | TTFT P50 s | TTFT P99 s | TPOT P50 ms | Output tok/s | 1-user TTFT s |
|---|---|---|---|---|---|
| Stock (FlashInfer CUTLASS) | 177.93 [177.79-178.08] | 352.74 [351.69-354.20] | 93.9 [92.9-94.8] | 432 [431-434] | 5.53 [5.52-5.54] |
| vLLM Triton, tuned tiles | 174.64 [174.15-175.20] | 345.20 [344.40-346.44] | 92.1 [91.0-92.8] | 439 [434-444] | 5.47 [5.38-5.63] |
| **K14a on prefill** | **161.14 [161.09-161.19]** | **321.86 [319.91-322.97]** | **91.0 [89.5-92.0]** | **456 [454-460]** | **5.03 [4.95-5.17]** |
| K14a vs stock | -9.4% | -8.8% | -3.1% | +5.5% | -9.0% |

The server ran `K14a_prefill_given_layout.py` (no second, repacked copy of the weights: it would need 60 GB more),
which is 1-2% slower per call than the packed K14a in the result table (`results/prefill/final-given-20261220/`),
so these numbers are a lower bound. 1-user TTFT
is the median of 5 single-user 126K-token prompts per run.

## Layout

```
kernels/cute_dsl/   one file per step (K0 ... K14a), side steps, the in-server variant
bench/              prefill_bench.py (timing), check_prefill.py + gate.py (correctness), common.py, run.sh,
                    profile_target.py, op/qwen4_moe_prefill/ (the operator: reference, inputs, routing, tolerances),
                    configs/ (tuned Triton tiles), study/, trace/ (how the routing was captured), e2e/
scripts/            final_bench.sh, abba.sh, e2e_repeat.sh, summaries, bitwise_vs.py, dram_timeline.sh,
                    make_figures.py (figures/ from results/prefill/final-20261219)
figures/            the write-up's figures, SVG + 2x PNG
microbench/         sm_120 microbenchmarks (DRAM, L2, smem, mma, async copy, launch)
tools/              clocks.sh, ncu.sh, ncu_step.py, ncu_summary.py, sass_dump.sh, sanitize.sh, devinfo.py
results/            raw JSONL behind every number
env/                requirements.txt, setup.sh, activate.sh, versions.md
```

## License

Apache-2.0 (`LICENSE`).
