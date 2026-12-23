# MoE Prefill Kernel for RTX PRO 6000 Blackwell Server Edition (sm_120)

A BF16 fused-MoE prefill kernel in CuTe DSL for Qwen4-35B-A3B's routed experts (256 experts, top-8, hidden 2048,
expert intermediate 512, SiLU-gated) on one RTX PRO 6000 Blackwell Server Edition. At a 7,646-token prefill step it
takes **1,387 µs vs 2,250 µs** for what vLLM runs by default (FlashInfer 0.7.8 `cutlass_fused_moe`): **1.62× faster**, and
1.48× faster than vLLM's Triton path with tiles tuned for this card, the strongest baseline measured.

Built with agent-driven kernel optimization; every step was gated, timed and kept or rejected by the harness in this
repo, and the write-up explains the method.

## Result

![Time per MoE layer call at five batch sizes](figures/fig1-shapes.svg)

Time per MoE call on one RTX PRO 6000 Blackwell Server Edition (µs, mean of 6 runs, each the median of 50 CUDA-graph
replays after 3 s of warm-up replays, L2 flushed before each, SM clock locked at 2,250 MHz). Lower is better.
Everything ran on one GPU on the same day (`results/prefill/final-K14c-20261222/`).

| Implementation | 2,048 tok | 4,096 | 7,646 | 8,192 | 7,646 skewed |
|---|---|---|---|---|---|
| FlashInfer CUTLASS as vLLM runs it (stock) | 1,096.8 | 1,484.7 | 2,250.0 | 2,357.8 | 2,408.3 |
| vLLM Triton, tuned tiles (`bench/configs`) | 1,021.2 | 1,361.9 | 2,057.4 | 2,139.8 | 2,186.3 |
| FlashInfer cuTile, autotuned | 1,074.0 | 1,326.2 | 2,200.2 | 2,323.3 | 2,188.1 |
| FlashInfer cuDNN Frost, autotuned | 1,179.5 | 1,440.2 | 2,088.1 | 2,224.4 | 2,293.7 |
| SonicMoE 0.1.2.post1 | 1,074.0 | 1,419.8 | 2,084.4 | 2,211.8 | 2,286.1 |
| **K14c (this repo)** | **903.5** | **1,003.8** | **1,387.0** | **1,469.5** | **1,412.3** |
| K14c vs stock | 1.21× | 1.48× | 1.62× | 1.60× | 1.71× |
| K14c vs best baseline | 1.13× | 1.32× | 1.48× | 1.46× | 1.55× |

- **The kernel:** `kernels/cute_dsl/K14c_prefill_given_layout.py`. It reads the weights as vLLM stores them, and NVIDIA's
  race checker reports no errors in it (see "Race checker" below).
- **Run-to-run noise:** the slowest and fastest runs of one kernel at one size are up to 0.4% apart for K14c and up to
  0.4% for the baselines. Two cards of the same model can differ by a few percent, so every comparison here is within one card.
- **Clock and power:** 2,250 MHz is the highest clock the lock allows. The card also has a 600 W power limit, which most
  kernels reach at the larger sizes during the warm-up, and the card then lowers its clock. At 7,646 tokens K14c finished
  the warm-up at about 2,000 MHz and stock at about 2,220 MHz (`results/prefill/final-K14c-20261222/summary.md`).
- **Default clocks** (no lock, `results/prefill/default-clock-20261222/`): at 7,646 tokens K14c takes 1,358.5 µs vs
  2,189.8 for stock (1.61×) and 1,989.6 for SonicMoE, the fastest baseline in that run (1.46×).
- **FlashInfer's own benchmark** (`flashinfer_benchmark.py --routine unified_moe`, v0.7.8, round-robin routing; K14c
  timed by `bench/balanced_bench.py` on the tool's inputs, `results/flashinfer-tool/20261222/`): K14c is 1.12× / 1.22× / 1.31× / 1.32×
  faster than the best FlashInfer backend at 2,048 / 4,096 / 7,646 / 8,192 tokens. Balanced routing narrows the margin.
- **Byte floor:** K14c reaches 96 / 95 / 76 / 72 / 72% of the rung-3 floor (every distinct expert's weights read
  once, the intermediate written and read once, the output written once, at the measured 1,470 GB/s mixed
  read/write DRAM rate; `bench/prefill_bench.py` `floors()`).
- **Accuracy:** rel L2 vs the fp32 reference ≤ 0.0033 on every shape, the same as stock (gate: rel L2 ≤ 0.01,
  |err| ≤ 0.01 + 0.02 |ref|).
- **Whole model:** see "Server runs" below.

### How it got there (7,646 tokens)

| Step | What changed | µs | vs stock |
|---|---|---|---|
| K0 | plain CuTe DSL grouped GEMM: route, FC1, FC2, finalize as separate kernels | 2,479.6 | 0.91× |
| K1 | multi-stage cp.async mainloop | 2,332.8 | 0.96× |
| K2 | 8 warps per FC1 block | 2,347.8 | 0.96× |
| K3a | per-expert M tiles: full 128-row tiles plus one 32/64/96-row remainder | 1,886.3 | 1.19× |
| K4a | finalize fused into FC2 (deterministic "last arriver sums" epilogue) | 1,773.0 | 1.27× |
| K5a | FC2 per-slot stores packed, one 32-bit store per bf16 pair | 1,558.8 | 1.44× |
| K6a | FC1 mainloop synchronised by per-stage mbarriers | 1,514.3 | 1.49× |
| K7b | routing spread over many blocks | 1,463.1 | 1.54× |
| K8a | FC2 mainloop synchronised by per-stage mbarriers | 1,439.5 | 1.56× |
| K9b | an FC2 tile starts as soon as its FC1 rows are done | 1,407.1 | 1.60× |
| K10a | weights repacked once into contiguous 8 KiB tiles | 1,382.2 | 1.63× |
| K12a | FC2 at 256 threads per CTA (16 warps per SM) | 1,362.0 | 1.65× |
| K14a, repacked weights | MMA row granularity 16: no tensor-core work on padding rows | 1,332.9 | 1.69× |
| K14a, weights in place | K10a's second copy of the weights removed | 1,356.8 | 1.66× |
| **K14c** | buffer hand-off that the race checker accepts | **1,387.0** | **1.62×** |

K0 to the repacked K14a are from `results/prefill/ladder-20261222/`, and the rest from `results/prefill/final-K14c-20261222/`
(same GPU, same day). The per-step ABBA runs (`results/prefill/<step>/abba-*`) are what decided whether each step was
kept, so a step's gain there can differ a little from this table. The other files in `kernels/cute_dsl/` are the side steps
that were measured and rejected (K3b, K4b, K5b, K6b, K7a, K9a) and second attempts.
K10a, K12a and the first K14a row use a repacked copy of the weights. The last row is the kernel in the result table,
and the one the server runs used.

### Race checker

compute-sanitizer's `racecheck` looks for two threads using the same shared memory without the right synchronisation.
It reports 7 errors in K14a at 1 token and 12 at 128 tokens. They come from the way K6a and K8a signal that a buffer has
been filled: each `cp.async` copy reports to an mbarrier (`cp.async.mbarrier.arrive.noinc`), and the threads that need
the data wait on it. No wrong output has been seen from K14a, but correct outputs don't prove that there is no race.

K14c replaces that signal with an older, simpler one: each thread waits for its own copies (`cp.async.wait_group`), then
the whole block waits at one barrier. Everything else is K14a.

- **Race check:** 0 errors at nine batch sizes from 1 to 128 tokens, where every token uses the same 8 experts. Together
  they cover all four tile sizes. The checker does catch this kind of mistake: with the wait or the barrier taken out of
  K14c, it reports 7 errors at 1 token.
- **Output:** bit for bit the same as K14a on the five benchmark shapes and, over the two forms of the kernel, on 26,806
  random batches of up to 8,192 tokens. It passes the same correctness gate.
- **Speed:** within 0.2% of K14a at 2,048 and 4,096 tokens, and 2.2 to 2.4% slower at the larger sizes. At 7,646 tokens it
  takes 1,387 µs where K14a takes 1,357, so its speed-up over stock is 1.62× instead of 1.66×.

Both forms of K14c are in `kernels/cute_dsl/`: `K14c_prefill_given_layout.py` (weights in place, the numbers above) and
`K14c_prefill_skip_padding_rows.py` (repacked weights). `results/prefill/K14c-20261222/summary.md` compares both with K14a.

## Reproduce

Laid out as an artifact appendix (hardware → software → data → install → workflow → expected results).

**Hardware.** One sm_120 GPU; the numbers are for the RTX PRO 6000 Blackwell Server Edition. Root or sudo for clock
locking (`tools/clocks.sh`) and GPU counters (`tools/ncu.sh`). The server runs need about 240 GiB of host RAM plus headroom
(the serving config's 160 GiB host KV pool and its n-gram table).

**Software.** `env/versions.md` (driver 620.85.02 for the timings above, 595.112.07 for the per-step runs on another card, CUDA 13.2, Python 3.14, torch 2.14.0+cu132, nvidia-cutlass-dsl
4.8.0, flashinfer-python 0.7.8 for the timings and 0.7.6 for the server runs, vLLM at `f247de72b`).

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
| Correctness gate (must print `"summary": "PASS"`) | `python bench/check_prefill.py kernels/cute_dsl/K14c_prefill_given_layout.py` |
| Same gate as pytest | `pytest tests/` |
| Race check (must print `PASS`) | `python bench/race_check.py kernels/cute_dsl/K14c_prefill_given_layout.py` |
| Result table above (every baseline + every step, 6 runs each) | `ROUNDS=6 scripts/final_bench.sh <gpu>` |
| Default-clock row | `SM_MHZ=default SHAPES=2 scripts/final_bench.sh <gpu> <out_dir>` |
| The kernel inside FlashInfer against FlashInfer's other backends, 6 runs each (see "FlashInfer backends" below) | `scripts/flashinfer_backends.sh <gpu>` |
| One step's gain against its seed (gate, bitwise, ABBA) | `scripts/abba.sh kernels/cute_dsl/K12a_prefill_fc2_256_threads.py kernels/cute_dsl/K14a_prefill_skip_padding_rows.py <gpu>` |
| Nsight Compute for one call | `tools/ncu.sh --nvtx --nvtx-include "moe/" --set full -o profiles/K14c/s2 python bench/profile_target.py file:kernels/cute_dsl/K14c_prefill_given_layout.py 2` |
| Microbenchmarks behind the ceilings | `microbench/run.sh <gpu> 2250` |
| Server runs, 3 per arm | `MODEL_DIR=<checkpoint> scripts/e2e_repeat.sh <gpu> 3` |
| Server correctness (greedy answers, FP32 check) | `MODEL_DIR=<checkpoint> bench/e2e/correctness/run.sh` |

**Expected results.** The result table within a few percent on an RTX PRO 6000 Blackwell Server Edition at 2,250 MHz.
Another card of the same model can be a few percent off in absolute time, so compare kernels on one card.

**Raw data.** `results/prefill/` (JSONL per step and per final run; each row has median, p10, p90, error metrics
and floors), `results/e2e/`, `results/correctness/`, `results/study/` (baseline studies: tactic sweeps, routing
statistics). Nsight Compute reports for every kept step at shapes 2 and 4 (38 `.ncu-rep` files, 1.3 GB; host name and IP
fields blanked) are assets of the [v1.0 release](https://github.com/emcthye/moe-prefill-sm120/releases/tag/v1.0).

## FlashInfer backends

`bench/flashinfer_backends.py` times FlashInfer's BF16 MoE backends through its unified `MoELayer`, on the same inputs and
with the same timing method as the result table. It needs FlashInfer built from source, in its own environment:

```bash
git clone https://github.com/flashinfer-ai/flashinfer
git -C flashinfer checkout 2a56e6ea1            # the commit the numbers were measured on
env/setup_flashinfer_source.sh flashinfer       # builds .venv-flashinfer
BACKENDS="cutlass cutile cudnn_frost cudnn" scripts/flashinfer_backends.sh <gpu>
```

The fifth backend, `specialized`, is this repo's kernel written as a FlashInfer specialized kernel
(`bf16_prefill_sm120_qwen4`). It is proposed in [flashinfer-ai/flashinfer#11232](https://github.com/flashinfer-ai/flashinfer/pull/11232)
and is not in the commit above. To time all five, switch to the pull request's branch, which adds only the kernel and its
tests to that commit, and leave out `BACKENDS`:

```bash
git -C flashinfer fetch https://github.com/emcthye/flashinfer specialized/bf16-prefill-sm120
git -C flashinfer checkout ab46d8b71            # the kernel on top of 2a56e6ea1
scripts/flashinfer_backends.sh <gpu>
```

The first run compiles every kernel, so it takes longer; compiling is never part of a timing. The script prints the table at
the end. The raw runs and the table are in `results/flashinfer-backends/20261223/`. To print the table from them, without a GPU:

```bash
python3 bench/flashinfer_backends.py --summarize results/flashinfer-backends/20261223
```

On the RTX PRO 6000 Blackwell Server Edition, `specialized` takes 1,394 µs at 7,646 tokens and is 1.17× to 1.49× faster than the fastest of the
other four, depending on the batch. The six runs of one backend differ by up to 3.3%.

**Other prompts.** The batches above come from 8 long documents, with all but at most 30 tokens of a batch from one document, and their routing is very uneven: one
expert receives 52% to 91% of the tokens. To check other cases, routing was also recorded for 80 more documents from all
LongBench-v2 categories and for 300 GSM8K questions. No kind of prompt routes evenly, but batches that mix many documents are
less uneven. `specialized` stayed the fastest backend on every batch:

| Batch | Busiest expert, 2,048 tokens | Speed-up over the fastest other | Busiest expert, 7,616 tokens | Speed-up over the fastest other |
|---|---|---|---|---|
| GSM8K questions | 55% | 1.15× | 56% | 1.43× |
| 256-token pieces of different documents | 25% | 1.12× | 22% | 1.42× |
| The same, among the most even | 16% | 1.13× | 14% | 1.40× |
| Synthetic, every expert equally likely | 4% | 1.09× | 4% | 1.40× |

Each number is the mean of two runs. To time these batches:

```bash
ROUNDS=1 ARGS=--mixed scripts/flashinfer_backends.sh <gpu> out/flashinfer-backends-mixed
```

The raw runs, and how uneven each kind of prompt is, are in `results/flashinfer-backends/20261223-mixed/`.
`bench/trace/mixed_routing.py` recorded the routing and picked the batches.

These times differ a little from the result table above, because that one uses the FlashInfer 0.7.8 release.

## Server runs

`bench/e2e/` serves Qwen4-35B-A3B on one RTX PRO 6000 Blackwell Server Edition (`bench/e2e/serve_config.sh`: TP1, BF16 weights and KV,
128K context, chunked prefill of 8,192 tokens, CUDA graphs up to 64) and loads it with 61 users × 126K-token prompts ×
4,096 output tokens. The K14c arm reaches vLLM through a small plugin (`bench/e2e/plugin/moe_candidate`) that sends
prefill-size MoE calls (65-8,192 rows) to the kernel file and leaves decode on tuned Triton.

Three runs per arm, rotated order; mean [min-max over runs] (`results/e2e/k14csession-summary.md`). TTFT includes queueing:
all 61 requests arrive at once and the load generator runs on the same host. P99 over 61 users is the slowest user.

| Arm | TTFT P50 s | TTFT P99 s | TPOT P50 ms | Output tok/s | 1-user TTFT s |
|---|---|---|---|---|---|
| Stock (FlashInfer CUTLASS) | 180.14 [179.69-181.02] | 355.49 [355.05-356.15] | 95.1 [93.7-95.9] | 427 [426-429] | 5.63 [5.54-5.74] |
| vLLM Triton, tuned tiles | 176.78 [175.96-178.16] | 348.60 [347.45-350.03] | 94.6 [92.3-96.0] | 431 [428-433] | 5.43 [5.43-5.44] |
| **K14c on prefill** | **163.57 [162.94-164.65]** | **323.34 [322.75-323.94]** | **91.1 [90.1-91.6]** | **452 [449-455]** | **5.01 [4.98-5.02]** |
| K14c vs stock | -9.2% | -9.0% | -4.3% | +5.9% | -11.1% |

The server ran `K14c_prefill_given_layout.py`, the kernel in the result table. An earlier session with K14a on another card is in
`results/e2e/final-summary.md`. The LongBench-v2 and FP32 checks in `results/correctness/` were run on a K14a server; on the inputs
captured there, K14c's output is bit for bit the same. 1-user TTFT is the median of 5
single-user 126K-token prompts per run.

## Layout

```
kernels/cute_dsl/   one file per step (K0 ... K14c), side steps, K14a and K14c each in place and repacked
bench/              prefill_bench.py (timing), flashinfer_backends.py (FlashInfer's backends), check_prefill.py + gate.py (correctness), race_check.py, common.py, run.sh,
                    profile_target.py, op/qwen4_moe_prefill/ (the operator: reference, inputs, routing, tolerances),
                    configs/ (tuned Triton tiles), study/, trace/ (how the routing was captured), e2e/
scripts/            final_bench.sh, flashinfer_backends.sh, abba.sh, e2e_repeat.sh, summaries, bitwise_vs.py, dram_timeline.sh,
                    make_figures.py (figures/ from final-K14c-20261222 and ladder-20261222)
figures/            the write-up's figures, SVG + 2x PNG
microbench/         sm_120 microbenchmarks (DRAM, L2, smem, mma, async copy, launch)
tools/              clocks.sh, ncu.sh, ncu_step.py, ncu_summary.py, sass_dump.sh, sanitize.sh, devinfo.py
results/            raw JSONL behind every number
env/                requirements.txt, setup.sh, activate.sh, versions.md; requirements-flashinfer-source.txt and
                    setup_flashinfer_source.sh for FlashInfer built from source
```

## License

Apache-2.0 (`LICENSE`).
