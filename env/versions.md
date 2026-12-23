# Environment

Every number in `results/` was measured on this stack. `env/requirements.txt` pins the Python side; `env/setup.sh`
builds `.venv` from it.

| Part | Version |
|---|---|
| GPU | NVIDIA RTX PRO 6000 Blackwell Server Edition: sm_120, 188 SMs, 128 MiB L2, 96 GB GDDR7, 600 W limit |
| Clocks | SM clock locked at 2,250 MHz for kernel timing (`bench/run.sh`; max boost 2,430 MHz); persistence mode on |
| Driver | 620.85.02 on the card behind the headline numbers (`results/prefill/final-K14c-20261222/`, `ladder-20261222/`, `default-clock-20261222/`, `K14c-20261222/`, `results/flashinfer-tool/20261222/`, `results/e2e/k14csession-*`); 595.112.07 on the card used for everything else |
| CUDA Toolkit | 13.2 (nvcc V13.2.86) |
| Nsight Compute / Systems | 2026.1.1 / 2025.6.3 |
| OS | Ubuntu 26.04.1, Linux 7.0.0-44 |
| Python | 3.14 |
| PyTorch / Triton | 2.14.0+cu132 / 3.8.0 |
| CuTe DSL | nvidia-cutlass-dsl 4.8.0, cuda-python 13.4.4 |
| FlashInfer | flashinfer-python 0.7.8 (+ jit-cache 0.7.8+cu130 with sm120f, cudnn-frontend 1.35.1) for the headline timings; 0.7.6 (+ jit-cache 0.7.6+cu130) for `results/e2e/`, `results/prefill/stock-flashinfer-0.7.6-20261222/`, the profiles of the baselines and the baseline timings dated before 20261222 |
| FlashInfer from source | `results/flashinfer-backends/`: commit `2a56e6ea1` with the packages in `env/requirements-flashinfer-source.txt` (cudnn-frontend 1.35.1, cuDNN 9.24.0.43, cuda-tile 1.8.1), driver 620.85.02 |
| SonicMoE / QuACK | sonic-moe 0.1.2.post1 (own folder) / quack-kernels 0.6.5 |
| vLLM | 0.1.dev26393+gf247de72b |

**vLLM.** The kernel bench uses vLLM only for its Triton `fused_experts` (the `vllm_triton*` baselines);
`env/setup.sh` builds it from source at commit `f247de72b`. The whole-model runs (`bench/e2e/`) used a vLLM image
built from that commit with Qwen4 support (`VLLM_IMAGE`, default `vllm/vllm-openai:qwen4-x86_64-cu132`). That image is
not published; with a public vLLM release that serves Qwen4-35B-A3B, set `VLLM_IMAGE` to it and expect the stock and
Triton arms to differ from `results/e2e/`.

**Profiling and clocks need root.** The driver allows GPU counters to admin users only, so Nsight Compute runs through
`tools/ncu.sh` (sudo, project env kept, reports handed back to you). Clock locking: `tools/clocks.sh` (sudo).

**Why the L2 flush reads instead of writes.** A write flush leaves dirty L2 lines that are written back while the
timed kernel runs, adding 60-80 us per call and reordering kernels whose times are close. `bench/common.py` therefore
evicts L2 with a read-only pass (`flush.sum()`), outside the timed window.
