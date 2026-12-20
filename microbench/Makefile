# sm_120 microbenchmarks. Binaries go to ../build/microbench, ptxas register reports to ../build/microbench/*.ptxas.
CUDA_HOME ?= /usr/local/cuda
NVCC      := $(CUDA_HOME)/bin/nvcc
OUT       := ../build/microbench
# -maxrregcount=255: without it ptxas on sm_120 keeps register use near the full-occupancy budget (~40) and
# consumes early loads before issuing later ones, so a kernel written with U loads in flight really has ~6.
FLAGS     := -O3 -std=c++17 -arch=sm_120 -lineinfo -maxrregcount=255 -Xptxas -v
BINS      := dram latency l2 smem mma async launch pcie gather rowgather sparserows

# Row-segment-width study (gather.cu at other tile depths): gather_tk<TK>_s<stages>_c<CTAs per SM>
SEGW      := gather_tk32_s3_c2 gather_tk32_s5_c1 gather_tk32_s6_c1 gather_tk64_s3_c1 gather_tk64_s2_c1 gather_tk32_s3_c1

all: $(addprefix $(OUT)/,$(BINS)) $(addprefix $(OUT)/,$(SEGW))

$(OUT)/gather_tk%: gather.cu mb_common.cuh | $(OUT)
	$(NVCC) $(FLAGS) $(shell echo $* | sed -E "s/^([0-9]+)_s([0-9]+)_c([0-9]+)$$/-DMB_TK=\\1 -DMB_S=\\2 -DMB_CPS=\\3/") -o $@ $< -lcuda 2> $@.ptxas || (cat $@.ptxas; false)

$(OUT)/%: %.cu mb_common.cuh | $(OUT)
	$(NVCC) $(FLAGS) -o $@ $< -lcuda 2> $@.ptxas || (cat $@.ptxas; false)

$(OUT):
	mkdir -p $@

clean:
	rm -rf $(OUT)

.PHONY: all clean
