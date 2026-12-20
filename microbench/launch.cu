// Launch cost on sm_120 for a full-GPU grid (one 128-thread block per SM) of an empty kernel:
//   stream        back-to-back launches on one stream: microseconds per kernel
//   graph         the same launches captured in one CUDA graph: microseconds per kernel node
//   graph_pdl     graph whose kernels use programmatic dependent launch (griddepcontrol): per node
//   single        one launch timed by its own events (the floor any one kernel pays as seen by events)
// Decode runs dozens of kernels per layer inside CUDA graphs, so the per-node cost bounds small-batch gains.
#include "mb_common.cuh"

__global__ void k_empty() {}
__global__ void k_empty_pdl() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

int main() {
  print_device_line("launch");
  const int sms = num_sms();
  cudaStream_t st;
  CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  cudaEvent_t a, b;
  CK(cudaEventCreate(&a));
  CK(cudaEventCreate(&b));
  auto timed = [&](auto body) {
    body();  // warm
    CK(cudaStreamSynchronize(st));
    std::vector<float> t(9);
    for (float& x : t) {
      CK(cudaEventRecord(a, st));
      body();
      CK(cudaEventRecord(b, st));
      CK(cudaEventSynchronize(b));
      CK(cudaEventElapsedTime(&x, a, b));
    }
    std::sort(t.begin(), t.end());
    return (double)t[4];
  };
  auto emit = [&](const char* mode, int n, double ms) {
    std::printf("{\"bench\":\"launch\",\"mode\":\"%s\",\"grid\":%d,\"block\":128,\"kernels\":%d,\"ms\":%.4f,"
                "\"us_per_kernel\":%.3f}\n",
                mode, sms, n, ms, ms * 1e3 / n);
    std::fflush(stdout);
  };

  const int N = 2000;
  emit("stream", N, timed([&] {
         for (int i = 0; i < N; ++i) k_empty<<<sms, 128, 0, st>>>();
       }));
  emit("single", 1, timed([&] { k_empty<<<sms, 128, 0, st>>>(); }));

  for (int pdl = 0; pdl <= 1; ++pdl) {
    cudaGraph_t g;
    cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < N; ++i) {
      if (!pdl) {
        k_empty<<<sms, 128, 0, st>>>();
      } else {
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = sms;
        cfg.blockDim = 128;
        cfg.stream = st;
        cudaLaunchAttribute at[1];
        at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        at[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = at;
        cfg.numAttrs = 1;
        CK(cudaLaunchKernelEx(&cfg, k_empty_pdl));
      }
    }
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    emit(pdl ? "graph_pdl" : "graph", N, timed([&] { CK(cudaGraphLaunch(ge, st)); }));
    CK(cudaGraphExecDestroy(ge));
    CK(cudaGraphDestroy(g));
  }
  CK(cudaStreamDestroy(st));
  print_end_line("launch");
  return 0;
}
