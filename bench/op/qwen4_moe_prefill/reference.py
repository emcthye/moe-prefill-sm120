"""Specification of the Qwen4-35B-A3B routed-expert MoE for prefill tokens. The reference is the contract.

  out[t] = sum_k  topk_weights[t, k] * ( w2[e] @ ( silu(w13[e, :I] @ x[t]) * (w13[e, I:] @ x[t]) ) ),  e = topk_ids[t, k]

Shapes:  x (n, 2048) bf16, n up to 8192;  w13 (256, 1024, 2048) bf16, rows [0, 512) = gate_proj, [512, 1024) =
up_proj (vLLM's w13 order);  w2 (256, 2048, 512) bf16;  topk_ids (n, 8) int32, 8 distinct experts per row, or -1 for
a slot that contributes nothing;  topk_weights (n, 8) fp32, each row sums to 1.  Returns out (n, 2048) bf16.

The same function as qwen4_moe_decode's reference, computed in float32 instead of float64: at n = 7646 the float64
version takes minutes on this card (FP64 runs at 1/64 rate). With TF32 off, a float32 dot product over K = 2048 errs by
about 1e-6 relative, four orders below the bf16 tolerance in metadata.json. The output is rounded once to bf16. A
kernel may round the expert intermediate (silu(gate) * up) to bf16 before the second matmul, as vLLM's kernels do; the
tolerance allows that.

Every expert runs on every token, and a token's result for expert e is scaled by its routing weight for e (0 when e is
not among its 8 experts, so it adds nothing). This keeps every shape fixed and the forward free of host
synchronisation, so the reference itself can be captured in a CUDA graph (the optimization loop timed its starting
point that way). Experts are summed in ascending id order, in fp32. It costs ~13 TFLOP of fp32 at n = 8192, a fraction
of a second; it is the specification, not a baseline.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor, w13: torch.Tensor, w2: torch.Tensor, topk_weights: torch.Tensor,
                topk_ids: torch.Tensor) -> torch.Tensor:
        tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            inter = w2.shape[2]
            xf = x.float()
            wts = topk_weights.float()
            out = torch.zeros(x.shape[0], x.shape[1], dtype=torch.float32, device=x.device)
            for e in range(w13.shape[0]):
                we = (wts * (topk_ids == e)).sum(dim=1, keepdim=True)  # (n, 1); -1 slots never match
                h = xf @ w13[e].float().t()
                a = F.silu(h[:, :inter]) * h[:, inter:]
                out += (a @ w2[e].float().t()) * we
            return out.to(torch.bfloat16)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = tf32
