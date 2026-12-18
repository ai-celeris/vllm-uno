// SPDX-License-Identifier: Apache-2.0
// LoRA-free copy of uno_conv.cu (conv_lora) for the merged (adapter-free) Uno
// draft. conv_lora computes x'_t = bf16(x_t + delta_t) and then the causal conv
// + silu; with no LoRA there is no delta, so x'_t = x_t and this kernel keeps
// only the second half, with the same arithmetic and operation order:
//   y_t = silu(bias + w0 c0 + w1 c1 + w2 c2 + w3 x_t), then (c0, c1, c2) <-
//   (c1, c2, x_t)
// (c0, c1, c2) = the 3 history entries of the request's conv state block
// state_idx0[r] at token offset num_accepted[r] - 1, as vLLM's
// causal_conv1d_update reads them. The conv state is not written (the draft's
// conv block is scratch). One CTA per (64 channels, request), one thread per
// channel. PDL as conv_lora.

#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>

namespace {

constexpr int NC = 64;
constexpr int MAXT = 16;

__global__ void __launch_bounds__(NC) conv_draft_kernel(
    const __nv_bfloat16* __restrict__ x, long ldx, int dim,
    const __nv_bfloat16* __restrict__ conv_state, long cs_seq, long cs_dim,
    long cs_tok, const __nv_bfloat16* __restrict__ w, long w_dim,
    const __nv_bfloat16* __restrict__ bias, const int* __restrict__ state_idx0,
    long si_stride, const int* __restrict__ num_accepted,
    const int* __restrict__ cu_seqlens, __nv_bfloat16* __restrict__ out) {
  asm volatile("griddepcontrol.launch_dependents;");
  const int c = blockIdx.x * NC + threadIdx.x, req = blockIdx.y;
  const int blk = state_idx0[(long)req * si_stride];
  const long off = num_accepted[req] - 1;
  const float w0 = __bfloat162float(w[c * w_dim + 0]),
              w1 = __bfloat162float(w[c * w_dim + 1]);
  const float w2 = __bfloat162float(w[c * w_dim + 2]),
              w3 = __bfloat162float(w[c * w_dim + 3]);
  const float b0 = bias != nullptr ? __bfloat162float(bias[c]) : 0.f;
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const int bos = cu_seqlens[req];
  const int T = min(cu_seqlens[req + 1] - bos, MAXT);
  if (blk <= 0) {
    for (int t = 0; t < T; ++t)
      out[(long)(bos + t) * dim + c] = __float2bfloat16(0.f);
    return;
  }
  const __nv_bfloat16* cs =
      conv_state + blk * cs_seq + c * cs_dim + off * cs_tok;
  float h0 = __bfloat162float(cs[0]), h1 = __bfloat162float(cs[cs_tok]),
        h2 = __bfloat162float(cs[2 * cs_tok]);
  for (int t = 0; t < T; ++t) {
    const float xt = __bfloat162float(x[(long)(bos + t) * ldx + c]);
    const float a = b0 + w0 * h0 + w1 * h1 + w2 * h2 + w3 * xt;
    out[(long)(bos + t) * dim + c] = __float2bfloat16(a / (1.f + __expf(-a)));
    h0 = h1;
    h1 = h2;
    h2 = xt;
  }
}

}  // namespace

// x: [L, >= dim] bf16 view (the qkv columns of in_proj_qkvz's output);
// conv_state [blocks, dim, state_len] bf16; weight [dim, 4]; bias [dim] or
// empty; state_idx0 [R] (any stride); num_accepted [R]; cu_seqlens [R + 1].
torch::Tensor conv_draft(torch::Tensor x, torch::Tensor conv_state,
                         torch::Tensor weight, torch::Tensor bias,
                         torch::Tensor state_idx0, torch::Tensor num_accepted,
                         torch::Tensor cu_seqlens, int64_t pdl) {
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && x.dim() == 2 &&
              x.stride(1) == 1);
  const int dim = weight.size(0), L = x.size(0);
  TORCH_CHECK(dim % NC == 0 && x.size(1) >= dim);
  TORCH_CHECK(conv_state.scalar_type() == at::kBFloat16 &&
                  conv_state.dim() == 3 && conv_state.size(1) == dim,
              "conv_state must be bf16 [blocks, dim, state_len]");
  TORCH_CHECK(weight.scalar_type() == at::kBFloat16 && weight.dim() == 2 &&
                  weight.size(1) == 4 && weight.stride(1) == 1,
              "weight must be bf16 [dim, 4]");
  TORCH_CHECK(state_idx0.scalar_type() == at::kInt &&
              num_accepted.scalar_type() == at::kInt &&
              cu_seqlens.scalar_type() == at::kInt &&
              cu_seqlens.is_contiguous() && num_accepted.is_contiguous());
  const int R = num_accepted.numel();
  TORCH_CHECK(cu_seqlens.numel() >= R + 1 && state_idx0.numel() >= R);
  const bool has_bias = bias.numel() > 0;
  if (has_bias)
    TORCH_CHECK(bias.scalar_type() == at::kBFloat16 && bias.is_contiguous() &&
                bias.numel() == dim);
  const at::cuda::OptionalCUDAGuard guard(x.device());
  auto out = torch::empty({L, dim}, x.options());
  if (L == 0 || R == 0) return out;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(dim / NC, R);
  cfg.blockDim = dim3(NC);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(
      &cfg, conv_draft_kernel,
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), (long)x.stride(0),
      dim, reinterpret_cast<const __nv_bfloat16*>(conv_state.data_ptr()),
      (long)conv_state.stride(0), (long)conv_state.stride(1),
      (long)conv_state.stride(2),
      reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr()),
      (long)weight.stride(0),
      has_bias ? reinterpret_cast<const __nv_bfloat16*>(bias.data_ptr())
               : nullptr,
      state_idx0.data_ptr<int>(), (long)state_idx0.stride(0),
      num_accepted.data_ptr<int>(), cu_seqlens.data_ptr<int>(),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr())));
  return out;
}

TORCH_LIBRARY(uno_convm, m) {
  m.def(
      "conv_draft(Tensor x, Tensor conv_state, Tensor weight, Tensor bias, "
      "Tensor state_idx0, Tensor num_accepted, "
      "Tensor cu_seqlens, int pdl=0) -> Tensor");
}

TORCH_LIBRARY_IMPL(uno_convm, CUDA, m) { m.impl("conv_draft", &conv_draft); }
