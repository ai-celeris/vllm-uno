// SPDX-License-Identifier: Apache-2.0
// Draft-only GDN causal conv update with in_proj_qkvz's LoRA delta fused in
// (Uno draft forward, <= 16 tokens per request). Replaces the addmm (qkv +=
// (mask * h) @ B_t) and vLLM's causal_conv1d_update in the draft:
//   x'_t = bf16(x_t + delta_t)                       (the addmm writes bf16)
//   y_t  = silu(bias + w0 c0 + w1 c1 + w2 c2 + w3 x'_t), then (c0, c1, c2) <-
//   (c1, c2, x'_t)
// with (c0, c1, c2) the 3 history entries of the request's conv state block
// state_idx0[r] at token offset num_accepted[r] - 1, as the update kernel reads
// them. The conv state is not written: the draft's block is scratch
// (state_tables.py), so nothing reads that write. One CTA per (64 channels,
// request), 4 warps: tensor-core delta into shared memory, then one thread per
// channel runs the 16-token convolution. PDL: the B tile is fetched before
// griddepcontrol.wait.

#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>

namespace {

constexpr int RANK = 128;
constexpr int USTR = RANK + 8;
constexpr int NC = 64;
constexpr int BSTR = NC + 8;
constexpr int MAXT = 16;

__device__ __forceinline__ void mma16816(float* c, const uint32_t* a,
                                         uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, "
      "{%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm_x4(uint32_t* r, const void* p) {
  uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(s));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t* r, const void* p) {
  uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
      : "r"(s));
}
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
  uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s),
               "l"(gmem));
}

__device__ __forceinline__ void prefetch_next(const unsigned char* pf,
                                              long pf_bytes) {
  if (pf == nullptr) return;
  const long lines = pf_bytes >> 7;
  const long nthreads = (long)gridDim.x * gridDim.y * blockDim.x;
  long i =
      ((long)blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
  for (; i < lines; i += nthreads)
    asm volatile("prefetch.global.L2::evict_last [%0];" ::"l"(pf + (i << 7)));
}

__global__ void __launch_bounds__(128) conv_lora_kernel(
    const __nv_bfloat16* __restrict__ x, long ldx,
    const __nv_bfloat16* __restrict__ h, long ldh,
    const __nv_bfloat16* __restrict__ bt, int dim,
    const __nv_bfloat16* __restrict__ mask,
    const __nv_bfloat16* __restrict__ conv_state, long cs_seq, long cs_dim,
    long cs_tok, const __nv_bfloat16* __restrict__ w, long w_dim,
    const __nv_bfloat16* __restrict__ bias, const int* __restrict__ state_idx0,
    long si_stride, const int* __restrict__ num_accepted,
    const int* __restrict__ cu_seqlens, __nv_bfloat16* __restrict__ out,
    const unsigned char* __restrict__ pf, long pf_bytes) {
  __shared__ __align__(16) __nv_bfloat16 hs[MAXT * USTR];
  __shared__ __align__(16) __nv_bfloat16 bs[RANK * BSTR];
  __shared__ float xs[MAXT][NC + 1];
  asm volatile("griddepcontrol.launch_dependents;");
  prefetch_next(pf, pf_bytes);
  const int c0 = blockIdx.x * NC, req = blockIdx.y;
  for (int i = threadIdx.x; i < RANK * NC / 8; i += blockDim.x) {
    const int k = i / (NC / 8), n8 = (i % (NC / 8)) * 8;
    cp_async16(bs + k * BSTR + n8, bt + (long)k * dim + c0 + n8);
  }
  asm volatile("cp.async.commit_group;\n" ::);
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const int bos = cu_seqlens[req];
  const int T = min(cu_seqlens[req + 1] - bos, MAXT);
  for (int i = threadIdx.x; i < MAXT * RANK / 8; i += blockDim.x) {
    const int r = i / (RANK / 8), c8 = (i % (RANK / 8)) * 8;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (r < T && __bfloat162float(mask[bos + r]) != 0.f)
      v = *reinterpret_cast<const uint4*>(h + (long)(bos + r) * ldh + c8);
    *reinterpret_cast<uint4*>(hs + r * USTR + c8) = v;
  }
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
  __syncthreads();

  // delta [16 tokens x 64 channels]: warp w owns channels [16w, 16w + 16)
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, q = lane >> 3;
  float acc[2][4] = {};
  {
    const int row = (q & 1) * 8 + (lane & 7), kc = (q >> 1) * 8;
#pragma unroll
    for (int ks = 0; ks < RANK / 16; ++ks) {
      uint32_t a[4], b[4];
      ldsm_x4(a, hs + row * USTR + ks * 16 + kc);
      ldsm_x4_t(b, bs + (ks * 16 + (q & 1) * 8 + (lane & 7)) * BSTR +
                       warp * 16 + (q >> 1) * 8);
      mma16816(acc[0], a, b[0], b[1]);
      mma16816(acc[1], a, b[2], b[3]);
    }
  }
#pragma unroll
  for (int j = 0; j < 2; ++j)
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      const int t = (lane >> 2) + 8 * hr,
                c = warp * 16 + j * 8 + 2 * (lane & 3);
      float v0 = 0.f, v1 = 0.f;
      if (t < T) {
        const __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162*>(
            x + (long)(bos + t) * ldx + c0 + c);
        v0 = __bfloat162float(
            __float2bfloat16(__bfloat162float(x2.x) + acc[j][2 * hr]));
        v1 = __bfloat162float(
            __float2bfloat16(__bfloat162float(x2.y) + acc[j][2 * hr + 1]));
      }
      xs[t][c] = v0;
      xs[t][c + 1] = v1;
    }
  __syncthreads();

  if (threadIdx.x < NC) {
    const int c = c0 + threadIdx.x;
    const int blk = state_idx0[(long)req * si_stride];
    if (blk <= 0) {
      for (int t = 0; t < T; ++t)
        out[(long)(bos + t) * dim + c] = __float2bfloat16(0.f);
      return;
    }
    const long off = num_accepted[req] - 1;
    const __nv_bfloat16* cs =
        conv_state + blk * cs_seq + c * cs_dim + off * cs_tok;
    float h0 = __bfloat162float(cs[0]), h1 = __bfloat162float(cs[cs_tok]),
          h2 = __bfloat162float(cs[2 * cs_tok]);
    const float w0 = __bfloat162float(w[c * w_dim + 0]),
                w1 = __bfloat162float(w[c * w_dim + 1]);
    const float w2 = __bfloat162float(w[c * w_dim + 2]),
                w3 = __bfloat162float(w[c * w_dim + 3]);
    const float b0 = bias != nullptr ? __bfloat162float(bias[c]) : 0.f;
    for (int t = 0; t < T; ++t) {
      const float xt = xs[t][threadIdx.x];
      const float a = b0 + w0 * h0 + w1 * h1 + w2 * h2 + w3 * xt;
      out[(long)(bos + t) * dim + c] = __float2bfloat16(a / (1.f + __expf(-a)));
      h0 = h1;
      h1 = h2;
      h2 = xt;
    }
  }
}

}  // namespace

// x: [L, >= dim] bf16 view (the qkv columns of in_proj_qkvz's output), h: [L,
// 128] view, bt: [128, dim], mask: [>= L(, 1)] bf16; conv_state: [blocks, dim,
// state_len] (any strides) bf16; weight [dim, 4] (any row stride); bias [dim]
// or empty; state_idx0: [R] (any stride, e.g. state_indices[:, 0]);
// num_accepted [R]; cu_seqlens [R + 1]. Returns y [L, dim] bf16.
torch::Tensor conv_lora(torch::Tensor x, torch::Tensor h, torch::Tensor bt,
                        torch::Tensor mask, torch::Tensor conv_state,
                        torch::Tensor weight, torch::Tensor bias,
                        torch::Tensor state_idx0, torch::Tensor num_accepted,
                        torch::Tensor cu_seqlens, int64_t pdl,
                        const std::optional<torch::Tensor>& pf) {
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && x.dim() == 2 &&
              x.stride(1) == 1 && x.stride(0) % 2 == 0);
  TORCH_CHECK(h.scalar_type() == at::kBFloat16 && h.dim() == 2 &&
                  h.size(1) == RANK && h.stride(1) == 1 &&
                  h.stride(0) % 8 == 0 &&
                  reinterpret_cast<uintptr_t>(h.data_ptr()) % 16 == 0,
              "h: [L, 128], 16-B rows");
  const int dim = bt.size(1), L = x.size(0);
  TORCH_CHECK(bt.is_contiguous() && bt.size(0) == RANK && dim % NC == 0 &&
              x.size(1) >= dim);
  TORCH_CHECK(conv_state.scalar_type() == at::kBFloat16 &&
                  conv_state.dim() == 3 && conv_state.size(1) == dim,
              "conv_state must be bf16 [blocks, dim, state_len]");
  TORCH_CHECK(weight.scalar_type() == at::kBFloat16 && weight.dim() == 2 &&
                  weight.size(0) == dim && weight.size(1) == 4 &&
                  weight.stride(1) == 1,
              "weight must be bf16 [dim, 4]");
  TORCH_CHECK(mask.scalar_type() == at::kBFloat16 && mask.is_contiguous() &&
              mask.numel() >= L);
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
  cfg.blockDim = dim3(128);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(
      &cfg, conv_lora_kernel,
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), (long)x.stride(0),
      reinterpret_cast<const __nv_bfloat16*>(h.data_ptr()), (long)h.stride(0),
      reinterpret_cast<const __nv_bfloat16*>(bt.data_ptr()), dim,
      reinterpret_cast<const __nv_bfloat16*>(mask.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(conv_state.data_ptr()),
      (long)conv_state.stride(0), (long)conv_state.stride(1),
      (long)conv_state.stride(2),
      reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr()),
      (long)weight.stride(0),
      has_bias ? reinterpret_cast<const __nv_bfloat16*>(bias.data_ptr())
               : nullptr,
      state_idx0.data_ptr<int>(), (long)state_idx0.stride(0),
      num_accepted.data_ptr<int>(), cu_seqlens.data_ptr<int>(),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
      pf.has_value() ? reinterpret_cast<const unsigned char*>(pf->data_ptr())
                     : nullptr,
      pf.has_value() ? (long)(pf->numel() * pf->element_size()) : 0L));
  return out;
}

TORCH_LIBRARY(uno_conv, m) {
  m.def(
      "conv_lora(Tensor x, Tensor h, Tensor bt, Tensor mask, Tensor "
      "conv_state, Tensor weight, Tensor bias, "
      "Tensor state_idx0, Tensor num_accepted, Tensor cu_seqlens, int pdl=0, "
      "Tensor? pf=None) -> Tensor");
}

TORCH_LIBRARY_IMPL(uno_conv, CUDA, m) { m.impl("conv_lora", &conv_lora); }
