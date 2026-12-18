// SPDX-License-Identifier: Apache-2.0
// LoRA-free PDL epilogues for the merged (adapter-free) Uno draft, any row
// count. They replace the gated stack's uno_fused / uno_fusedn kernels, which
// add a LoRA delta, with the same formulas at delta = 0 (uno_fused.cu header):
//   add_rmsnorm:  z = x + residual (fp32); res_out = bf16(z); y = bf16(z *
//   rsqrt(mean(z^2) + eps) * w) silu_mul:     act = bf16(silu(g) * u), g = x[:,
//   :inter], u = x[:, inter:] (bf16 inputs read as fp32)
// Both launch with programmatic stream serialisation: dependents may launch at
// once, inputs are read after griddepcontrol.wait (as the gated kernels do), so
// the following PDL Marlin GEMM can prefetch its weights. add_rmsnorm: one CTA
// (256 threads) per row; silu_mul: a 2-D grid over (column blocks of 1024,
// rows).

#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>

namespace {

constexpr int NT = 256;

__global__ void __launch_bounds__(NT)
    add_rmsnorm_kernel(const __nv_bfloat16* __restrict__ x, long ldx,
                       const __nv_bfloat16* __restrict__ res, long ldr,
                       const float* __restrict__ w, float eps, int width,
                       __nv_bfloat16* __restrict__ y,
                       __nv_bfloat16* __restrict__ res_out) {
  asm volatile("griddepcontrol.launch_dependents;");
  __shared__ float wsum[NT / 32];
  __shared__ float stot;
  const int r = blockIdx.x;
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const __nv_bfloat16* xr = x + (long)r * ldx;
  const __nv_bfloat16* rr = res + (long)r * ldr;
  float zl[24];  // width <= 24 * 2 * NT = 12288
  float sq = 0.f;
  int n = 0;
  for (int c = 2 * threadIdx.x; c < width; c += 2 * NT, ++n) {
    const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(xr + c);
    const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(rr + c);
    const float z0 = __bfloat162float(a.x) + __bfloat162float(b.x);
    const float z1 = __bfloat162float(a.y) + __bfloat162float(b.y);
    zl[2 * n] = z0;
    zl[2 * n + 1] = z1;
    sq += z0 * z0 + z1 * z1;
    *reinterpret_cast<__nv_bfloat162*>(res_out + (long)r * width + c) =
        __floats2bfloat162_rn(z0, z1);
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffff, sq, o);
  if ((threadIdx.x & 31) == 0) wsum[threadIdx.x >> 5] = sq;
  __syncthreads();
  if (threadIdx.x == 0) {
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < NT / 32; ++k) s += wsum[k];
    stot = rsqrtf(s / width + eps);
  }
  __syncthreads();
  const float s = stot;
  n = 0;
  for (int c = 2 * threadIdx.x; c < width; c += 2 * NT, ++n) {
    *reinterpret_cast<__nv_bfloat162*>(y + (long)r * width + c) =
        __floats2bfloat162_rn(zl[2 * n] * s * w[c],
                              zl[2 * n + 1] * s * w[c + 1]);
  }
}

__device__ __forceinline__ float silu(float v) {
  return v / (1.f + __expf(-v));
}

__global__ void __launch_bounds__(NT)
    silu_mul_kernel(const __nv_bfloat16* __restrict__ x, long ldx, int inter,
                    __nv_bfloat16* __restrict__ act) {
  asm volatile("griddepcontrol.launch_dependents;");
  const int r = blockIdx.y;
  const int c = (blockIdx.x * NT + threadIdx.x) * 4;
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (c >= inter) return;
  const __nv_bfloat16* xr = x + (long)r * ldx;
#pragma unroll
  for (int k = 0; k < 4; k += 2) {
    const __nv_bfloat162 g =
        *reinterpret_cast<const __nv_bfloat162*>(xr + c + k);
    const __nv_bfloat162 u =
        *reinterpret_cast<const __nv_bfloat162*>(xr + inter + c + k);
    *reinterpret_cast<__nv_bfloat162*>(act + (long)r * inter + c + k) =
        __floats2bfloat162_rn(
            silu(__bfloat162float(g.x)) * __bfloat162float(u.x),
            silu(__bfloat162float(g.y)) * __bfloat162float(u.y));
  }
}

void launch(const void* fn, dim3 grid, void** args, int64_t pdl) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = dim3(NT);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelExC(&cfg, fn, args));
}

}  // namespace

std::vector<torch::Tensor> add_rmsnorm(torch::Tensor x, torch::Tensor res,
                                       torch::Tensor w, double eps,
                                       int64_t pdl) {
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && x.dim() == 2 &&
              x.stride(1) == 1 && x.stride(0) % 2 == 0);
  TORCH_CHECK(res.scalar_type() == at::kBFloat16 && res.dim() == 2 &&
              res.stride(1) == 1 && res.stride(0) % 2 == 0);
  TORCH_CHECK(w.scalar_type() == at::kFloat && w.is_contiguous());
  const int M = x.size(0), width = x.size(1);
  TORCH_CHECK(res.size(0) == M && res.size(1) == width && w.numel() == width &&
              width % 2 == 0 && width <= 24 * 2 * NT);
  const at::cuda::OptionalCUDAGuard guard(x.device());
  auto y = torch::empty({M, width}, x.options());
  auto res_out = torch::empty({M, width}, x.options());
  if (M == 0) return {y, res_out};
  const __nv_bfloat16* xp =
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  const __nv_bfloat16* rp =
      reinterpret_cast<const __nv_bfloat16*>(res.data_ptr());
  long ldx = x.stride(0), ldr = res.stride(0);
  const float* wp = w.data_ptr<float>();
  float e = (float)eps;
  int wd = width;
  __nv_bfloat16* yp = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
  __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(res_out.data_ptr());
  void* args[] = {&xp, &ldx, &rp, &ldr, &wp, &e, &wd, &yp, &op};
  launch(reinterpret_cast<const void*>(add_rmsnorm_kernel), dim3(M), args, pdl);
  return {y, res_out};
}

torch::Tensor silu_mul(torch::Tensor x, int64_t pdl) {
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && x.dim() == 2 &&
              x.stride(1) == 1 && x.stride(0) % 4 == 0);
  const int M = x.size(0), inter = x.size(1) / 2;
  TORCH_CHECK(x.size(1) == 2 * inter && inter % 4 == 0);
  const at::cuda::OptionalCUDAGuard guard(x.device());
  auto act = torch::empty({M, inter}, x.options());
  if (M == 0) return act;
  const __nv_bfloat16* xp =
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  long ldx = x.stride(0);
  int it = inter;
  __nv_bfloat16* ap = reinterpret_cast<__nv_bfloat16*>(act.data_ptr());
  void* args[] = {&xp, &ldx, &it, &ap};
  launch(reinterpret_cast<const void*>(silu_mul_kernel),
         dim3((inter / 4 + NT - 1) / NT, M), args, pdl);
  return act;
}

TORCH_LIBRARY(uno_fusedm, m) {
  m.def(
      "add_rmsnorm(Tensor x, Tensor res, Tensor w, float eps, int pdl=1) -> "
      "Tensor[]");
  m.def("silu_mul(Tensor x, int pdl=1) -> Tensor");
}

TORCH_LIBRARY_IMPL(uno_fusedm, CUDA, m) {
  m.impl("add_rmsnorm", &add_rmsnorm);
  m.impl("silu_mul", &silu_mul);
}
