// SPDX-License-Identifier: Apache-2.0
// uno_marlin::gemm: vLLM v0.30.0's Marlin W4A16 kernel with programmatic
// dependent launch (marlin_pdl_template.h, from
// csrc/libtorch_stable/quantization/marlin/marlin_template.h), launched with a
// per-call thread config, pipeline depth and grid (blocks per SM), for the Uno
// draft's int4 GEMMs at <= 16 rows.
//
// Supported: A bf16 [M <= 16, K], B uint4b8 GPTQ-Marlin repacked, bf16 scales
// with group 128, fp32 global reduce, no zero points / bias / act-order /
// atomic add.
//   cfg 0: 256 threads, thread_k 128, thread_n 128 (vLLM's pick at 16 rows)
//   stages 4, 6; M <= 8 too (stage 4) cfg 1: 128 threads, k 128, n 64 stages 4,
//   6, 8         cfg 2: 128 threads, k 64, n 128   stages 4, 6, 8 cfg 3: 256
//   threads, k 64, n 256      stages 4, 6 (modes 0, 3) Configs 1-3 need 8 < M
//   <= 16 (no m_block_size_8 instantiation).
// mode: 0 = upstream kernel, launched without PDL; 3 = split prologue + trigger
// at start; 5 = split prologue +
//   trigger at the first slice end. Modes 3 / 5 launch with programmatic stream
//   serialisation.
// bps: blocks per SM; grid = bps x #SMs. Must not exceed the occupancy at the
// requested smem (Marlin's serial split-K
//   reduction spins on locks, so every block of the grid has to be able to be
//   resident at once).
// smem: 0 = request the device's opt-in maximum (upstream; only with bps 1), 1
// = exactly the kernel's layout. workspace: int32 zeros, >= grid + 4 entries
// (Marlin's locks; each GEMM leaves them at 0). The stripe partition depends on
// the grid and the tile, so outputs differ from cfg 0 / bps 1 at the fp32
// summation-order level; for one (cfg, bps, stages) every mode gives bitwise
// the same output.
#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <map>
#include <mutex>
#include <tuple>

#include "marlin_kernels.cuh"

namespace {

using pdl_marlin::Cfg;
using pdl_marlin::KernelPtr;

KernelPtr select(int64_t cfg, int64_t stages, int64_t mode, bool m8) {
  switch (cfg) {
    case 0:
      return pdl_marlin::kernel_c0((int)stages, (int)mode, m8);
    case 1:
      return pdl_marlin::kernel_c1((int)stages, (int)mode, m8);
    case 2:
      return pdl_marlin::kernel_c2((int)stages, (int)mode, m8);
    case 3:
      return pdl_marlin::kernel_c3((int)stages, (int)mode, m8);
  }
  return nullptr;
}

// Bytes of the kernel's shared-memory layout for thread_m_blocks 1
// (m_block_size 16; the m8 kernel uses less), 4-bit B, 16-bit A, group 128 (<=
// thread_k), no zp: marlin_pdl_template.h's sh_b/red/bias + sh_s + sh_a, in
// int4s.
int exact_smem(const Cfg& c, int stages) {
  const int nb = c.tn / 16, kb = c.tk / 16;
  const int b_sh_stage = nb * 8 * kb;
  const int sh_b = stages * b_sh_stage;
  const int sh_red = (2 * nb + 1) * 16;
  const int sh_bias = 2 * nb;
  const int lo = sh_red < sh_b ? sh_red : sh_b,
            hi = sh_red > sh_b ? sh_red : sh_b;
  const int b_red_bias = hi > lo + sh_bias ? hi : lo + sh_bias;
  const int sh_s = stages * 2 * nb;
  const int sh_a = stages * 2 * kb * 16;
  return 16 * (b_red_bias + sh_s + sh_a);
}

int device_sms(int dev) {
  int sms = 0;
  C10_CUDA_CHECK(
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  return sms;
}

int device_max_smem(int dev) {
  int v = 0;
  C10_CUDA_CHECK(
      cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
  return v;
}

// occupancy (blocks per SM) of a kernel at a dynamic smem size; cached
// (host-side only, so capture-safe)
int blocks_per_sm(KernelPtr k, int threads, int smem) {
  static std::mutex mu;
  static std::map<std::tuple<void*, int, int>, int> cache;
  std::lock_guard<std::mutex> g(mu);
  auto key = std::make_tuple((void*)k, threads, smem);
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  int nb = 0;
  C10_CUDA_CHECK(
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k, threads, smem));
  cache[key] = nb;
  return nb;
}

void set_max_smem_attr(KernelPtr k, int max_smem) {
  static std::mutex mu;
  static std::map<void*, int> done;
  std::lock_guard<std::mutex> g(mu);
  if (done.count((void*)k)) return;
  C10_CUDA_CHECK(cudaFuncSetAttribute(
      k, cudaFuncAttributeMaxDynamicSharedMemorySize, max_smem));
  done[(void*)k] = max_smem;
}

}  // namespace

bool supported(int64_t m, int64_t n, int64_t k, int64_t cfg) {
  const Cfg c = pdl_marlin::cfg_of((int)cfg);
  if (c.threads == 0) return false;
  if (m < 1 || m > 16) return false;
  if (m <= 8 && cfg != 0) return false;
  return k % c.tk == 0 && n % c.tn == 0;
}

std::vector<int64_t> occupancy(int64_t cfg, int64_t stages, int64_t mode) {
  const Cfg c = pdl_marlin::cfg_of((int)cfg);
  KernelPtr k = select(cfg, stages, mode, false);
  TORCH_CHECK(k != nullptr, "uno_marlin: cfg ", cfg, " stages ", stages,
              " mode ", mode, " not built");
  const int dev = c10::cuda::current_device();
  set_max_smem_attr(k, device_max_smem(dev));
  const int smem = exact_smem(c, (int)stages);
  cudaFuncAttributes fa;
  C10_CUDA_CHECK(cudaFuncGetAttributes(&fa, k));
  return {blocks_per_sm(k, c.threads, smem), fa.numRegs, smem,
          (int64_t)fa.localSizeBytes};
}

torch::Tensor gemm(torch::Tensor a, torch::Tensor b_q_weight,
                   torch::Tensor b_scales, torch::Tensor workspace,
                   int64_t size_n, int64_t size_k, int64_t cfg, int64_t bps,
                   int64_t stages, int64_t mode, int64_t smem) {
  const at::cuda::OptionalCUDAGuard guard(a.device());
  const int dev = a.get_device();
  const int sms = device_sms(dev);
  const int64_t size_m = a.size(0);
  TORCH_CHECK(a.scalar_type() == at::kBFloat16 &&
                  b_scales.scalar_type() == at::kBFloat16,
              "bf16 A and scales only");
  TORCH_CHECK(a.size(1) == size_k && a.stride(1) == 1 && a.stride(0) % 8 == 0 &&
                  reinterpret_cast<uintptr_t>(a.data_ptr()) % 16 == 0,
              "A must be [M, K], row stride % 8 == 0, 16-byte aligned");
  TORCH_CHECK(supported(size_m, size_n, size_k, cfg),
              "uno_marlin: unsupported M=", size_m, " N=", size_n,
              " K=", size_k, " cfg ", cfg);
  TORCH_CHECK(b_q_weight.is_contiguous() && b_q_weight.size(0) == size_k / 16 &&
                  b_q_weight.size(1) == size_n * 2,
              "B must be the Marlin repack of a uint4b8 [K, N] weight");
  TORCH_CHECK(b_scales.is_contiguous() && b_scales.dim() == 2 &&
                  b_scales.size(0) == size_k / 128 &&
                  b_scales.size(1) == size_n,
              "scales must be [K / 128, N] (group 128)");
  TORCH_CHECK(mode == 0 || mode == 3 || mode == 5, "mode 0, 3 or 5");
  TORCH_CHECK(bps >= 1 && (smem == 1 || bps == 1),
              "bps >= 1; bps > 1 needs smem 1 (exact)");
  const bool m8 = size_m <= 8;
  KernelPtr kernel = select(cfg, stages, mode, m8);
  TORCH_CHECK(kernel != nullptr, "uno_marlin: cfg ", cfg, " stages ", stages,
              " mode ", mode, " m8 ", m8, " not built");
  const Cfg c = pdl_marlin::cfg_of((int)cfg);
  const int grid = (int)bps * sms;
  TORCH_CHECK(
      workspace.scalar_type() == at::kInt && workspace.numel() >= grid + 4,
      "workspace: int32 zeros, >= grid + 4 = ", grid + 4);
  const int max_smem = device_max_smem(dev);
  set_max_smem_attr(kernel, max_smem);
  const int need = exact_smem(c, (int)stages);
  TORCH_CHECK(need <= max_smem - 512, "pipeline does not fit");
  const int dyn_smem = smem == 0 ? max_smem : need;
  const int occ = blocks_per_sm(kernel, c.threads, dyn_smem);
  TORCH_CHECK(occ >= bps, "uno_marlin: occupancy ", occ, " < ", bps,
              " blocks per SM (cfg ", cfg, " stages ", stages, ")");

  auto out = torch::empty({size_m, size_n}, a.options());
  // fp32 reduce buffer: Marlin indexes it by locks_off (< grid + 4, margin),
  // c_size = 16 * thread_n floats per slot
  auto c_tmp = torch::empty({(int64_t)(grid + 4) * 16 * c.tn},
                            a.options().dtype(at::kFloat));
  auto empty_f = torch::empty({0}, a.options().dtype(at::kFloat));
  auto empty_h = torch::empty({0}, a.options());

  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3(grid);
  lc.blockDim = dim3(c.threads);
  lc.dynamicSmemBytes = dyn_smem;
  lc.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = mode != 0 ? 1 : 0;
  lc.attrs = attr;
  lc.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(
      &lc, kernel, reinterpret_cast<const int4*>(a.data_ptr()),
      reinterpret_cast<const int4*>(b_q_weight.data_ptr()),
      reinterpret_cast<int4*>(out.data_ptr()),
      reinterpret_cast<int4*>(c_tmp.data_ptr()),
      reinterpret_cast<const int4*>(empty_h.data_ptr()),
      reinterpret_cast<const float*>(empty_f.data_ptr()),
      reinterpret_cast<const int4*>(b_scales.data_ptr()),
      reinterpret_cast<const float*>(empty_f.data_ptr()),
      reinterpret_cast<const int4*>(empty_h.data_ptr()), (int)size_m,
      (int)size_n, (int)size_k, (int)a.stride(0),
      reinterpret_cast<int*>(workspace.data_ptr()), false, false, true,
      dyn_smem, 0));
  return out;
}

TORCH_LIBRARY(uno_marlin, m) {
  m.def(
      "gemm(Tensor a, Tensor b_q_weight, Tensor b_scales, Tensor workspace, "
      "int size_n, int size_k, int cfg, "
      "int bps, int stages, int mode, int smem) -> Tensor");
  m.def("supported(int m, int n, int k, int cfg) -> bool", &supported);
  m.def("occupancy(int cfg, int stages, int mode) -> int[]", &occupancy);
}
TORCH_LIBRARY_IMPL(uno_marlin, CUDA, m) { m.impl("gemm", &gemm); }
