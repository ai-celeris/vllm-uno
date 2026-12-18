// SPDX-License-Identifier: Apache-2.0
// Config c3 = 256 threads, thread_k 64, thread_n 256 (vLLM's large-batch first
// choice).
#include "marlin_kernels.cuh"
namespace pdl_marlin {
KernelPtr kernel_c3(int stages, int mode, bool m8) {
  if (m8) return nullptr;
  PDL_MARLIN_MODES03(256, 16, 4, false, 4)
  PDL_MARLIN_MODES03(256, 16, 4, false, 6)
  return nullptr;
}
}  // namespace pdl_marlin
