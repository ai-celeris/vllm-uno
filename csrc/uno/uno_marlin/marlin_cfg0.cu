// SPDX-License-Identifier: Apache-2.0
// Config c0 = 256 threads, thread_k 128, thread_n 128 (vLLM's choice at 16
// rows).
#include "marlin_kernels.cuh"
namespace pdl_marlin {
KernelPtr kernel_c0(int stages, int mode, bool m8) {
  if (m8) {
    PDL_MARLIN_MODES03(256, 8, 8, true, 4)
    return nullptr;
  }
  PDL_MARLIN_MODES035(256, 8, 8, false, 4)
  PDL_MARLIN_MODES035(256, 8, 8, false, 6)
  return nullptr;
}
}  // namespace pdl_marlin
