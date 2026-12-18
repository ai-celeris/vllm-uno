// SPDX-License-Identifier: Apache-2.0
// Config c1 = 128 threads, thread_k 128, thread_n 64.
#include "marlin_kernels.cuh"
namespace pdl_marlin {
KernelPtr kernel_c1(int stages, int mode, bool m8) {
  if (m8) return nullptr;
  PDL_MARLIN_MODES035(128, 4, 8, false, 4)
  PDL_MARLIN_MODES035(128, 4, 8, false, 6)
  PDL_MARLIN_MODES035(128, 4, 8, false, 8)
  return nullptr;
}
}  // namespace pdl_marlin
