// SPDX-License-Identifier: Apache-2.0
// Config c2 = 128 threads, thread_k 64, thread_n 128 (the gate_up choice at 3
// blocks/SM).
#include "marlin_kernels.cuh"
namespace pdl_marlin {
KernelPtr kernel_c2(int stages, int mode, bool m8) {
  if (m8) return nullptr;
  PDL_MARLIN_MODES035(128, 8, 4, false, 4)
  PDL_MARLIN_MODES035(128, 8, 4, false, 6)
  PDL_MARLIN_MODES035(128, 8, 4, false, 8)
  return nullptr;
}
}  // namespace pdl_marlin
