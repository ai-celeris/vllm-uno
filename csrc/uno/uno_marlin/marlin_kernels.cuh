// SPDX-License-Identifier: Apache-2.0
// Per-config kernel getters for uno_marlin. Each config's instantiations live
// in their own translation unit (marlin_cfg*.cu) so the build compiles them in
// parallel.
#pragma once
#include "marlin_pdl_template.h"

namespace pdl_marlin {

using KernelPtr = void (*)(const int4*, const int4*, int4*, int4*, const int4*,
                           const float*, const int4*, const float*, const int4*,
                           int, int, int, int, int*, bool, bool, bool, int,
                           int);

// cfg -> threads, thread_k, thread_n (vLLM's small / large batch thread
// configs; c0 is what vLLM picks at 16 rows)
struct Cfg {
  int threads, tk, tn;
};
inline Cfg cfg_of(int cfg) {
  switch (cfg) {
    case 0:
      return {256, 128, 128};
    case 1:
      return {128, 128, 64};
    case 2:
      return {128, 64, 128};
    case 3:
      return {256, 64, 256};
  }
  return {0, 0, 0};
}

// nullptr if (stages, mode, m8) was not instantiated for that config
KernelPtr kernel_c0(int stages, int mode, bool m8);
KernelPtr kernel_c1(int stages, int mode, bool m8);
KernelPtr kernel_c2(int stages, int mode, bool m8);
KernelPtr kernel_c3(int stages, int mode, bool m8);

}  // namespace pdl_marlin

// Instantiation helper for marlin_cfg*.cu
#define PDL_MARLIN_KFOR(TH, NB, KB, M8, S, P)                       \
  (&MARLIN_NAMESPACE_NAME::MarlinPdl<                               \
      vllm::kBFloat16.id(), vllm::kU4B8.id(), vllm::kBFloat16.id(), \
      vllm::kBFloat16.id(), TH, 1, NB, KB, M8, S, 8, false, P>)
// modes 0 (upstream kernel, launched without PDL), 3 (split prologue + trigger
// at start), 5 (split prologue + trigger at the first slice end)
#define PDL_MARLIN_MODES035(TH, NB, KB, M8, S)                   \
  if (stages == S) {                                             \
    if (mode == 0) return PDL_MARLIN_KFOR(TH, NB, KB, M8, S, 0); \
    if (mode == 3) return PDL_MARLIN_KFOR(TH, NB, KB, M8, S, 3); \
    if (mode == 5) return PDL_MARLIN_KFOR(TH, NB, KB, M8, S, 5); \
  }
#define PDL_MARLIN_MODES03(TH, NB, KB, M8, S)                    \
  if (stages == S) {                                             \
    if (mode == 0) return PDL_MARLIN_KFOR(TH, NB, KB, M8, S, 0); \
    if (mode == 3) return PDL_MARLIN_KFOR(TH, NB, KB, M8, S, 3); \
  }
