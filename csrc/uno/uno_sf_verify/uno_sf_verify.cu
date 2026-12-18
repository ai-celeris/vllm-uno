/*
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright contributors to the vLLM project
 * Modified by Celeris in 2026 to add the Uno state-free GDN verify kernels.
 */

#include <cstdint>
#include <string>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

namespace {

template <typename StateT>
__device__ __forceinline__ void cp_async_16b(StateT* smem_ptr,
                                             const StateT* gmem_ptr) {
  const uint32_t smem_addr =
      static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
               :
               : "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::);
}

__device__ __forceinline__ void cp_async_wait_all() {
  asm volatile("cp.async.wait_all;\n" ::: "memory");
}

template <typename StateT, int ChunkV, int DimK, int Stages>
__device__ __forceinline__ void copy_state_chunk(StateT* shared_state,
                                                 const StateT* state, int chunk,
                                                 int thread, int threads) {
  constexpr int kElementsPerCopy = 16 / sizeof(StateT);
  constexpr int kCopiesPerChunk = ChunkV * DimK / kElementsPerCopy;
  const int stage = chunk % Stages;
  for (int copy = thread; copy < kCopiesPerChunk; copy += threads) {
    const int element = copy * kElementsPerCopy;
    cp_async_16b(shared_state + stage * ChunkV * DimK + element,
                 state + chunk * ChunkV * DimK + element);
  }
  cp_async_commit();
}

template <typename StateT>
__device__ __forceinline__ float4 load_state4(const StateT* state);

template <>
__device__ __forceinline__ float4 load_state4<float>(const float* state) {
  return *reinterpret_cast<const float4*>(state);
}

template <>
__device__ __forceinline__ float4
load_state4<__nv_bfloat16>(const __nv_bfloat16* state) {
  const __nv_bfloat162 lo = *reinterpret_cast<const __nv_bfloat162*>(state);
  const __nv_bfloat162 hi = *reinterpret_cast<const __nv_bfloat162*>(state + 2);
  return make_float4(__bfloat162float(lo.x), __bfloat162float(lo.y),
                     __bfloat162float(hi.x), __bfloat162float(hi.y));
}

template <typename StateT>
__device__ __forceinline__ void store_state4(StateT* state, float4 value);

template <>
__device__ __forceinline__ void store_state4<float>(float* state,
                                                    float4 value) {
  *reinterpret_cast<float4*>(state) = value;
}

template <>
__device__ __forceinline__ void store_state4<__nv_bfloat16>(
    __nv_bfloat16* state, float4 value) {
  *reinterpret_cast<__nv_bfloat162*>(state) =
      __floats2bfloat162_rn(value.x, value.y);
  *reinterpret_cast<__nv_bfloat162*>(state + 2) =
      __floats2bfloat162_rn(value.z, value.w);
}

constexpr int kDimK = 128;
constexpr int kDimV = 128;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kChunkV = 32;
constexpr int kNumChunks = kDimV / kChunkV;
constexpr int kRowsPerWarp = kChunkV / kWarps;
constexpr int kMaxMtpTokens = 17;
constexpr int kDtBiasFloat32 = 0;
constexpr int kDtBiasBFloat16 = 1;
constexpr int kDtBiasFloat16 = 2;

struct GdnDecodeStrides {
  int64_t mixed_row;
  int64_t a_row;
  int64_t b_row;
  int64_t gate_row;
  int64_t state_slot;
};

__device__ __forceinline__ float sigmoid_fast(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float silu_fast(float x) {
  return x * sigmoid_fast(x);
}

__device__ __forceinline__ float softplus_fast(float x) {
  return x > 20.0f ? x : log1pf(__expf(x));
}

__device__ __forceinline__ float load_dt_bias(const void* dt_bias, int head,
                                              int dt_bias_type) {
  if (dt_bias_type == kDtBiasBFloat16) {
    return __bfloat162float(static_cast<const __nv_bfloat16*>(dt_bias)[head]);
  }
  if (dt_bias_type == kDtBiasFloat16) {
    return __half2float(static_cast<const __half*>(dt_bias)[head]);
  }
  return static_cast<const float*>(dt_bias)[head];
}

__device__ __forceinline__ float warp_reduce_sum(float value) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_xor_sync(0xffffffffu, value, offset);
  }
  return value;
}

struct Sum2 {
  float x;
  float y;
};

__device__ __forceinline__ Sum2 warp_reduce_sum_pair(float x, float y) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    x += __shfl_xor_sync(0xffffffffu, x, offset);
    y += __shfl_xor_sync(0xffffffffu, y, offset);
  }
  return {x, y};
}

#include <cstdio>
#include <cstdlib>
#include <type_traits>
// ---------------------------------------------------------------------------------------------------------------
// Uno state-free GDN verify. Everything above this line is vLLM's fused GDN
// decode helpers, from csrc/libtorch_stable/gdn/fused_gdn_decode_kernel.cu
// (v0.30.0). "The split spec-decode kernel" below is that file's
// gdn_decode_post_conv_mtp_kernel run with each value head split over 4 blocks
// (one 32-row chunk each) and up to 17 tokens per request. Op namespace
// UNO_SF_VERIFY_LIB (default uno_sf_verify, which the speculator calls).
//   - gdn_tree7_sf verifies the target's tree rows (chain rows, then the
//   request's L sibling leaves) without
//     per-token state stores: it writes a replay record per chain row instead,
//     and tree_commit_sf replays the accepted rows into the request's state
//     page.
//   - gdn_chain_kernel<VPK, RPT, MINB> (after tree_commit_sf_kernel): the L = 0
//   chain verify with 8-lane row
//     groups (design note at the kernel), bit-identical outputs and records by
//     construction.
//   - gdn_tree7_sf's dispatch: num_leaves == 0 and num_chain_rows <= 8 *
//   requests -> gdn_chain with the
//     configuration the request count picks (chain_rule), else
//     gdn_tree7_sf_kernel. VLLM_UNO_CHAIN_KERNEL=0 forces gdn_tree7_sf_kernel,
//     VLLM_UNO_CHAIN_RULE overrides the rule (both read once per process).
//   - gdn_tree7_sf(..., skip_norm): skip_norm = 1 skips the gated-norm launch
//   (the mixed prefill+spec path's stock code
//     applies its own norm to every row afterwards); output_gate / norm_weight
//     are then not read.
//
// gdn_tree7_sf_kernel is the sibling-leaf tree verify with the lines marked
// "SF:" changed: the per-row recurrent-state stores are gone, and the chain
// rows' replay records are written instead. Every arithmetic statement is
// unchanged, so with L = 0 the outputs are the split spec-decode kernel's bit
// for bit.
//
// Replay record (vLLM PR #59366's layout idea, per chain row t of request r at
// record row r*17 + t):
//   rec_k[row, key_head, 0:128]     the l2-normalised k the step used (fp32)
//   rec_delta[row, value_head, 0:128] delta = (v - (S*decay) k) * beta (fp32),
//   as the step computed it rec_dec[row, value_head]        decay = exp(g), the
//   float the step multiplied the state by
// The chain step compiles to (SASS of the tree verify kernel with 3 value heads
// per key head):
//   hd = FMUL(h, decay); h' = FFMA(k, delta, hd)
// so the commit's replay  h' = __fmaf_rn(k, delta, __fmul_rn(h, decay))  is
// bit-identical by construction
// (#59366: "the kernel's update (h *= decay, then h += k * delta as one FMA) is
// the commit's fma(c, k, h * decay)"). The accepted leaf's state is the
// leaf-hit commit's arithmetic (leaf_dots_rs on the replayed S_j).
// ---------------------------------------------------------------------------------------------------------------
#ifndef UNO_SF_VERIFY_LIB
  #define UNO_SF_VERIFY_LIB uno_sf_verify
#endif
#ifndef UNO_CHAIN_RULE_DEFAULT
  #define UNO_CHAIN_RULE_DEFAULT "1-64:14"
#endif

constexpr int kMaxLeaves = 8;

struct TreeLeafArgs {
  int num_leaves;  // L, 0..kMaxLeaves (0 = the split spec-decode kernel
                   // exactly)
  int leaf_row0;   // first leaf row (= number of chain rows N) in mixed_qkv / a
                   // / b / out / output_gate
  // conv (the chain's causal_conv1d_update has already run, in place, on rows
  // [0, N))
  const __nv_bfloat16* conv_state;  // [blocks, dim, state_len] (strides below)
  int64_t cs_seq, cs_dim, cs_tok;
  const __nv_bfloat16* conv_w;  // [dim, width=4]
  int64_t w_dim, w_width;
  const __nv_bfloat16* conv_bias;  // [dim] or nullptr
  // saves for the leaf-hit commit (all nullable)
  __nv_bfloat16* save_x;  // [n*L, conv_dim] pre-conv leaf input
  float*
      save_k;  // [n*L, H, 128] l2-normalised leaf k (fp32, as the step uses it)
  __nv_bfloat16* save_v;  // [n*L, HV, 128] post-conv leaf v
  float* save_gb;         // [n*L, HV, 2] (decay, beta)
  int* save_slots;  // [n, L + 2]: state slots of chain rows 0..L, then the conv
                    // block
  __nv_bfloat16* debug_post;  // unused here
  int mode;                   // unused here
};

// The snapshot-free extras (all pointers are this layer's slices; nullable
// unless stated).
struct SfArgs {
  float* rec_k;  // [R*17, H, 128]   chain-row k (fp32), record row = request *
                 // 17 + t      (required)
  float* rec_delta;  // [R*17, HV, 128]  chain-row delta (fp32) (required)
  float* rec_dec;  // [R*17, HV]       chain-row decay exp(g) (fp32) (required)
  int* sf_slots;   // [R, 17 + 2]      [source slot, width, state_indices[r,
                   // 0..16] (0 beyond width)] (required)
  float* s0_copy;  // [R, HV, 128, 128] check mode: the source state as read
                   // (nullable)
  int src_col0;    // 1: source slot = state_indices[r, 0] (2-page layout, stage
                   // B); 0: [r, accepted - 1] (one page per token)
  int zero_leaf_slots;  // 1: save_slots[r, 0..num_leaves] := 0 (tree_commit2's
                        // GDN part becomes a no-op; its conv
                        //    and K/V copies still read save_slots[r, L + 1] =
                        //    conv block); 0: the slots
};

constexpr int kSfSlotsW = kMaxMtpTokens + 2;

// ---- the split spec-decode kernel's gated RMSNorm epilogue, over an explicit
// row count (chain + leaf rows).
template <bool SigmoidGate>
__global__ void tree_norm_gate_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ output_gate,
    const void* __restrict__ norm_weight, bool norm_weight_is_bf16,
    int num_tokens, int HV, float norm_eps, int64_t gate_row) {
  const int item = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (item >= num_tokens * HV) {
    return;
  }
  const int token = item / HV;
  const int value_head = item % HV;
  const int64_t row = (static_cast<int64_t>(token) * HV + value_head) * kDimV;
  float output_values[4];
  float sum_square = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int value = lane + i * 32;
    output_values[i] = __bfloat162float(out[row + value]);
    sum_square += output_values[i] * output_values[i];
  }
  sum_square = warp_reduce_sum(sum_square);
  if (sum_square == 0.0f) {
    return;
  }
  const float rstd = rsqrtf(sum_square / static_cast<float>(kDimV) + norm_eps);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int value = lane + i * 32;
    const float gate_input =
        __bfloat162float(output_gate[static_cast<int64_t>(token) * gate_row +
                                     value_head * kDimV + value]);
    const float gate =
        SigmoidGate ? sigmoid_fast(gate_input) : silu_fast(gate_input);
    const float weight =
        norm_weight_is_bf16
            ? __bfloat162float(
                  static_cast<const __nv_bfloat16*>(norm_weight)[value])
            : static_cast<const float*>(norm_weight)[value];
    out[row + value] =
        __float2bfloat16(output_values[i] * rstd * weight * gate);
  }
}

// ---- leaf math (the same function as uno_tree.cu's leaf_dots_rs)
// Leaf j from S_j with 10 shuffles: out_r = ld * (S_j q')_r + delta_r *
// (k'.q'), delta_r = (v_r - ld * (S_j k')_r) * beta (k', q' the leaf's
// normalised k and scaled q). The two row dots of a warp's 4 rows are reduced
// together by a reduce-scatter (xor 16: 4 shuffles, xor 8: 2, xor 4: 1, then
// xor 2 and xor 1 inside each lane quad) and paired by one more shuffle. Lane L
// ends with (hk, hq) of row r = 2 * bit4(L) + bit3(L). Not bitwise equal to a
// chain row (fp32 summation order); the commit uses this same function, so the
// committed delta is the leaf output's.
__device__ __forceinline__ void leaf_dots_rs(const float (&h)[kRowsPerWarp][4],
                                             const float (&lk)[4],
                                             const float (&lq)[4], int lane,
                                             float& hk_out, float& hq_out) {
  float v[8];
#pragma unroll
  for (int r = 0; r < kRowsPerWarp; ++r) {
    float x = 0.0f, y = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      x = __fmaf_rn(h[r][i], lk[i], x);
      y = __fmaf_rn(h[r][i], lq[i], y);
    }
    v[2 * r] = x;
    v[2 * r + 1] = y;
  }
  const bool b4 = (lane & 16) != 0, b3 = (lane & 8) != 0, b2 = (lane & 4) != 0;
  float w4[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float send = b4 ? v[i] : v[i + 4];
    const float keep = b4 ? v[i + 4] : v[i];
    w4[i] = __fadd_rn(keep, __shfl_xor_sync(0xffffffffu, send, 16));
  }
  float w2[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const float send = b3 ? w4[i] : w4[i + 2];
    const float keep = b3 ? w4[i + 2] : w4[i];
    w2[i] = __fadd_rn(keep, __shfl_xor_sync(0xffffffffu, send, 8));
  }
  float w1;
  {
    const float send = b2 ? w2[0] : w2[1];
    const float keep = b2 ? w2[1] : w2[0];
    w1 = __fadd_rn(keep, __shfl_xor_sync(0xffffffffu, send, 4));
  }
  w1 = __fadd_rn(w1, __shfl_xor_sync(0xffffffffu, w1, 2));
  w1 = __fadd_rn(w1, __shfl_xor_sync(0xffffffffu, w1, 1));
  const float other = __shfl_xor_sync(0xffffffffu, w1, 4);
  hk_out = b2 ? other : w1;
  hq_out = b2 ? w1 : other;
}

// ---- gdn_tree7_sf: the sibling-leaf tree verify, "SF:" lines changed.
template <typename StateT, int ValueHeadsPerKeyHead>
__global__ __launch_bounds__(kThreads, 3) void gdn_tree7_sf_kernel(
    const __nv_bfloat16* __restrict__ mixed_qkv,
    const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b,
    const float* __restrict__ a_log, const void* __restrict__ dt_bias,
    const int* __restrict__ state_indices, const int* __restrict__ cu_seqlens,
    const int* __restrict__ num_accepted_tokens, StateT* __restrict__ state,
    __nv_bfloat16* __restrict__ out, int H, int HV, int state_indices_width,
    int dt_bias_type, float scale, GdnDecodeStrides strides, TreeLeafArgs la,
    SfArgs sf) {  // SF: + sf
  const int request = blockIdx.x;
  const int value_head = blockIdx.y;
  const int chunk = blockIdx.z;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int bos = cu_seqlens[request];
  const int eos = cu_seqlens[request + 1];
  const int num_tokens = eos - bos;
  const int L = la.num_leaves;
  const int num_leaves =
      num_tokens - 1 < L ? (num_tokens - 1 > 0 ? num_tokens - 1 : 0) : L;
  const int leaf_base = la.leaf_row0 + request * L;
  const bool slots_owner =
      value_head == 0 && chunk == 0;  // SF: the block that writes sf_slots
  if (num_tokens <= 0) {
    if (slots_owner &&
        tid == 0) {  // SF: a padded request: the commit must see no source
      sf.sf_slots[request * kSfSlotsW + 0] = 0;
    }
    return;
  }
  const int accepted = num_accepted_tokens[request];
  const int source_slot =
      sf.src_col0
          ? state_indices[request * state_indices_width +
                          0]  // SF: stage B (2-page layout)
          : (accepted > 0 && accepted <= state_indices_width
                 ? state_indices[request * state_indices_width + accepted - 1]
                 : 0);
  if (slots_owner) {  // SF: [source, width, state_indices row] for the commit
    for (int t = tid; t < kSfSlotsW; t += kThreads) {
      int v = 0;
      if (t == 0) {
        v = (source_slot <= 0 || num_tokens > kMaxMtpTokens) ? 0 : source_slot;
      } else if (t == 1) {
        v = state_indices_width;
      } else if (t - 2 < state_indices_width) {
        v = state_indices[request * state_indices_width + (t - 2)];
      }
      sf.sf_slots[request * kSfSlotsW + t] = v;
    }
  }
  if (source_slot <= 0 || num_tokens > kMaxMtpTokens) {
    for (int linear = tid; linear < (num_tokens + L) * kChunkV;
         linear += kThreads) {
      const int u = linear / kChunkV;
      const int token = u < num_tokens ? bos + u : leaf_base + (u - num_tokens);
      const int value = chunk * kChunkV + linear % kChunkV;
      out[(static_cast<int64_t>(token) * HV + value_head) * kDimV + value] =
          __float2bfloat16(0.0f);
    }
    return;
  }
  const int key_head = value_head / ValueHeadsPerKeyHead;
  constexpr int kRows7 = kMaxMtpTokens + kMaxLeaves;
  __shared__ StateT shared_state[kChunkV][kDimK];
  __shared__ __align__(16) float shared_q[kRows7][kDimK];
  __shared__ __align__(16) float shared_k[kRows7][kDimK];
  __shared__ __nv_bfloat16 shared_v[kRows7][kChunkV];
  __shared__ float shared_decay[kRows7];
  __shared__ float shared_beta[kRows7];
  __shared__ float shared_qk[kMaxLeaves];
  __shared__ float
      shared_delta[kMaxMtpTokens]
                  [kChunkV];  // SF: chain deltas of this block's 32 value rows

  StateT* source_state =
      state + static_cast<int64_t>(source_slot) * strides.state_slot +
      value_head * kDimV * kDimK;
  copy_state_chunk<StateT, kChunkV, kDimK, 1>(&shared_state[0][0], source_state,
                                              chunk, tid, kThreads);

  const bool writes_qk = chunk == 0 && value_head % ValueHeadsPerKeyHead == 0;
  const int64_t rec_row0 = static_cast<int64_t>(request) * kMaxMtpTokens;  // SF
  for (int u = warp; u < num_tokens + num_leaves; u += kWarps) {
    const bool is_leaf = u >= num_tokens;
    const int j = u - num_tokens;
    const int srow = is_leaf ? kMaxMtpTokens + j : u;
    const int token = is_leaf ? leaf_base + j : bos + u;
    const int64_t mixed_base = static_cast<int64_t>(token) * strides.mixed_row;
    float q_values[4];
    float k_values[4];
    float q_square = 0.0f;
    float k_square = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int dim = lane + i * 32;
      q_values[i] =
          __bfloat162float(mixed_qkv[mixed_base + key_head * kDimK + dim]);
      k_values[i] = __bfloat162float(
          mixed_qkv[mixed_base + H * kDimK + key_head * kDimK + dim]);
      q_square += q_values[i] * q_values[i];
      k_square += k_values[i] * k_values[i];
    }
    shared_v[srow][lane] =
        mixed_qkv[mixed_base + 2 * H * kDimK + value_head * kDimV +
                  chunk * kChunkV + lane];
    if (is_leaf && la.save_v != nullptr) {
      la.save_v[(static_cast<int64_t>(request * L + j) * HV + value_head) *
                    kDimV +
                chunk * kChunkV + lane] = shared_v[srow][lane];
    }
    const Sum2 qk_sums = warp_reduce_sum_pair(q_square, k_square);
    const float q_scale = __shfl_sync(
        0xffffffffu, lane == 0 ? rsqrtf(qk_sums.x + 1.0e-6f) * scale : 0.0f, 0);
    const float k_scale = __shfl_sync(
        0xffffffffu, lane == 0 ? rsqrtf(qk_sums.y + 1.0e-6f) : 0.0f, 0);
    float qk_part = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int dim = lane + i * 32;
      shared_q[srow][dim] = q_values[i] * q_scale;
      shared_k[srow][dim] = k_values[i] * k_scale;
      qk_part =
          __fmaf_rn(q_values[i] * q_scale, k_values[i] * k_scale, qk_part);
      if (is_leaf && writes_qk && la.save_k != nullptr) {
        la.save_k[(static_cast<int64_t>(request * L + j) * H + key_head) *
                      kDimK +
                  dim] = k_values[i] * k_scale;
      }
      if (!is_leaf &&
          writes_qk) {  // SF: chain-row k record (the value shared_k holds)
        sf.rec_k[((rec_row0 + u) * H + key_head) * kDimK + dim] =
            k_values[i] * k_scale;
      }
    }
    if (is_leaf) {
      qk_part = warp_reduce_sum(qk_part);
    }
    if (lane == 0) {
      const float a_value = __bfloat162float(
          a[static_cast<int64_t>(token) * strides.a_row + value_head]);
      const float b_value = __bfloat162float(
          b[static_cast<int64_t>(token) * strides.b_row + value_head]);
      const float g = -__expf(a_log[value_head]) *
                      softplus_fast(a_value + load_dt_bias(dt_bias, value_head,
                                                           dt_bias_type));
      shared_decay[srow] = __expf(g);
      shared_beta[srow] = sigmoid_fast(b_value);
      if (is_leaf) {
        shared_qk[j] = qk_part;
        if (chunk == 0 && la.save_gb != nullptr) {
          const int64_t row = static_cast<int64_t>(request * L + j);
          la.save_gb[(row * HV + value_head) * 2 + 0] = shared_decay[srow];
          la.save_gb[(row * HV + value_head) * 2 + 1] = shared_beta[srow];
        }
      } else if (chunk == 0) {  // SF: chain-row decay record (the float the
                                // step multiplies by)
        sf.rec_dec[(rec_row0 + u) * HV + value_head] = shared_decay[srow];
      }
    }
  }
  if (num_leaves > 0 && la.save_slots != nullptr && value_head == 0 &&
      chunk == 0) {
    for (int t = tid; t <= num_leaves; t += kThreads) {
      la.save_slots[request * (L + 2) + t] =
          sf.zero_leaf_slots ? 0
                             : state_indices[request * state_indices_width +
                                             t];  // SF: zero_leaf_slots
    }
    if (tid == 0) {
      la.save_slots[request * (L + 2) + L + 1] =
          state_indices[request * state_indices_width + 0];
    }
  }
  cp_async_wait_all();
  __syncthreads();
  if (sf.s0_copy !=
      nullptr) {  // SF: check mode, the source state chunk as read
    float* dst0 = sf.s0_copy +
                  ((static_cast<int64_t>(request) * HV + value_head) * kDimV +
                   chunk * kChunkV) *
                      kDimK;
    for (int e = tid * 4; e < kChunkV * kDimK; e += kThreads * 4) {
      *reinterpret_cast<float4*>(dst0 + e) =
          load_state4(&shared_state[0][0] + e);
    }
  }

  const int k_base = lane * 4;
  int rows[kRowsPerWarp];
#pragma unroll
  for (int row = 0; row < kRowsPerWarp; ++row) {
    rows[row] = warp + row * kWarps;
  }
  float h[kRowsPerWarp][4];
#pragma unroll
  for (int row = 0; row < kRowsPerWarp; ++row) {
    const float4 state_value = load_state4(&shared_state[rows[row]][k_base]);
    h[row][0] = state_value.x;
    h[row][1] = state_value.y;
    h[row][2] = state_value.z;
    h[row][3] = state_value.w;
  }
  const int my_r = ((lane >> 4) & 1) * 2 + ((lane >> 3) & 1);
  for (int t = 0; t < num_tokens; ++t) {
    // ---- the split spec-decode kernel's chain step, verbatim
    const float4 q4 = *reinterpret_cast<const float4*>(&shared_q[t][k_base]);
    const float4 k4 = *reinterpret_cast<const float4*>(&shared_k[t][k_base]);
    const float q_values[4] = {q4.x, q4.y, q4.z, q4.w};
    const float k_values[4] = {k4.x, k4.y, k4.z, k4.w};
    float dot_hk[kRowsPerWarp] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int row = 0; row < kRowsPerWarp; ++row) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        h[row][i] *= shared_decay[t];
        dot_hk[row] += h[row][i] * k_values[i];
      }
    }
    const Sum2 dot_hk_01 = warp_reduce_sum_pair(dot_hk[0], dot_hk[1]);
    const Sum2 dot_hk_23 = warp_reduce_sum_pair(dot_hk[2], dot_hk[3]);
    const float reduced_hk[kRowsPerWarp] = {dot_hk_01.x, dot_hk_01.y,
                                            dot_hk_23.x, dot_hk_23.y};
    float dot_hq[kRowsPerWarp] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int row = 0; row < kRowsPerWarp; ++row) {
      const float delta =
          (__bfloat162float(shared_v[t][rows[row]]) - reduced_hk[row]) *
          shared_beta[t];
      if (lane == 0) {  // SF: stash the delta (every lane holds the same value)
        shared_delta[t][rows[row]] = delta;
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        h[row][i] += k_values[i] * delta;
        dot_hq[row] += h[row][i] * q_values[i];
      }
    }
    const Sum2 dot_hq_01 = warp_reduce_sum_pair(dot_hq[0], dot_hq[1]);
    const Sum2 dot_hq_23 = warp_reduce_sum_pair(dot_hq[2], dot_hq[3]);
    const int token = bos + t;
    if (lane == 0) {
      const int64_t base =
          (static_cast<int64_t>(token) * HV + value_head) * kDimV +
          chunk * kChunkV;
      out[base + rows[0]] = __float2bfloat16(dot_hq_01.x);
      out[base + rows[1]] = __float2bfloat16(dot_hq_01.y);
      out[base + rows[2]] = __float2bfloat16(dot_hq_23.x);
      out[base + rows[3]] = __float2bfloat16(dot_hq_23.y);
    }
    // SF: no per-row recurrent-state store (the stock kernel stores h into
    // state_indices[r, t] here)
    // ---- leaf t from S_t (= h now)
    if (t < num_leaves) {
      const int lu = kMaxMtpTokens + t;
      const float4 lq4 =
          *reinterpret_cast<const float4*>(&shared_q[lu][k_base]);
      const float4 lk4 =
          *reinterpret_cast<const float4*>(&shared_k[lu][k_base]);
      const float lq[4] = {lq4.x, lq4.y, lq4.z, lq4.w};
      const float lk[4] = {lk4.x, lk4.y, lk4.z, lk4.w};
      float hk, hq;
      leaf_dots_rs(h, lk, lq, lane, hk, hq);
      if ((lane & 7) == 4) {
        const float ld = shared_decay[lu];
        const int vrow = rows[my_r];
        const float delta = __fmul_rn(
            __fsub_rn(__bfloat162float(shared_v[lu][vrow]), __fmul_rn(ld, hk)),
            shared_beta[lu]);
        const float o = __fmaf_rn(delta, shared_qk[t], __fmul_rn(ld, hq));
        out[(static_cast<int64_t>(leaf_base + t) * HV + value_head) * kDimV +
            chunk * kChunkV + vrow] = __float2bfloat16(o);
      }
    }
  }
  // SF: the chain deltas of this block's 32 value rows, coalesced
  __syncthreads();
  for (int e = tid; e < num_tokens * kChunkV; e += kThreads) {
    const int t = e / kChunkV;
    const int c = e % kChunkV;
    sf.rec_delta[((rec_row0 + t) * HV + value_head) * kDimV + chunk * kChunkV +
                 c] = shared_delta[t][c];
  }
}

// ---- tree_commit_sf: after tree_accept, for every (layer, request): replay
// the accepted chain rows from the source state with the records, then (on a
// leaf hit j) the leaf step with the leaf-hit commit's arithmetic, and write
// the result once. Replay rows: hit j >= 0: chain rows 0..j then leaf j
// (num_sampled = j + 2); else rows 0..num_sampled-1. Destination: inplace ? the
// source slot (stage B, 2-page layout) : state_indices[r, j + 1 or num_sampled
// - 1] (the page the next round reads in the per-token page layout, stage A,
// with its num_accepted semantics). Check mode reads the source from
// s0_override and writes to dst_override instead of the pool.
struct SfCommitArgs {
  const int64_t*
      state_ptrs;       // [num_layers] fp32 state pools [slots, HV, 128, 128]
  int64_t state_slot;   // slot stride (elements), same for every layer
  const int* sf_slots;  // [num_layers, R, 19]
  const float* rec_k;   // [num_layers, R*17, H, 128]
  const float* rec_delta;  // [num_layers, R*17, HV, 128]
  const float* rec_dec;    // [num_layers, R*17, HV]
  const float* leaf_k;     // [num_layers, R*L, H, 128]  (gdn_tree7_sf's save_k)
  const __nv_bfloat16* leaf_v;  // [num_layers, R*L, HV, 128] (save_v)
  const float* leaf_gb;         // [num_layers, R*L, HV, 2]  (save_gb)
  const int* hit;            // [n] leaf index accepted at the first miss, or -1
  const int* num_sampled;    // [n] tokens committed this round (after
                             // tree_accept); <= 0: skip
  const float* s0_override;  // [num_layers, R, HV, 128, 128] or nullptr
  float* dst_override;       // [num_layers, R, HV, 128, 128] or nullptr
  int n, L, H, HV, num_layers, R, inplace;
};

template <int CPB>
__global__ __launch_bounds__(kThreads) void tree_commit_sf_kernel(
    SfCommitArgs c) {
  constexpr int kGroupsZ = kNumChunks / CPB;
  const int bid = blockIdx.x;
  const int zg = bid % kGroupsZ;
  const int value_head = (bid / kGroupsZ) % c.HV;
  const int lr = bid / (kGroupsZ * c.HV);
  const int layer = lr / c.n;
  const int request = lr % c.n;
  const int committed = c.num_sampled[request];
  if (committed <= 0) {
    return;
  }
  const int j = c.hit[request];
  const int nchain = j >= 0 ? j + 1 : committed;
  const int dcol = j >= 0 ? j + 1 : committed - 1;
  if (nchain > kMaxMtpTokens || (j >= 0 && j >= c.L)) {
    return;
  }
  const int* ss =
      c.sf_slots + (static_cast<int64_t>(layer) * c.R + request) * kSfSlotsW;
  const int src = ss[0];
  const int width = ss[1];
  const int dst =
      c.inplace ? src
                : (dcol < width && dcol < kMaxMtpTokens ? ss[2 + dcol] : 0);
  if (src <= 0 || (dst <= 0 && c.dst_override == nullptr)) {
    return;
  }
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int key_head = value_head / (c.HV / c.H);
  const int64_t head_off = static_cast<int64_t>(value_head) * kDimV * kDimK;
  const int64_t own =
      (static_cast<int64_t>(layer) * c.R + request) * c.HV * kDimV * kDimK +
      head_off;
  float* pool = reinterpret_cast<float*>(c.state_ptrs[layer]);
  const float* s_src =
      c.s0_override != nullptr
          ? c.s0_override + own
          : pool + static_cast<int64_t>(src) * c.state_slot + head_off;
  float* s_dst =
      c.dst_override != nullptr
          ? c.dst_override + own
          : pool + static_cast<int64_t>(dst) * c.state_slot + head_off;
  const int64_t rec_row0 =
      (static_cast<int64_t>(layer) * c.R + request) * kMaxMtpTokens;
  const int k_base = lane * 4;
  int rows[kRowsPerWarp];
#pragma unroll
  for (int r = 0; r < kRowsPerWarp; ++r) {
    rows[r] = warp + r * kWarps;
  }
#pragma unroll
  for (int ci = 0; ci < CPB; ++ci) {
    const int chunk = zg * CPB + ci;
    float h[kRowsPerWarp][4];
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
      const float4 sv = *reinterpret_cast<const float4*>(
          s_src + (chunk * kChunkV + rows[r]) * kDimK + k_base);
      h[r][0] = sv.x;
      h[r][1] = sv.y;
      h[r][2] = sv.z;
      h[r][3] = sv.w;
    }
    // chain replay: the verify step's state update, on the recorded floats
#pragma unroll 2
    for (int t = 0; t < nchain; ++t) {
      const int64_t rr = rec_row0 + t;
      const float dec = c.rec_dec[rr * c.HV + value_head];
      const float4 k4 = *reinterpret_cast<const float4*>(
          c.rec_k + (rr * c.H + key_head) * kDimK + k_base);
      const float kk[4] = {k4.x, k4.y, k4.z, k4.w};
      const float* dl =
          c.rec_delta + (rr * c.HV + value_head) * kDimV + chunk * kChunkV;
#pragma unroll
      for (int r = 0; r < kRowsPerWarp; ++r) {
        const float delta = dl[rows[r]];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          h[r][i] = __fmaf_rn(kk[i], delta, __fmul_rn(h[r][i], dec));
        }
      }
    }
    if (j >= 0) {
      // the leaf-hit commit's arithmetic, verbatim, from h = S_j
      const int64_t row =
          static_cast<int64_t>(layer) * c.R * c.L + request * c.L + j;
      const float* kkl = c.leaf_k + (row * c.H + key_head) * kDimK;
      const __nv_bfloat16* vv =
          c.leaf_v + (row * c.HV + value_head) * kDimV + chunk * kChunkV;
      const float ld = c.leaf_gb[(row * c.HV + value_head) * 2 + 0];
      const float lb = c.leaf_gb[(row * c.HV + value_head) * 2 + 1];
      const float4 lk4 = *reinterpret_cast<const float4*>(kkl + k_base);
      const float lk[4] = {lk4.x, lk4.y, lk4.z, lk4.w};
      const float lq[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float hk, hq;
      leaf_dots_rs(h, lk, lq, lane, hk, hq);
      const int my_r = ((lane >> 4) & 1) * 2 + ((lane >> 3) & 1);
      const float my_delta = __fmul_rn(
          __fsub_rn(__bfloat162float(vv[rows[my_r]]), __fmul_rn(ld, hk)), lb);
#pragma unroll
      for (int r = 0; r < kRowsPerWarp; ++r) {
        const float delta =
            __shfl_sync(0xffffffffu, my_delta, (r >> 1) * 16 + (r & 1) * 8);
        float o[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          o[i] = __fmaf_rn(lk[i], delta, __fmul_rn(h[r][i], ld));
        }
        h[r][0] = o[0];
        h[r][1] = o[1];
        h[r][2] = o[2];
        h[r][3] = o[3];
      }
    }
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
      *reinterpret_cast<float4*>(s_dst + (chunk * kChunkV + rows[r]) * kDimK +
                                 k_base) =
          make_float4(h[r][0], h[r][1], h[r][2], h[r][3]);
    }
  }
}

// ---- gdn_chain, gdn_tree7_sf_kernel's L = 0 path with 8-lane row groups.
//
// The original chain step (above): warp w holds value rows w + 8 r (r = 0..3)
// of a 32-row chunk; lane L holds the columns 4 L + i (i = 0..3) of each, p_L =
// its 4-term partial dot (FFMA chain over i, from 0.0f), and the row dot is the
// xor 16, 8, 4, 2, 1 butterfly of p_L over the 32 lanes, i.e. the tree
//     d = sum over the bit-2..0 groups of [ (p_s + p_{s+16}) + (p_{s+8} +
//     p_{s+24}) ],  combined by xor 4, 2, 1.
// Every lane gets the same bits (each level adds the same two operands; fp32
// addition is commutative). Per step that is 4 butterflies for h.k and 4 for
// h.q: 40 shuffles per warp and 160 adds per row, ~30 % of the kernel.
//
// Here thread (warp w, lane 8 g + s) holds RPT rows (block row q * 32 + 4 w +
// g, q < RPT) x 16 columns: the columns of the original's lanes s + 8 m (m =
// 0..3), i.e. 4 (s + 8 m) + i. For each row it forms the same four partials
// p_{s+8m} (the same FFMA chain over the same columns), does the xor-16 and
// xor-8 levels as the thread-local adds (p_s + p_{s+16}) + (p_{s+8} +
// p_{s+24}), and the xor 4, 2, 1 levels as shuffles inside the 8-lane group:
// the same additions on the same operands, so the dot (and delta, out, the
// state update) is bit-identical, with 3 shuffles per dot. Each of the group's
// 8 threads holds the row's dot, so each computes the row's delta itself (no
// broadcast). Records leave from registers: lane s == 1 of the group stores
// rec_delta, s == 0 stores out (no stash, no tail barrier). The state chunk is
// read straight into registers (no shared copy). The prologue (q/k l2 norm,
// decay, beta, rec_k, rec_dec) is the original's statement for statement, for
// up to 8 rows per tile (one per warp); a request with more than 8 rows runs
// several tiles (the chain carries over in registers), so any num_tokens <= 17
// is served; the op sends only L = 0 batches with num_chain_rows <= 8 *
// requests here. RPT = rows per thread (block = 32 * RPT value rows, grid z = 4
// / RPT), MINB = __launch_bounds__ min blocks / SM.
template <int ValueHeadsPerKeyHead, int RPT, int MINB>
__global__ __launch_bounds__(kThreads, MINB) void gdn_chain_kernel(
    const __nv_bfloat16* __restrict__ mixed_qkv,
    const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b,
    const float* __restrict__ a_log, const void* __restrict__ dt_bias,
    const int* __restrict__ state_indices, const int* __restrict__ cu_seqlens,
    const int* __restrict__ num_accepted_tokens,
    const float* __restrict__ state, __nv_bfloat16* __restrict__ out, int H,
    int HV, int state_indices_width, int dt_bias_type, float scale,
    GdnDecodeStrides strides, SfArgs sf) {
  constexpr int kTile = 8;  // prologue rows per tile (one per warp)
  constexpr int kBlockRows = kChunkV * RPT;
  static_assert(kWarps == kTile, "one prologue row per warp");
  static_assert(RPT == 1 || RPT == 2 || RPT == 4, "RPT in {1, 2, 4}");
  const int request = blockIdx.x;
  const int value_head = blockIdx.y;
  const int zb = blockIdx.z;  // block of kBlockRows value rows
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int grp = lane >> 3;  // row group inside the warp
  const int sub = lane & 7;   // = the original lane's bits 2..0
  const int bos = cu_seqlens[request];
  const int eos = cu_seqlens[request + 1];
  const int num_tokens = eos - bos;
  const bool slots_owner = value_head == 0 && zb == 0;
  if (num_tokens <= 0) {
    if (slots_owner && tid == 0) {
      sf.sf_slots[request * kSfSlotsW + 0] = 0;
    }
    return;
  }
  const int accepted = num_accepted_tokens[request];
  const int source_slot =
      sf.src_col0
          ? state_indices[request * state_indices_width + 0]
          : (accepted > 0 && accepted <= state_indices_width
                 ? state_indices[request * state_indices_width + accepted - 1]
                 : 0);
  if (slots_owner) {
    for (int t = tid; t < kSfSlotsW; t += kThreads) {
      int v = 0;
      if (t == 0) {
        v = (source_slot <= 0 || num_tokens > kMaxMtpTokens) ? 0 : source_slot;
      } else if (t == 1) {
        v = state_indices_width;
      } else if (t - 2 < state_indices_width) {
        v = state_indices[request * state_indices_width + (t - 2)];
      }
      sf.sf_slots[request * kSfSlotsW + t] = v;
    }
  }
  const int row0 = zb * kBlockRows;  // first value row of this block
  if (source_slot <= 0 || num_tokens > kMaxMtpTokens) {
    for (int linear = tid; linear < num_tokens * kBlockRows;
         linear += kThreads) {
      const int u = linear / kBlockRows;
      const int value = row0 + linear % kBlockRows;
      out[(static_cast<int64_t>(bos + u) * HV + value_head) * kDimV + value] =
          __float2bfloat16(0.0f);
    }
    return;
  }
  const int key_head = value_head / ValueHeadsPerKeyHead;
  __shared__ __align__(16) float shared_q[kTile][kDimK];
  __shared__ __align__(16) float shared_k[kTile][kDimK];
  __shared__ __nv_bfloat16 shared_v[kTile][kBlockRows];
  __shared__ float shared_decay[kTile];
  __shared__ float shared_beta[kTile];

  // the state rows straight into registers: h[q][m][i] = S[row q][4 (sub + 8 m)
  // + i]
  const float* source_state =
      state + static_cast<int64_t>(source_slot) * strides.state_slot +
      static_cast<int64_t>(value_head) * kDimV * kDimK;
  int my_row[RPT];
  float h[RPT][4][4];
#pragma unroll
  for (int q = 0; q < RPT; ++q) {
    my_row[q] = row0 + q * kChunkV + 4 * warp + grp;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      const float4 sv = *reinterpret_cast<const float4*>(
          source_state + my_row[q] * kDimK + 4 * (sub + 8 * m));
      h[q][m][0] = sv.x;
      h[q][m][1] = sv.y;
      h[q][m][2] = sv.z;
      h[q][m][3] = sv.w;
    }
  }
  if (sf.s0_copy != nullptr) {  // check mode: the source state rows as read
    float* dst0 =
        sf.s0_copy +
        (static_cast<int64_t>(request) * HV + value_head) * kDimV * kDimK;
#pragma unroll
    for (int q = 0; q < RPT; ++q) {
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        *reinterpret_cast<float4*>(dst0 + my_row[q] * kDimK +
                                   4 * (sub + 8 * m)) =
            make_float4(h[q][m][0], h[q][m][1], h[q][m][2], h[q][m][3]);
      }
    }
  }

  const bool writes_qk = zb == 0 && value_head % ValueHeadsPerKeyHead == 0;
  const int64_t rec_row0 = static_cast<int64_t>(request) * kMaxMtpTokens;
  for (int t0 = 0; t0 < num_tokens; t0 += kTile) {
    if (t0 > 0) {
      __syncthreads();  // the previous tile's rows are consumed
    }
    // ---- the original's per-row prologue (L = 0: chain rows only), row u = t0
    // + warp
    const int u = t0 + warp;
    if (u < num_tokens) {
      const int srow = warp;
      const int token = bos + u;
      const int64_t mixed_base =
          static_cast<int64_t>(token) * strides.mixed_row;
      float q_values[4];
      float k_values[4];
      float q_square = 0.0f;
      float k_square = 0.0f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int dim = lane + i * 32;
        q_values[i] =
            __bfloat162float(mixed_qkv[mixed_base + key_head * kDimK + dim]);
        k_values[i] = __bfloat162float(
            mixed_qkv[mixed_base + H * kDimK + key_head * kDimK + dim]);
        q_square += q_values[i] * q_values[i];
        k_square += k_values[i] * k_values[i];
      }
#pragma unroll
      for (int c = 0; c < RPT; ++c) {
        shared_v[srow][c * kChunkV + lane] =
            mixed_qkv[mixed_base + 2 * H * kDimK + value_head * kDimV + row0 +
                      c * kChunkV + lane];
      }
      const Sum2 qk_sums = warp_reduce_sum_pair(q_square, k_square);
      const float q_scale = __shfl_sync(
          0xffffffffu, lane == 0 ? rsqrtf(qk_sums.x + 1.0e-6f) * scale : 0.0f,
          0);
      const float k_scale = __shfl_sync(
          0xffffffffu, lane == 0 ? rsqrtf(qk_sums.y + 1.0e-6f) : 0.0f, 0);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int dim = lane + i * 32;
        shared_q[srow][dim] = q_values[i] * q_scale;
        shared_k[srow][dim] = k_values[i] * k_scale;
        if (writes_qk) {
          sf.rec_k[((rec_row0 + u) * H + key_head) * kDimK + dim] =
              k_values[i] * k_scale;
        }
      }
      if (lane == 0) {
        const float a_value = __bfloat162float(
            a[static_cast<int64_t>(token) * strides.a_row + value_head]);
        const float b_value = __bfloat162float(
            b[static_cast<int64_t>(token) * strides.b_row + value_head]);
        const float g =
            -__expf(a_log[value_head]) *
            softplus_fast(a_value +
                          load_dt_bias(dt_bias, value_head, dt_bias_type));
        shared_decay[srow] = __expf(g);
        shared_beta[srow] = sigmoid_fast(b_value);
        if (zb == 0) {
          sf.rec_dec[(rec_row0 + u) * HV + value_head] = shared_decay[srow];
        }
      }
    }
    __syncthreads();
    // ---- the chain steps of this tile
    const int nt = num_tokens - t0 < kTile ? num_tokens - t0 : kTile;
#pragma unroll
    for (int tt = 0; tt < kTile; ++tt) {
      if (tt >= nt) {
        break;
      }
      const int t = t0 + tt;
      const float decay = shared_decay[tt];
      const float beta = shared_beta[tt];
      float k_values[4][4];
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        const float4 k4 =
            *reinterpret_cast<const float4*>(&shared_k[tt][4 * (sub + 8 * m)]);
        k_values[m][0] = k4.x;
        k_values[m][1] = k4.y;
        k_values[m][2] = k4.z;
        k_values[m][3] = k4.w;
      }
      float delta[RPT];
#pragma unroll
      for (int q = 0; q < RPT; ++q) {
        float dot_hk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int m = 0; m < 4; ++m) {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            h[q][m][i] *= decay;
            dot_hk[m] += h[q][m][i] * k_values[m][i];
          }
        }
        // butterfly levels xor 16 and xor 8 (thread-local), then xor 4, 2, 1
        // inside the 8-lane group
        float hk = (dot_hk[0] + dot_hk[2]) + (dot_hk[1] + dot_hk[3]);
        hk += __shfl_xor_sync(0xffffffffu, hk, 4);
        hk += __shfl_xor_sync(0xffffffffu, hk, 2);
        hk += __shfl_xor_sync(0xffffffffu, hk, 1);
        delta[q] =
            (__bfloat162float(shared_v[tt][q * kChunkV + 4 * warp + grp]) -
             hk) *
            beta;
      }
      // update and h.q, column block m outer (q's four values live one block at
      // a time)
      float dot_hq[RPT][4];
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        const float4 q4 =
            *reinterpret_cast<const float4*>(&shared_q[tt][4 * (sub + 8 * m)]);
        const float q_values[4] = {q4.x, q4.y, q4.z, q4.w};
#pragma unroll
        for (int q = 0; q < RPT; ++q) {
          dot_hq[q][m] = 0.0f;
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            h[q][m][i] += k_values[m][i] * delta[q];
            dot_hq[q][m] += h[q][m][i] * q_values[i];
          }
        }
      }
      const int64_t obase =
          (static_cast<int64_t>(bos + t) * HV + value_head) * kDimV;
      const int64_t dbase = ((rec_row0 + t) * HV + value_head) * kDimV;
#pragma unroll
      for (int q = 0; q < RPT; ++q) {
        float hq =
            (dot_hq[q][0] + dot_hq[q][2]) + (dot_hq[q][1] + dot_hq[q][3]);
        hq += __shfl_xor_sync(0xffffffffu, hq, 4);
        hq += __shfl_xor_sync(0xffffffffu, hq, 2);
        hq += __shfl_xor_sync(0xffffffffu, hq, 1);
        if (sub == 0) {
          out[obase + my_row[q]] = __float2bfloat16(hq);
        } else if (sub == 1) {
          sf.rec_delta[dbase + my_row[q]] = delta[q];
        }
      }
    }
  }
}

}  // namespace

// ================================================== host ops
// ===================================================

static const void* opt_ptr(const c10::optional<at::Tensor>& t) {
  return t.has_value() && t->defined() && t->numel() > 0 ? t->data_ptr()
                                                         : nullptr;
}

// ---- the L = 0 kernel's configuration per request count.
// mode 0 = the original gdn_tree7_sf_kernel; mode 10 * RPT + MINB =
// gdn_chain_kernel<VPK, RPT, MINB>. Rule "lo-hi:mode,...": the first range
// holding n = state_indices.size(0) (the batch the call serves); n outside
// every range -> mode 0. Default UNO_CHAIN_RULE_DEFAULT; VLLM_UNO_CHAIN_RULE
// overrides it; VLLM_UNO_CHAIN_KERNEL=0 disables gdn_chain (both read once per
// process).
static bool chain_valid_mode(int m) {
  return m == 0 || m == 13 || m == 14 || m == 22 || m == 42;
}

struct ChainRule {
  int lo[16], hi[16], mode[16];
  int count = 0;
  bool disabled = false;
};

static ChainRule chain_parse_rule() {
  ChainRule r;
  const char* off = std::getenv("VLLM_UNO_CHAIN_KERNEL");
  r.disabled = off != nullptr && std::string(off) == "0";
  const char* env = std::getenv("VLLM_UNO_CHAIN_RULE");
  const std::string text = env != nullptr && env[0] != '\0'
                               ? std::string(env)
                               : std::string(UNO_CHAIN_RULE_DEFAULT);
  size_t pos = 0;
  while (pos < text.size() && r.count < 16) {
    size_t end = text.find(',', pos);
    if (end == std::string::npos) {
      end = text.size();
    }
    const std::string item = text.substr(pos, end - pos);
    const size_t dash = item.find('-'), colon = item.find(':');
    TORCH_CHECK(
        dash != std::string::npos && colon != std::string::npos && dash < colon,
        "uno_sf_verify: bad VLLM_UNO_CHAIN_RULE item '", item,
        "' (want lo-hi:mode)");
    const int lo = std::stoi(item.substr(0, dash)),
              hi = std::stoi(item.substr(dash + 1, colon - dash - 1));
    const int mode = std::stoi(item.substr(colon + 1));
    TORCH_CHECK(lo >= 1 && hi >= lo && chain_valid_mode(mode),
                "uno_sf_verify: bad rule item '", item, "'");
    r.lo[r.count] = lo;
    r.hi[r.count] = hi;
    r.mode[r.count] = mode;
    ++r.count;
    pos = end + 1;
  }
  std::fprintf(stderr, "[uno-chain] gdn_chain rule '%s' (%s)%s\n", text.c_str(),
               env != nullptr && env[0] != '\0' ? "VLLM_UNO_CHAIN_RULE"
                                                : "built-in default",
               r.disabled ? ", VLLM_UNO_CHAIN_KERNEL=0: off" : "");
  return r;
}

static int chain_auto_mode(int n) {
  static const ChainRule rule = chain_parse_rule();
  if (rule.disabled) {
    return 0;
  }
  for (int i = 0; i < rule.count; ++i) {
    if (n >= rule.lo[i] && n <= rule.hi[i]) {
      return rule.mode[i];
    }
  }
  return 0;
}

// The tree verify op with the snapshot-free extras. rec_k / rec_delta / rec_dec
// / sf_slots are this layer's record slices (contiguous, fp32 / int32), sized
// for state_indices.size(0) requests. The kernel: L = 0 and <= 8 rows per
// request on average -> chain_auto_mode, else 0 (gdn_tree7_sf_kernel).
void gdn_tree7_sf(at::Tensor const& mixed_qkv, at::Tensor const& a,
                  at::Tensor const& b, at::Tensor const& a_log,
                  at::Tensor const& dt_bias, at::Tensor const& state_indices,
                  at::Tensor const& cu_seqlens,
                  at::Tensor const& num_accepted_tokens, at::Tensor& state,
                  at::Tensor const& output_gate, at::Tensor const& norm_weight,
                  at::Tensor& out, double scale, double norm_eps,
                  const std::string& output_gate_activation,
                  int64_t num_chain_rows, int64_t num_leaves,
                  c10::optional<at::Tensor> const& save_k,
                  c10::optional<at::Tensor> const& save_v,
                  c10::optional<at::Tensor> const& save_gb,
                  c10::optional<at::Tensor> const& save_slots,
                  at::Tensor& rec_k, at::Tensor& rec_delta, at::Tensor& rec_dec,
                  at::Tensor& sf_slots,
                  c10::optional<at::Tensor> const& s0_copy, int64_t src_col0,
                  int64_t zero_leaf_slots, int64_t skip_norm) {
  using at::ScalarType;
  TORCH_CHECK(mixed_qkv.scalar_type() == ScalarType::BFloat16 &&
              mixed_qkv.dim() == 2 && mixed_qkv.stride(1) == 1);
  TORCH_CHECK(state.scalar_type() == ScalarType::Float,
              "gdn_tree7_sf: fp32 state only");
  TORCH_CHECK(state.dim() == 4 && state.size(2) == kDimV &&
              state.size(3) == kDimK && state.stride(1) == kDimV * kDimK &&
              state.stride(2) == kDimK && state.stride(3) == 1);
  TORCH_CHECK(num_leaves >= 0 && num_leaves <= kMaxLeaves,
              "gdn_tree7_sf: 0 <= L <= 8");
  TORCH_CHECK(state_indices.dim() == 2 &&
              state_indices.size(1) <= kMaxMtpTokens &&
              state_indices.is_contiguous() &&
              state_indices.scalar_type() == ScalarType::Int);
  TORCH_CHECK(cu_seqlens.is_contiguous() &&
              num_accepted_tokens.is_contiguous());
  const int num_requests = static_cast<int>(state_indices.size(0));
  const int num_rows =
      static_cast<int>(num_chain_rows + num_requests * num_leaves);
  TORCH_CHECK(mixed_qkv.size(0) >= num_rows && a.size(0) >= num_rows &&
                  b.size(0) >= num_rows && out.size(0) >= num_rows,
              "gdn_tree7_sf: tensors shorter than N + n*L");
  TORCH_CHECK(skip_norm != 0 || output_gate.size(0) >= num_rows,
              "gdn_tree7_sf: output_gate shorter than N + n*L");
  TORCH_CHECK(out.is_contiguous() && out.scalar_type() == ScalarType::BFloat16);
  TORCH_CHECK(skip_norm != 0 ||
              (output_gate.stride(2) == 1 && output_gate.stride(1) == kDimV));
  TORCH_CHECK(a.stride(1) == 1 && b.stride(1) == 1);
  TORCH_CHECK(a_log.scalar_type() == ScalarType::Float &&
              a_log.is_contiguous());
  TORCH_CHECK(skip_norm != 0 || output_gate_activation == "silu" ||
              output_gate_activation == "sigmoid");
  const int num_value_heads = static_cast<int>(state.size(1));
  const int64_t key_width =
      mixed_qkv.size(1) - static_cast<int64_t>(num_value_heads) * kDimV;
  const int num_key_heads = static_cast<int>(key_width / (2 * kDimK));
  const int vpk = num_value_heads / num_key_heads;
  TORCH_CHECK(vpk == 1 || vpk == 2 || vpk == 3 || vpk == 4,
              "gdn_tree7_sf: HV/H in {1,2,3,4}");
  // SF: records (this layer's slice, request capacity >= num_requests)
  TORCH_CHECK(rec_k.is_contiguous() &&
                  rec_k.scalar_type() == ScalarType::Float &&
                  rec_k.numel() >= static_cast<int64_t>(num_requests) *
                                       kMaxMtpTokens * num_key_heads * kDimK,
              "gdn_tree7_sf: rec_k [R*17, H, 128] fp32");
  TORCH_CHECK(rec_delta.is_contiguous() &&
                  rec_delta.scalar_type() == ScalarType::Float &&
                  rec_delta.numel() >= static_cast<int64_t>(num_requests) *
                                           kMaxMtpTokens * num_value_heads *
                                           kDimV,
              "gdn_tree7_sf: rec_delta [R*17, HV, 128] fp32");
  TORCH_CHECK(rec_dec.is_contiguous() &&
                  rec_dec.scalar_type() == ScalarType::Float &&
                  rec_dec.numel() >= static_cast<int64_t>(num_requests) *
                                         kMaxMtpTokens * num_value_heads,
              "gdn_tree7_sf: rec_dec [R*17, HV] fp32");
  TORCH_CHECK(
      sf_slots.is_contiguous() && sf_slots.scalar_type() == ScalarType::Int &&
          sf_slots.numel() >= static_cast<int64_t>(num_requests) * kSfSlotsW,
      "gdn_tree7_sf: sf_slots [R, 19] int32");
  if (s0_copy.has_value() && s0_copy->defined() && s0_copy->numel() > 0) {
    TORCH_CHECK(s0_copy->is_contiguous() &&
                    s0_copy->scalar_type() == ScalarType::Float &&
                    s0_copy->numel() >= static_cast<int64_t>(num_requests) *
                                            num_value_heads * kDimV * kDimK,
                "gdn_tree7_sf: s0_copy [R, HV, 128, 128] fp32");
  }
  TreeLeafArgs la{};
  la.num_leaves = static_cast<int>(num_leaves);

  la.leaf_row0 = static_cast<int>(num_chain_rows);
  la.save_k = static_cast<float*>(const_cast<void*>(opt_ptr(save_k)));
  la.save_v = static_cast<__nv_bfloat16*>(const_cast<void*>(opt_ptr(save_v)));
  la.save_gb = static_cast<float*>(const_cast<void*>(opt_ptr(save_gb)));
  la.save_slots = static_cast<int*>(const_cast<void*>(opt_ptr(save_slots)));
  SfArgs sf{};
  sf.rec_k = rec_k.data_ptr<float>();
  sf.rec_delta = rec_delta.data_ptr<float>();
  sf.rec_dec = rec_dec.data_ptr<float>();
  sf.sf_slots = sf_slots.data_ptr<int>();
  sf.s0_copy = static_cast<float*>(const_cast<void*>(opt_ptr(s0_copy)));
  sf.src_col0 = static_cast<int>(src_col0);
  sf.zero_leaf_slots = static_cast<int>(zero_leaf_slots);
  const auto dt_bias_scalar_type = dt_bias.scalar_type();
  const int dt_bias_type =
      dt_bias_scalar_type == ScalarType::Float
          ? kDtBiasFloat32
          : (dt_bias_scalar_type == ScalarType::BFloat16 ? kDtBiasBFloat16
                                                         : kDtBiasFloat16);
  const GdnDecodeStrides strides{
      mixed_qkv.stride(0), a.stride(0), b.stride(0),
      output_gate.dim() >= 1 ? output_gate.stride(0) : 0, state.stride(0)};
  c10::cuda::CUDAGuard const device_guard(mixed_qkv.device());
  const cudaStream_t stream =
      at::cuda::getCurrentCUDAStream(mixed_qkv.get_device());
  const dim3 grid(num_requests, num_value_heads, kNumChunks);
  const auto* mq = static_cast<const __nv_bfloat16*>(mixed_qkv.data_ptr());
  const auto* ap = static_cast<const __nv_bfloat16*>(a.data_ptr());
  const auto* bp = static_cast<const __nv_bfloat16*>(b.data_ptr());
  const auto* alp = static_cast<const float*>(a_log.data_ptr());
  const auto* sip = static_cast<const int*>(state_indices.data_ptr());
  const auto* cup = static_cast<const int*>(cu_seqlens.data_ptr());
  const auto* nap = static_cast<const int*>(num_accepted_tokens.data_ptr());
  auto* stp = static_cast<float*>(state.data_ptr());
  auto* op = static_cast<__nv_bfloat16*>(out.data_ptr());
  const int width = static_cast<int>(state_indices.size(1));
  // pick the kernel
  const int kmode = (num_leaves == 0 &&
                     num_chain_rows <= 8 * static_cast<int64_t>(num_requests))
                        ? chain_auto_mode(num_requests)
                        : 0;
  if (kmode != 0) {
    static bool chain_seen[64] = {};
    if (!chain_seen[kmode]) {  // one line per mode per process (host side:
                               // eager calls and CUDA-graph captures)
      chain_seen[kmode] = true;
      std::fprintf(stderr,
                   "[uno-chain] first gdn_chain launch: mode %d n=%d rows=%lld "
                   "skip_norm=%lld src_col0=%lld\n",
                   kmode, num_requests, static_cast<long long>(num_chain_rows),
                   static_cast<long long>(skip_norm),
                   static_cast<long long>(src_col0));
    }
    const int rpt = kmode / 10;
    const dim3 grid_chain(num_requests, num_value_heads, kNumChunks / rpt);
    const float* cstp = stp;
#define UNO_CHAIN_LAUNCH(VPK, RPT, MINB)                                 \
  gdn_chain_kernel<VPK, RPT, MINB><<<grid_chain, kThreads, 0, stream>>>( \
      mq, ap, bp, alp, dt_bias.data_ptr(), sip, cup, nap, cstp, op,      \
      num_key_heads, num_value_heads, width, dt_bias_type,               \
      static_cast<float>(scale), strides, sf)
#define UNO_CHAIN_MODES(VPK)       \
  switch (kmode) {                 \
    case 13:                       \
      UNO_CHAIN_LAUNCH(VPK, 1, 3); \
      break;                       \
    case 14:                       \
      UNO_CHAIN_LAUNCH(VPK, 1, 4); \
      break;                       \
    case 22:                       \
      UNO_CHAIN_LAUNCH(VPK, 2, 2); \
      break;                       \
    default:                       \
      UNO_CHAIN_LAUNCH(VPK, 4, 2); \
      break;                       \
  }
    switch (vpk) {
      case 1:
        UNO_CHAIN_MODES(1);
        break;
      case 2:
        UNO_CHAIN_MODES(2);
        break;
      case 3:
        UNO_CHAIN_MODES(3);
        break;
      default:
        UNO_CHAIN_MODES(4);
        break;
    }
#undef UNO_CHAIN_MODES
#undef UNO_CHAIN_LAUNCH
    TORCH_CHECK(cudaGetLastError() == cudaSuccess,
                "gdn_chain kernel launch failed");
  } else {
#define UNO_TREE7SF_LAUNCH(VPK)                                    \
  gdn_tree7_sf_kernel<float, VPK><<<grid, kThreads, 0, stream>>>(  \
      mq, ap, bp, alp, dt_bias.data_ptr(), sip, cup, nap, stp, op, \
      num_key_heads, num_value_heads, width, dt_bias_type,         \
      static_cast<float>(scale), strides, la, sf)
    switch (vpk) {
      case 1:
        UNO_TREE7SF_LAUNCH(1);
        break;
      case 2:
        UNO_TREE7SF_LAUNCH(2);
        break;
      case 3:
        UNO_TREE7SF_LAUNCH(3);
        break;
      default:
        UNO_TREE7SF_LAUNCH(4);
        break;
    }
#undef UNO_TREE7SF_LAUNCH
    TORCH_CHECK(cudaGetLastError() == cudaSuccess,
                "gdn_tree7_sf kernel launch failed");
  }
  if (skip_norm != 0) {  // the caller applies the gated norm itself
    return;
  }
  const int items = num_rows * num_value_heads;
  constexpr int kNormThreads = 256;
  const int blocks = (items + (kNormThreads / 32) - 1) / (kNormThreads / 32);
  const bool w_bf16 = norm_weight.scalar_type() == ScalarType::BFloat16;
  if (output_gate_activation == "sigmoid") {
    tree_norm_gate_kernel<true><<<blocks, kNormThreads, 0, stream>>>(
        op, static_cast<const __nv_bfloat16*>(output_gate.data_ptr()),
        norm_weight.data_ptr(), w_bf16, num_rows, num_value_heads,
        static_cast<float>(norm_eps), strides.gate_row);
  } else {
    tree_norm_gate_kernel<false><<<blocks, kNormThreads, 0, stream>>>(
        op, static_cast<const __nv_bfloat16*>(output_gate.data_ptr()),
        norm_weight.data_ptr(), w_bf16, num_rows, num_value_heads,
        static_cast<float>(norm_eps), strides.gate_row);
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess,
              "gdn_tree7_sf norm kernel launch failed");
}

// ints = [state_slot, n, L, H, HV, num_layers, R, inplace, cpb]
void tree_commit_sf(at::Tensor const& hit, at::Tensor const& num_sampled,
                    at::Tensor const& state_ptrs, at::Tensor const& sf_slots,
                    at::Tensor const& rec_k, at::Tensor const& rec_delta,
                    at::Tensor const& rec_dec,
                    c10::optional<at::Tensor> const& leaf_k,
                    c10::optional<at::Tensor> const& leaf_v,
                    c10::optional<at::Tensor> const& leaf_gb,
                    c10::optional<at::Tensor> const& s0_override,
                    c10::optional<at::Tensor> const& dst_override,
                    std::vector<int64_t> ints) {
  using at::ScalarType;
  TORCH_CHECK(ints.size() == 9,
              "tree_commit_sf: ints = [state_slot, n, L, H, HV, num_layers, R, "
              "inplace, cpb]");
  SfCommitArgs c{};
  c.state_ptrs = state_ptrs.data_ptr<int64_t>();
  c.state_slot = ints[0];
  c.n = static_cast<int>(ints[1]);
  c.L = static_cast<int>(ints[2]);
  c.H = static_cast<int>(ints[3]);
  c.HV = static_cast<int>(ints[4]);
  c.num_layers = static_cast<int>(ints[5]);
  c.R = static_cast<int>(ints[6]);
  c.inplace = static_cast<int>(ints[7]);
  const int cpb = static_cast<int>(ints[8]);
  TORCH_CHECK(cpb == 1 || cpb == 2 || cpb == 4,
              "tree_commit_sf: cpb in {1, 2, 4}");
  TORCH_CHECK(c.n >= 1 && c.n <= c.R && c.H > 0 && c.HV % c.H == 0 &&
              state_ptrs.numel() >= c.num_layers);
  TORCH_CHECK(hit.scalar_type() == ScalarType::Int &&
                  num_sampled.scalar_type() == ScalarType::Int &&
                  hit.numel() >= c.n && num_sampled.numel() >= c.n,
              "tree_commit_sf: hit / num_sampled int32 [n]");
  TORCH_CHECK(
      sf_slots.scalar_type() == ScalarType::Int && sf_slots.is_contiguous() &&
      sf_slots.numel() >= static_cast<int64_t>(c.num_layers) * c.R * kSfSlotsW);
  TORCH_CHECK(rec_k.is_contiguous() && rec_delta.is_contiguous() &&
              rec_dec.is_contiguous());
  TORCH_CHECK(rec_k.numel() >= static_cast<int64_t>(c.num_layers) * c.R *
                                   kMaxMtpTokens * c.H * kDimK);
  TORCH_CHECK(rec_delta.numel() >= static_cast<int64_t>(c.num_layers) * c.R *
                                       kMaxMtpTokens * c.HV * kDimV);
  TORCH_CHECK(rec_dec.numel() >=
              static_cast<int64_t>(c.num_layers) * c.R * kMaxMtpTokens * c.HV);
  c.sf_slots = sf_slots.data_ptr<int>();
  c.rec_k = rec_k.data_ptr<float>();
  c.rec_delta = rec_delta.data_ptr<float>();
  c.rec_dec = rec_dec.data_ptr<float>();
  c.leaf_k = static_cast<const float*>(opt_ptr(leaf_k));
  c.leaf_v = static_cast<const __nv_bfloat16*>(opt_ptr(leaf_v));
  c.leaf_gb = static_cast<const float*>(opt_ptr(leaf_gb));
  TORCH_CHECK(c.L == 0 || (c.leaf_k != nullptr && c.leaf_v != nullptr &&
                           c.leaf_gb != nullptr),
              "tree_commit_sf: leaf records needed when L > 0");
  c.hit = hit.data_ptr<int>();
  c.num_sampled = num_sampled.data_ptr<int>();
  c.s0_override = static_cast<const float*>(opt_ptr(s0_override));
  c.dst_override =
      static_cast<float*>(const_cast<void*>(opt_ptr(dst_override)));
  c10::cuda::CUDAGuard const device_guard(hit.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream(hit.get_device());
  const int blocks = c.num_layers * c.n * c.HV * (kNumChunks / cpb);
  if (cpb == 1) {
    tree_commit_sf_kernel<1><<<blocks, kThreads, 0, stream>>>(c);
  } else if (cpb == 2) {
    tree_commit_sf_kernel<2><<<blocks, kThreads, 0, stream>>>(c);
  } else {
    tree_commit_sf_kernel<4><<<blocks, kThreads, 0, stream>>>(c);
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess,
              "tree_commit_sf kernel launch failed");
}

#define UNO_SF_DEF(ns, m) TORCH_LIBRARY(ns, m)
#define UNO_SF_IMPL(ns, k, m) TORCH_LIBRARY_IMPL(ns, k, m)

UNO_SF_DEF(UNO_SF_VERIFY_LIB, m) {
  m.def(
      "gdn_tree7_sf(Tensor mixed_qkv, Tensor a, Tensor b, Tensor a_log, Tensor "
      "dt_bias, Tensor state_indices, Tensor cu_seqlens, Tensor "
      "num_accepted_tokens, Tensor(a!) state, Tensor output_gate, Tensor "
      "norm_weight, Tensor(b!) out, float scale, float norm_eps, str "
      "output_gate_activation, int num_chain_rows, int num_leaves, Tensor(c!)? "
      "save_k, Tensor(d!)? save_v, Tensor(e!)? save_gb, Tensor(f!)? "
      "save_slots, Tensor(g!) rec_k, Tensor(h!) rec_delta, Tensor(i!) rec_dec, "
      "Tensor(j!) sf_slots, Tensor(k!)? s0_copy, int src_col0, int "
      "zero_leaf_slots, int skip_norm) -> ()");
  m.def(
      "tree_commit_sf(Tensor hit, Tensor num_sampled, Tensor state_ptrs, "
      "Tensor sf_slots, Tensor rec_k, Tensor rec_delta, Tensor rec_dec, "
      "Tensor? leaf_k, Tensor? leaf_v, Tensor? leaf_gb, Tensor? s0_override, "
      "Tensor(a!)? dst_override, int[] ints) -> ()");
}

UNO_SF_IMPL(UNO_SF_VERIFY_LIB, CUDA, m) {
  m.impl("gdn_tree7_sf", TORCH_FN(gdn_tree7_sf));
  m.impl("tree_commit_sf", TORCH_FN(tree_commit_sf));
}
