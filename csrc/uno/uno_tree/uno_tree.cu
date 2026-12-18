/*
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright contributors to the vLLM project
 * Modified by Celeris in 2026 to add the Uno sibling-leaf tree verify kernels.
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

constexpr int kDimK = 128;
constexpr int kDimV = 128;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kChunkV = 32;
constexpr int kNumChunks = kDimV / kChunkV;
constexpr int kRowsPerWarp = kChunkV / kWarps;
constexpr int kMaxMtpTokens = 17;

__device__ __forceinline__ float warp_reduce_sum(float value) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_xor_sync(0xffffffffu, value, offset);
  }
  return value;
}

#include <cstdlib>
#include <type_traits>
// ---------------------------------------------------------------------------------------------------------------
// Uno sibling-leaf tree verify: row_argmax_excl, conv_tree2, tree_attn_local,
// tree_accept, tree_commit2 and tree_prep. The constants and warp_reduce_sum
// above are vLLM's, from csrc/libtorch_stable/gdn/fused_gdn_decode_kernel.cu
// (v0.30.0). The state-free GDN verify with leaves is gdn_tree7_sf in
// csrc/uno/uno_sf_verify.
// ---------------------------------------------------------------------------------------------------------------

__device__ __forceinline__ float ex2_approx(float x) {
  float y;
  asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float div_full(float a, float b) {
  float y;
  asm("div.full.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b));
  return y;
}

// ---- the leaf-hit commit (tree_commit2): on an accepted leaf (hit[r] = j >=
// 0) make the committed state equal to "row j+1 was the leaf".
struct CommitGdnArgs {
  const int64_t*
      state_ptrs;         // [num_layers] fp32 state pools [slots, HV, 128, 128]
  int64_t state_slot;     // slot stride (elements), same for every layer
  const int* save_slots;  // [num_layers, n, L+2]
  const float* save_k;    // [num_layers, n*L, H, 128]
  const __nv_bfloat16* save_v;  // [num_layers, n*L, HV, 128]
  const float* save_gb;         // [num_layers, n*L, HV, 2]
  const int* hit;               // [n]
  int n, L, H, HV, num_layers;
  int R;  // request capacity of the save buffers (layer stride R*L rows,
          // R*(L+2) slots)
};

// ---- leaf math
// Leaf j from S_j with 10 shuffles: out_r = ld * (S_j q')_r + delta_r *
// (k'.q'), delta_r = (v_r - ld * (S_j k')_r) * beta (k', q' the leaf's
// normalised k and scaled q). The two row dots of a warp's 4 rows are reduced
// together by a reduce-scatter (xor 16: 4 shuffles, xor 8: 2, xor 4: 1, then
// xor 2 and xor 1 inside each lane quad) and paired by one more shuffle. Lane L
// ends with (hk, hq) of row r = 2 * bit4(L) + bit3(L). Not bitwise equal to a
// chain row (fp32 summation order); the verify and tree_commit2 use the same
// arithmetic, so the committed delta is the leaf output's.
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

struct CommitCopyArgs {
  // conv fix-up: conv_state[block, :, j + 3] := save_x[leaf j]
  const int64_t* conv_ptrs;  // [num_gdn] bf16 conv pools
  int64_t cs_seq, cs_dim, cs_tok;
  const int* save_slots;        // [num_gdn, n, L+2]; entry L+1 = conv block
  const __nv_bfloat16* save_x;  // [num_gdn, n*L, conv_dim]
  int conv_dim, num_gdn;
  // attention fix-up: K/V at the slot of chain row j+1 := the leaf's K/V
  const int64_t* key_ptrs;    // [num_attn]
  const int64_t* value_ptrs;  // [num_attn]
  int64_t kv_blk, kv_tok,
      kv_head;  // element strides of the [blocks, block_size, H, D] views
  int block_size, num_kv_heads, head_dim, num_attn;
  const int64_t* kv_slots;       // [n*L]: slot of chain row j+1 for leaf j
  const __nv_bfloat16* save_kv;  // [num_attn, n*L, 2, num_kv_heads, head_dim]
  const int* hit;
  int n, L, R;
};

// ---- tree_accept: a = num_sampled - 1 (the first-miss row, or K if every
// draft was accepted). A hit when a < L and the leaf at row a equals the
// target's token there (sampled[a]); then the leaf row's argmax becomes token a
// + 1.
template <typename TokT>
__global__ void tree_accept_kernel(TokT* sampled, int64_t sampled_stride,
                                   int* num_sampled, int* num_rejected,
                                   const int64_t* leaf_tokens,
                                   const int64_t* leaf_argmax, int* hit,
                                   int64_t* stats, int n, int L,
                                   int num_drafts) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= n) {
    return;
  }
  const int ns = num_sampled[r];
  const int a = ns - 1;
  int h = -1;
  if (a >= 0 && a < L && a < num_drafts) {
    const int64_t target =
        static_cast<int64_t>(sampled[r * sampled_stride + a]);
    if (leaf_tokens[r * L + a] == target) {
      sampled[r * sampled_stride + a + 1] =
          static_cast<TokT>(leaf_argmax[r * L + a]);
      num_sampled[r] = ns + 1;
      num_rejected[r] = num_rejected[r] - 1;
      h = a;
    }
  }
  hit[r] = h;
  if (stats != nullptr) {
    atomicAdd(reinterpret_cast<unsigned long long*>(stats), 1ull);  // rounds
    if (a >= 0 && a < L) {
      atomicAdd(reinterpret_cast<unsigned long long*>(stats + 1 + L + a),
                1ull);  // first miss at row a < L
    }
    if (h >= 0) {
      atomicAdd(reinterpret_cast<unsigned long long*>(stats + 1 + h),
                1ull);  // hits at row h
    }
  }
}

// ---- tree attention, local part: the prefix (keys at positions < P) was done
// by one FA call for every row (o_pre, lse_pre, natural log). Here each row
// also attends to the in-flight keys: chain row i -> chain rows 0..i; leaf j ->
// chain rows 0..j and itself; merged with the prefix by LSE. In place on out
// (out may alias o_pre). One warp per (row, q head). Rows: [0, n*W) chain
// (request r = u / W), then n*L leaves (request r = idx / L). Saves leaf K/V.
__global__ void tree_attn_local_kernel(
    const __nv_bfloat16* __restrict__ q, int64_t q_row, int64_t q_head,
    const __nv_bfloat16* __restrict__ k, int64_t k_row, int64_t k_head,
    const __nv_bfloat16* __restrict__ v, int64_t v_row, int64_t v_head,
    const __nv_bfloat16* o_pre, int64_t op_row, int64_t op_head,
    const float* __restrict__ lse, int64_t lse_head, int64_t lse_row,
    __nv_bfloat16* out, int64_t o_row, int64_t o_head,
    __nv_bfloat16* __restrict__ save_kv, int n, int W, int L, int num_heads,
    int num_kv_heads, float scale) {
  constexpr int D = 256;
  constexpr int PER = D / 32;  // 8 dims per lane
  const int warps = blockDim.x >> 5;
  const int item = blockIdx.x * warps + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int N = n * W;
  const int M = N + n * L;
  if (item >= M * num_heads) {
    return;
  }
  const int u = item / num_heads;
  const int head = item % num_heads;
  const int kvh = head / (num_heads / num_kv_heads);
  int first, last, self = -1;
  if (u < N) {
    first = (u / W) * W;
    last = u;
  } else {
    const int idx = u - N;
    first = (idx / L) * W;
    last = first + idx % L;
    self = u;
  }
  float qv[PER];
  const __nv_bfloat16* qq = q + u * q_row + head * q_head + lane * PER;
#pragma unroll
  for (int i = 0; i < PER; ++i) qv[i] = __bfloat162float(qq[i]);
  const float l_pre = lse[head * lse_head + u * lse_row];
  // pass 1: scores (at most W + 1 keys), running max
  float sc[kMaxMtpTokens + 1];
  int nk = 0;
  float m = l_pre;
  for (int key = first; key <= last + (self >= 0 ? 1 : 0); ++key) {
    const int row = key <= last ? key : self;
    const __nv_bfloat16* kk = k + row * k_row + kvh * k_head + lane * PER;
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < PER; ++i) s += qv[i] * __bfloat162float(kk[i]);
    s = warp_reduce_sum(s) * scale;
    sc[nk++] = s;
    m = fmaxf(m, s);
  }
  // pass 2: weights and the weighted sum of in-flight values, plus the prefix
  // part
  const float w_pre =
      __expf(l_pre - m);  // 0 when there is no prefix (lse = -inf)
  float denom = w_pre;
  float acc[PER];
  const __nv_bfloat16* op = o_pre + u * op_row + head * op_head + lane * PER;
#pragma unroll
  for (int i = 0; i < PER; ++i)
    acc[i] = w_pre > 0.0f ? __bfloat162float(op[i]) * w_pre : 0.0f;
  int idx = 0;
  for (int key = first; key <= last + (self >= 0 ? 1 : 0); ++key, ++idx) {
    const int row = key <= last ? key : self;
    const float p = __expf(sc[idx] - m);
    denom += p;
    const __nv_bfloat16* vv = v + row * v_row + kvh * v_head + lane * PER;
#pragma unroll
    for (int i = 0; i < PER; ++i) acc[i] += p * __bfloat162float(vv[i]);
  }
  const float inv = 1.0f / denom;
  __nv_bfloat16* oo = out + u * o_row + head * o_head + lane * PER;
#pragma unroll
  for (int i = 0; i < PER; ++i) oo[i] = __float2bfloat16(acc[i] * inv);
  if (save_kv != nullptr && self >= 0 &&
      head % (num_heads / num_kv_heads) == 0) {
    const int leaf = u - N;
    const __nv_bfloat16* kk = k + u * k_row + kvh * k_head + lane * PER;
    const __nv_bfloat16* vv = v + u * v_row + kvh * v_head + lane * PER;
    __nv_bfloat16* sk =
        save_kv + (static_cast<int64_t>(leaf) * 2 * num_kv_heads + kvh) * D +
        lane * PER;
    __nv_bfloat16* sv =
        save_kv +
        (static_cast<int64_t>(leaf) * 2 * num_kv_heads + num_kv_heads + kvh) *
            D +
        lane * PER;
#pragma unroll
    for (int i = 0; i < PER; ++i) {
      sk[i] = kk[i];
      sv[i] = vv[i];
    }
  }
}

// tree_attn_local2: as tree_attn_local, one block per (row, kv head) with one
// warp per q head of the GQA group; the in-flight K/V rows are staged in shared
// memory once per block, and the (at most W + 1) per-key reductions are
// unrolled so they overlap.
template <int kGroup>
__global__ void tree_attn_local2_kernel(
    const __nv_bfloat16* __restrict__ q, int64_t q_row, int64_t q_head,
    const __nv_bfloat16* __restrict__ k, int64_t k_row, int64_t k_head,
    const __nv_bfloat16* __restrict__ v, int64_t v_row, int64_t v_head,
    const __nv_bfloat16* o_pre, int64_t op_row, int64_t op_head,
    const float* __restrict__ lse, int64_t lse_head, int64_t lse_row,
    __nv_bfloat16* out, int64_t o_row, int64_t o_head,
    __nv_bfloat16* __restrict__ save_kv, int n, int W, int L, int num_kv_heads,
    float scale) {
  constexpr int D = 256;
  constexpr int PER = D / 32;
  constexpr int kMaxKeys = kMaxMtpTokens + 1;
  __shared__ __align__(16) __nv_bfloat16 sk[kMaxKeys][D];
  __shared__ __align__(16) __nv_bfloat16 sv[kMaxKeys][D];
  const int u = blockIdx.x;
  const int kvh = blockIdx.y;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int N = n * W;
  int first, last, self = -1;
  if (u < N) {
    first = (u / W) * W;
    last = u;
  } else {
    const int idx = u - N;
    first = (idx / L) * W;
    last = first + idx % L;
    self = u;
  }
  const int nk = last - first + 1 + (self >= 0 ? 1 : 0);
  // stage K/V rows (16-byte vectors)
  for (int e = threadIdx.x; e < nk * (D / 8); e += blockDim.x) {
    const int key = e / (D / 8);
    const int off = (e % (D / 8)) * 8;
    const int row = key < last - first + 1 ? first + key : self;
    *reinterpret_cast<uint4*>(&sk[key][off]) =
        *reinterpret_cast<const uint4*>(k + row * k_row + kvh * k_head + off);
    *reinterpret_cast<uint4*>(&sv[key][off]) =
        *reinterpret_cast<const uint4*>(v + row * v_row + kvh * v_head + off);
  }
  if (save_kv != nullptr && self >= 0) {
    const int leaf = u - N;
    for (int e = threadIdx.x; e < D; e += blockDim.x) {
      save_kv[(static_cast<int64_t>(leaf) * 2 * num_kv_heads + kvh) * D + e] =
          k[self * k_row + kvh * k_head + e];
      save_kv[(static_cast<int64_t>(leaf) * 2 * num_kv_heads + num_kv_heads +
               kvh) *
                  D +
              e] = v[self * v_row + kvh * v_head + e];
    }
  }
  __syncthreads();
  const int head = kvh * kGroup + warp;
  float qv[PER];
  {
    const uint4 raw = *reinterpret_cast<const uint4*>(
        q + u * q_row + head * q_head + lane * PER);
    const __nv_bfloat16* qb = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
    for (int i = 0; i < PER; ++i) qv[i] = __bfloat162float(qb[i]);
  }
  float sc[kMaxKeys];
#pragma unroll
  for (int key = 0; key < kMaxKeys; ++key) {
    float s = 0.0f;
    if (key < nk) {
      const uint4 raw = *reinterpret_cast<const uint4*>(&sk[key][lane * PER]);
      const __nv_bfloat16* kb = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
      for (int i = 0; i < PER; ++i) s += qv[i] * __bfloat162float(kb[i]);
    }
    sc[key] = s;
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
    for (int key = 0; key < kMaxKeys; ++key) {
      sc[key] += __shfl_xor_sync(0xffffffffu, sc[key], offset);
    }
  }
  const float l_pre = lse[head * lse_head + u * lse_row];
  float m = l_pre;
#pragma unroll
  for (int key = 0; key < kMaxKeys; ++key) {
    sc[key] *= scale;
    if (key < nk) m = fmaxf(m, sc[key]);
  }
  const float w_pre = __expf(l_pre - m);
  float denom = w_pre;
  float acc[PER];
  {
    const uint4 raw = *reinterpret_cast<const uint4*>(
        o_pre + u * op_row + head * op_head + lane * PER);
    const __nv_bfloat16* ob = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
    for (int i = 0; i < PER; ++i)
      acc[i] = w_pre > 0.0f ? __bfloat162float(ob[i]) * w_pre : 0.0f;
  }
#pragma unroll
  for (int key = 0; key < kMaxKeys; ++key) {
    if (key < nk) {
      const float p = __expf(sc[key] - m);
      denom += p;
      const uint4 raw = *reinterpret_cast<const uint4*>(&sv[key][lane * PER]);
      const __nv_bfloat16* vb = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
      for (int i = 0; i < PER; ++i) acc[i] += p * __bfloat162float(vb[i]);
    }
  }
  const float inv = 1.0f / denom;
  uint4 res;
  __nv_bfloat16* rb = reinterpret_cast<__nv_bfloat16*>(&res);
#pragma unroll
  for (int i = 0; i < PER; ++i) rb[i] = __float2bfloat16(acc[i] * inv);
  *reinterpret_cast<uint4*>(out + u * o_row + head * o_head + lane * PER) = res;
}

// ---- row_argmax_excl: for each row r of a [rows, V] bf16 (or fp32) logits
// matrix, the index of the largest value whose index differs from exclude[r]
// (exclude < 0: plain argmax); ties -> the lowest index. Two kernels: per-chunk
// partial keys (ordered value bits << 32 | ~index), then one warp per row
// reduces them.
__device__ __forceinline__ uint32_t ordered_bits(float f) {
  const uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

template <typename T>
__global__ void row_argmax_partial_kernel(
    const T* __restrict__ logits, int64_t row_stride, int V,
    const int64_t* __restrict__ exclude, int64_t excl_stride,
    unsigned long long* __restrict__ partial, int chunks) {
  const int r = blockIdx.y;
  const int c = blockIdx.x;
  const int per = (V + chunks - 1) / chunks;
  const int lo = c * per;
  const int hi = min(V, lo + per);
  const int64_t ex = exclude != nullptr ? exclude[r * excl_stride] : -1;
  const T* row = logits + r * row_stride;
  unsigned long long best = 0ull;
  for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) {
    if (i == ex) continue;
    float f;
    if constexpr (sizeof(T) == 2) {
      f = __bfloat162float(row[i]);
    } else {
      f = static_cast<float>(row[i]);
    }
    const unsigned long long key =
        (static_cast<unsigned long long>(ordered_bits(f)) << 32) |
        static_cast<unsigned long long>(~static_cast<uint32_t>(i));
    best = key > best ? key : best;
  }
  for (int off = 16; off > 0; off >>= 1) {
    const unsigned long long o = __shfl_xor_sync(0xffffffffu, best, off);
    best = o > best ? o : best;
  }
  __shared__ unsigned long long warp_best[32];
  if ((threadIdx.x & 31) == 0) warp_best[threadIdx.x >> 5] = best;
  __syncthreads();
  if (threadIdx.x < 32) {
    best = threadIdx.x < (blockDim.x >> 5) ? warp_best[threadIdx.x] : 0ull;
    for (int off = 16; off > 0; off >>= 1) {
      const unsigned long long o = __shfl_xor_sync(0xffffffffu, best, off);
      best = o > best ? o : best;
    }
    if (threadIdx.x == 0) partial[r * chunks + c] = best;
  }
}

__global__ void row_argmax_final_kernel(
    const unsigned long long* __restrict__ partial, int chunks,
    int64_t* __restrict__ out, int64_t out_stride, int rows) {
  const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (r >= rows) return;
  unsigned long long best = 0ull;
  for (int c = lane; c < chunks; c += 32) {
    const unsigned long long o = partial[r * chunks + c];
    best = o > best ? o : best;
  }
  for (int off = 16; off > 0; off >>= 1) {
    const unsigned long long o = __shfl_xor_sync(0xffffffffu, best, off);
    best = o > best ? o : best;
  }
  if (lane == 0)
    out[r * out_stride] =
        static_cast<int64_t>(~static_cast<uint32_t>(best & 0xffffffffull));
}

constexpr int kMaxLeaves16 = 16;

// ---- conv_tree2: the verify's causal convolution over chain and leaf rows,
// block-parallel. A block owns kConv2Ch channels of one request. Phase 1 loads
// every input it needs (conv-state history columns offset..offset+2 [+3], chain
// rows, leaf rows) into shared memory; after one barrier each thread computes
// outputs (row, channel) independently and writes them, the new conv state and
// save_x. All reads happen before any write (x and the conv state are updated
// in place), blocks touch disjoint channels. Each output is bias, then taps c0,
// c1, c2 and x in that order with bf16-rounded products, then Triton's silu.
constexpr int kConv2Ch = 32;
constexpr int kConv2Threads = 256;
constexpr int kConv2Groups = kConv2Threads / kConv2Ch;

__global__ __launch_bounds__(kConv2Threads) void conv_tree2_kernel(
    __nv_bfloat16* __restrict__ x, int64_t x_row,
    __nv_bfloat16* __restrict__ cstate, int64_t cs_seq, int64_t cs_dim,
    int64_t cs_tok, int state_len, const __nv_bfloat16* __restrict__ w,
    int64_t w_dim, int64_t w_width, const __nv_bfloat16* __restrict__ bias,
    const int* __restrict__ state_indices, int width,
    const int* __restrict__ num_accepted, const int* __restrict__ cu_seqlens,
    int dim, int leaf_row0, int L, __nv_bfloat16* __restrict__ save_x) {
  __shared__ __nv_bfloat16
      s_seq[3 + kMaxMtpTokens]
           [kConv2Ch];  // hist0..2, then chain x_0..x_{seqlen-1}
  __shared__ __nv_bfloat16
      s_c3[kConv2Ch];  // old column offset+3 (only when keep > 2)
  __shared__ __nv_bfloat16 s_leaf[kMaxLeaves16][kConv2Ch];
  const int r = blockIdx.x;
  const int lc = threadIdx.x % kConv2Ch;
  const int grp = threadIdx.x / kConv2Ch;
  const int c = blockIdx.y * kConv2Ch + lc;
  const int64_t blk = state_indices[r * width];
  if (blk == 0) {
    return;
  }
  const int bos = cu_seqlens[r];
  const int seqlen = cu_seqlens[r + 1] - bos;
  if (seqlen <= 0) {
    return;
  }
  const bool valid = c < dim;
  const int keep = state_len - seqlen;
  const int offset = num_accepted[r] - 1;
  const int nl = L < seqlen - 1 ? L : seqlen - 1;
  __nv_bfloat16* cs = cstate + blk * cs_seq + static_cast<int64_t>(c) * cs_dim;
  // phase 1: inputs. item i: 0..2 history, 3 = c3, 4..4+seqlen chain rows, then
  // leaves
  const int items = 4 + seqlen + nl;
  if (valid) {
    for (int i = grp; i < items; i += kConv2Groups) {
      if (i < 3) {
        s_seq[i][lc] = cs[(offset + i) * cs_tok];
      } else if (i == 3) {
        if (keep > 2) s_c3[lc] = cs[(offset + 3) * cs_tok];
      } else if (i < 4 + seqlen) {
        const int t = i - 4;
        s_seq[3 + t][lc] = x[static_cast<int64_t>(bos + t) * x_row + c];
      } else {
        const int j = i - 4 - seqlen;
        s_leaf[j][lc] =
            x[static_cast<int64_t>(leaf_row0 + r * L + j) * x_row + c];
      }
    }
  }
  __syncthreads();
  if (!valid) {
    return;
  }
  const __nv_bfloat16* wc = w + static_cast<int64_t>(c) * w_dim;
  const float w0 = __bfloat162float(wc[0]), w1 = __bfloat162float(wc[w_width]);
  const float w2 = __bfloat162float(wc[2 * w_width]),
              w3 = __bfloat162float(wc[3 * w_width]);
  const float acc0 = bias != nullptr ? __bfloat162float(bias[c]) : 0.0f;
  auto tap = [](float acc, __nv_bfloat16 xv, float wv) {
    return acc +
           __bfloat162float(__float2bfloat16_rn(__bfloat162float(xv) * wv));
  };
  auto silu_out = [](float acc) {
    const float e = ex2_approx(__fmul_rn(-acc, 1.4426950408889634f));
    return __float2bfloat16_rn(div_full(acc, 1.0f + e));
  };
  // phase 2: outputs (chain row t: window seq[t], seq[t+1], seq[t+2], x_t; leaf
  // j: seq[j+1], seq[j+2], seq[j+3], xl_j)
  const int outs = seqlen + nl;
  for (int o = grp; o < outs; o += kConv2Groups) {
    if (o < seqlen) {
      const int t = o;
      float acc = acc0;
      acc = tap(acc, s_seq[t][lc], w0);
      acc = tap(acc, s_seq[t + 1][lc], w1);
      acc = tap(acc, s_seq[t + 2][lc], w2);
      acc = tap(acc, s_seq[t + 3][lc], w3);
      x[static_cast<int64_t>(bos + t) * x_row + c] = silu_out(acc);
    } else {
      const int j = o - seqlen;
      float la = acc0;
      la = tap(la, s_seq[j + 1][lc], w0);
      la = tap(la, s_seq[j + 2][lc], w1);
      la = tap(la, s_seq[j + 3][lc], w2);
      la = tap(la, s_leaf[j][lc], w3);
      x[static_cast<int64_t>(leaf_row0 + r * L + j) * x_row + c] = silu_out(la);
      if (save_x != nullptr)
        save_x[static_cast<int64_t>(r * L + j) * dim + c] = s_leaf[j][lc];
    }
  }
  // new conv state = [old[offset + 1 + k] for k < keep] ++ chain x rows
  for (int k = grp; k < keep + seqlen; k += kConv2Groups) {
    __nv_bfloat16 val;
    if (k < keep) {
      val = k == 0 ? s_seq[1][lc] : (k == 1 ? s_seq[2][lc] : s_c3[lc]);
    } else {
      val = s_seq[3 + (k - keep)][lc];
    }
    cs[static_cast<int64_t>(k) * cs_tok] = val;
  }
}

// ---- tree_commit2: one launch for the GDN state (mode 7: the leaf's delta
// recomputed from its saved inputs; mode 8: an axpy with a saved delta), the
// conv column and the attention K/V rows. GDN blocks cover CPB chunks each (CPB
// = 4 shrinks the grid 4x: most rounds have no hit and every block exits at
// once). Extra blocks do the copies.
struct Commit2Args {
  CommitGdnArgs g;
  CommitCopyArgs c;
  const float* save_delta;  // [num_layers, R*L, HV, 128] (mode 8)
  int gdn_blocks;           // num_gdn * n * HV * (kNumChunks / CPB)
};

template <int VPK, int MODE, int CPB>
__global__ __launch_bounds__(kThreads) void tree_commit2_kernel(
    Commit2Args args) {
  const CommitGdnArgs& c = args.g;
  int bid = blockIdx.x;
  if (bid >= args.gdn_blocks) {
    // copies (block bid - gdn_blocks): the conv column and the attention K/V
    // rows of a leaf hit
    const CommitCopyArgs& cc = args.c;
    bid -= args.gdn_blocks;
    const int request = bid % cc.n;
    const int unit = bid / cc.n;
    const int j = cc.hit[request];
    if (j < 0) {
      return;
    }
    if (unit < cc.num_gdn) {
      const int layer = unit;
      const int block =
          cc.save_slots[(static_cast<int64_t>(layer) * cc.R + request) *
                            (cc.L + 2) +
                        cc.L + 1];
      if (block <= 0) {
        return;
      }
      __nv_bfloat16* cs =
          reinterpret_cast<__nv_bfloat16*>(cc.conv_ptrs[layer]) +
          static_cast<int64_t>(block) * cc.cs_seq +
          static_cast<int64_t>(j + 3) * cc.cs_tok;
      const __nv_bfloat16* x =
          cc.save_x +
          (static_cast<int64_t>(layer) * cc.R * cc.L + request * cc.L + j) *
              cc.conv_dim;
      for (int ch = threadIdx.x; ch < cc.conv_dim; ch += blockDim.x) {
        cs[static_cast<int64_t>(ch) * cc.cs_dim] = x[ch];
      }
      return;
    }
    const int layer = unit - cc.num_gdn;
    if (layer >= cc.num_attn) {
      return;
    }
    const int64_t slot = cc.kv_slots[request * cc.L + j];
    if (slot < 0) {
      return;
    }
    const int64_t blk = slot / cc.block_size;
    const int64_t off = slot % cc.block_size;
    __nv_bfloat16* kc = reinterpret_cast<__nv_bfloat16*>(cc.key_ptrs[layer]) +
                        blk * cc.kv_blk + off * cc.kv_tok;
    __nv_bfloat16* vc = reinterpret_cast<__nv_bfloat16*>(cc.value_ptrs[layer]) +
                        blk * cc.kv_blk + off * cc.kv_tok;
    const int per = cc.num_kv_heads * cc.head_dim;
    const __nv_bfloat16* src =
        cc.save_kv +
        ((static_cast<int64_t>(layer) * cc.R * cc.L + request * cc.L + j) * 2) *
            per;
    for (int e = threadIdx.x; e < per; e += blockDim.x) {
      const int hh = e / cc.head_dim;
      const int d = e % cc.head_dim;
      kc[hh * cc.kv_head + d] = src[e];
      vc[hh * cc.kv_head + d] = src[per + e];
    }
    return;
  }
  // GDN: bid -> (layer, request, value_head, chunk group)
  constexpr int kGroupsZ = kNumChunks / CPB;
  const int zg = bid % kGroupsZ;
  const int value_head = (bid / kGroupsZ) % c.HV;
  const int lr = bid / (kGroupsZ * c.HV);
  const int layer = lr / c.n;
  const int request = lr % c.n;
  const int j = c.hit[request];
  if (j < 0) {
    return;
  }
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int key_head = value_head / VPK;
  const int* slots =
      c.save_slots + (static_cast<int64_t>(layer) * c.R + request) * (c.L + 2);
  const int src = slots[j];
  const int dst = slots[j + 1];
  if (src <= 0 || dst <= 0) {
    return;
  }
  float* state = reinterpret_cast<float*>(c.state_ptrs[layer]);
  const int64_t row =
      static_cast<int64_t>(layer) * c.R * c.L + request * c.L + j;
  const float* kk = c.save_k + (row * c.H + key_head) * kDimK;
  const float ld = c.save_gb[(row * c.HV + value_head) * 2 + 0];
  const float lb = c.save_gb[(row * c.HV + value_head) * 2 + 1];
  const int k_base = lane * 4;
  const float4 lk4 = *reinterpret_cast<const float4*>(kk + k_base);
  const float lk[4] = {lk4.x, lk4.y, lk4.z, lk4.w};
  const float* s_src = state + static_cast<int64_t>(src) * c.state_slot +
                       static_cast<int64_t>(value_head) * kDimV * kDimK;
  float* s_dst = state + static_cast<int64_t>(dst) * c.state_slot +
                 static_cast<int64_t>(value_head) * kDimV * kDimK;
#pragma unroll
  for (int ci = 0; ci < CPB; ++ci) {
    const int chunk = zg * CPB + ci;
    int rows[kRowsPerWarp];
    float h[kRowsPerWarp][4];
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
      rows[r] = warp + r * kWarps;
      const float4 sv = *reinterpret_cast<const float4*>(
          s_src + (chunk * kChunkV + rows[r]) * kDimK + k_base);
      h[r][0] = sv.x;
      h[r][1] = sv.y;
      h[r][2] = sv.z;
      h[r][3] = sv.w;
    }
    if constexpr (MODE == 7) {
      // the leaf's delta, as the verify computed it (leaf_dots_rs)
      const __nv_bfloat16* vv =
          c.save_v + (row * c.HV + value_head) * kDimV + chunk * kChunkV;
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
        *reinterpret_cast<float4*>(s_dst + (chunk * kChunkV + rows[r]) * kDimK +
                                   k_base) =
            make_float4(o[0], o[1], o[2], o[3]);
      }
    } else {
      const float* dl =
          args.save_delta + (row * c.HV + value_head) * kDimV + chunk * kChunkV;
#pragma unroll
      for (int r = 0; r < kRowsPerWarp; ++r) {
        const float delta = dl[rows[r]];
        float o[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          o[i] = __fmaf_rn(lk[i], delta, __fmul_rn(h[r][i], ld));
        }
        *reinterpret_cast<float4*>(s_dst + (chunk * kChunkV + rows[r]) * kDimK +
                                   k_base) =
            make_float4(o[0], o[1], o[2], o[3]);
      }
    }
  }
}

// ---- tree_prep: the leaf tail of the verify inputs in one launch (replaces
// 4-5 small torch ops in the graph): ids[N + i] = leaf_in[i]; positions[d][N +
// i] = positions[d][src_i]; kv_slots[i] = slot_mapping[src_i] (src_i = r W + j
// + 1, i = r L + j); pre_seqused[r] (and [n + r] when n > 1) = seq_lens[r] - W;
// embeds[N + i] = embed_weight[leaf_in[i]] (blocks 1..n L, when given). All
// copies: bitwise equal to the torch ops by construction.
template <typename IdT>
__global__ void tree_prep_kernel(IdT* ids, int64_t* pos, int64_t pos_dim_stride,
                                 int pos_dims, const int* seq_lens,
                                 int* pre_seqused, const int64_t* slot_mapping,
                                 int64_t* kv_slots, const int64_t* leaf_in,
                                 __nv_bfloat16* emb, int64_t emb_row,
                                 const __nv_bfloat16* embed_w,
                                 int64_t embed_row, int hidden, int n, int W,
                                 int L) {
  const int N = n * W;
  const int nl = n * L;
  if (blockIdx.x == 0) {
    for (int e = threadIdx.x; e < nl * (2 + pos_dims) + (n > 1 ? 2 * n : n);
         e += blockDim.x) {
      if (e < nl) {
        if (ids != nullptr) ids[N + e] = static_cast<IdT>(leaf_in[e]);
      } else if (e < 2 * nl) {
        const int i = e - nl;
        const int src = (i / L) * W + (i % L) + 1;
        if (slot_mapping != nullptr) kv_slots[i] = slot_mapping[src];
      } else if (e < nl * (2 + pos_dims)) {
        const int k = e - 2 * nl;
        const int d = k / nl;
        const int i = k % nl;
        const int src = (i / L) * W + (i % L) + 1;
        pos[d * pos_dim_stride + N + i] = pos[d * pos_dim_stride + src];
      } else {
        const int k = e - nl * (2 + pos_dims);
        if (pre_seqused != nullptr) pre_seqused[k] = seq_lens[k % n] - W;
      }
    }
    return;
  }
  const int i = blockIdx.x - 1;
  if (emb == nullptr || i >= nl) return;
  const int64_t tok = leaf_in[i];
  const uint4* srcp = reinterpret_cast<const uint4*>(embed_w + tok * embed_row);
  uint4* dstp =
      reinterpret_cast<uint4*>(emb + static_cast<int64_t>(N + i) * emb_row);
  for (int e = threadIdx.x; e < hidden / 8; e += blockDim.x) {
    dstp[e] = srcp[e];
  }
}

}  // namespace

// ================================================== host ops
// ===================================================

static const void* opt_ptr(const c10::optional<at::Tensor>& t) {
  return t.has_value() && t->defined() && t->numel() > 0 ? t->data_ptr()
                                                         : nullptr;
}

void tree_accept(at::Tensor& sampled, at::Tensor& num_sampled,
                 at::Tensor& num_rejected, at::Tensor const& leaf_tokens,
                 at::Tensor const& leaf_argmax, at::Tensor& hit,
                 c10::optional<at::Tensor> const& stats, int64_t num_leaves,
                 int64_t num_drafts) {
  TORCH_CHECK(num_sampled.scalar_type() == at::kInt &&
              num_rejected.scalar_type() == at::kInt &&
              hit.scalar_type() == at::kInt);
  TORCH_CHECK(leaf_tokens.scalar_type() == at::kLong &&
              leaf_argmax.scalar_type() == at::kLong);
  TORCH_CHECK(sampled.dim() == 2 && sampled.stride(1) == 1);
  const int n = static_cast<int>(num_sampled.size(0));
  if (n == 0) return;
  c10::cuda::CUDAGuard const device_guard(sampled.device());
  const cudaStream_t stream =
      at::cuda::getCurrentCUDAStream(sampled.get_device());
  int64_t* st = static_cast<int64_t*>(const_cast<void*>(opt_ptr(stats)));
  const int threads = 32;
  const int blocks = (n + threads - 1) / threads;
  if (sampled.scalar_type() == at::kLong) {
    tree_accept_kernel<int64_t><<<blocks, threads, 0, stream>>>(
        sampled.data_ptr<int64_t>(), sampled.stride(0),
        num_sampled.data_ptr<int>(), num_rejected.data_ptr<int>(),
        leaf_tokens.data_ptr<int64_t>(), leaf_argmax.data_ptr<int64_t>(),
        hit.data_ptr<int>(), st, n, static_cast<int>(num_leaves),
        static_cast<int>(num_drafts));
  } else {
    TORCH_CHECK(sampled.scalar_type() == at::kInt);
    tree_accept_kernel<int><<<blocks, threads, 0, stream>>>(
        sampled.data_ptr<int>(), sampled.stride(0), num_sampled.data_ptr<int>(),
        num_rejected.data_ptr<int>(), leaf_tokens.data_ptr<int64_t>(),
        leaf_argmax.data_ptr<int64_t>(), hit.data_ptr<int>(), st, n,
        static_cast<int>(num_leaves), static_cast<int>(num_drafts));
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "tree_accept launch failed");
}

void tree_attn_local(at::Tensor const& q, at::Tensor const& k,
                     at::Tensor const& v, at::Tensor const& o_pre,
                     at::Tensor const& lse, at::Tensor& out,
                     c10::optional<at::Tensor> const& save_kv, int64_t n,
                     int64_t W, int64_t L, double scale) {
  // q, o_pre, out: [M, Hq, 256]; k, v: [M, Hk, 256]; lse: [Hq, M] (any
  // strides), M = n * (W + L)
  TORCH_CHECK(q.dim() == 3 && k.dim() == 3 && v.dim() == 3 &&
              o_pre.dim() == 3 && out.dim() == 3 && lse.dim() == 2);
  TORCH_CHECK(q.size(2) == 256 && q.stride(2) == 1 && k.stride(2) == 1 &&
                  v.stride(2) == 1 && o_pre.stride(2) == 1 &&
                  out.stride(2) == 1,
              "tree_attn_local: head_dim 256, contiguous");
  TORCH_CHECK(lse.scalar_type() == at::kFloat && W + 1 <= kMaxMtpTokens + 1);
  const int M = static_cast<int>(n * (W + L));
  TORCH_CHECK(q.size(0) >= M && out.size(0) >= M && lse.size(1) >= M);
  const int num_heads = static_cast<int>(q.size(1));
  const int num_kv_heads = static_cast<int>(k.size(1));
  c10::cuda::CUDAGuard const device_guard(q.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream(q.get_device());
  const int threads = 256;
  const int items = M * num_heads;
  const int blocks = (items + (threads / 32) - 1) / (threads / 32);
  if (num_heads == 6 * num_kv_heads && (q.stride(0) % 8) == 0 &&
      (k.stride(0) % 8) == 0 && (v.stride(0) % 8) == 0 &&
      (o_pre.stride(0) % 8) == 0 && (out.stride(0) % 8) == 0 &&
      (q.stride(1) % 8) == 0 && (k.stride(1) % 8) == 0 &&
      (v.stride(1) % 8) == 0 && (o_pre.stride(1) % 8) == 0 &&
      (out.stride(1) % 8) == 0) {
    const dim3 grid2(M, num_kv_heads);
    tree_attn_local2_kernel<6><<<grid2, 6 * 32, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q.data_ptr()), q.stride(0),
        q.stride(1), static_cast<const __nv_bfloat16*>(k.data_ptr()),
        k.stride(0), k.stride(1),
        static_cast<const __nv_bfloat16*>(v.data_ptr()), v.stride(0),
        v.stride(1), static_cast<const __nv_bfloat16*>(o_pre.data_ptr()),
        o_pre.stride(0), o_pre.stride(1), lse.data_ptr<float>(), lse.stride(0),
        lse.stride(1), static_cast<__nv_bfloat16*>(out.data_ptr()),
        out.stride(0), out.stride(1),
        static_cast<__nv_bfloat16*>(const_cast<void*>(opt_ptr(save_kv))),
        static_cast<int>(n), static_cast<int>(W), static_cast<int>(L),
        num_kv_heads, static_cast<float>(scale));
    TORCH_CHECK(cudaGetLastError() == cudaSuccess,
                "tree_attn_local2 launch failed");
    return;
  }
  tree_attn_local_kernel<<<blocks, threads, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(q.data_ptr()), q.stride(0), q.stride(1),
      static_cast<const __nv_bfloat16*>(k.data_ptr()), k.stride(0), k.stride(1),
      static_cast<const __nv_bfloat16*>(v.data_ptr()), v.stride(0), v.stride(1),
      static_cast<const __nv_bfloat16*>(o_pre.data_ptr()), o_pre.stride(0),
      o_pre.stride(1), lse.data_ptr<float>(), lse.stride(0), lse.stride(1),
      static_cast<__nv_bfloat16*>(out.data_ptr()), out.stride(0), out.stride(1),
      static_cast<__nv_bfloat16*>(const_cast<void*>(opt_ptr(save_kv))),
      static_cast<int>(n), static_cast<int>(W), static_cast<int>(L), num_heads,
      num_kv_heads, static_cast<float>(scale));
  TORCH_CHECK(cudaGetLastError() == cudaSuccess,
              "tree_attn_local launch failed");
}

void row_argmax_excl(at::Tensor const& logits,
                     c10::optional<at::Tensor> const& exclude, at::Tensor& out,
                     at::Tensor& partial) {
  // logits [rows, >= V] (row stride any, last dim contiguous), exclude [rows]
  // int64 (strided ok) or None, out [rows] int64 (strided ok), partial
  // uint64/int64 scratch [rows * chunks]
  TORCH_CHECK(logits.dim() == 2 && logits.stride(1) == 1);
  TORCH_CHECK(out.scalar_type() == at::kLong &&
              partial.scalar_type() == at::kLong);
  const int rows = static_cast<int>(logits.size(0));
  const int V = static_cast<int>(logits.size(1));
  if (rows == 0) return;
  const int chunks = static_cast<int>(partial.numel() / rows);
  TORCH_CHECK(chunks >= 1 && chunks <= 1024);
  c10::cuda::CUDAGuard const device_guard(logits.device());
  const cudaStream_t stream =
      at::cuda::getCurrentCUDAStream(logits.get_device());
  const int64_t* ex = nullptr;
  int64_t ex_stride = 0;
  if (exclude.has_value() && exclude->defined()) {
    TORCH_CHECK(exclude->scalar_type() == at::kLong &&
                exclude->numel() >= rows);
    ex = exclude->data_ptr<int64_t>();
    ex_stride = exclude->dim() > 0 ? exclude->stride(0) : 0;
  }
  auto* pp = reinterpret_cast<unsigned long long*>(partial.data_ptr<int64_t>());
  const dim3 grid(chunks, rows);
  if (logits.scalar_type() == at::kBFloat16) {
    row_argmax_partial_kernel<__nv_bfloat16><<<grid, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(logits.data_ptr()), logits.stride(0),
        V, ex, ex_stride, pp, chunks);
  } else {
    TORCH_CHECK(logits.scalar_type() == at::kFloat);
    row_argmax_partial_kernel<float>
        <<<grid, 256, 0, stream>>>(logits.data_ptr<float>(), logits.stride(0),
                                   V, ex, ex_stride, pp, chunks);
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess,
              "row_argmax_partial launch failed");
  row_argmax_final_kernel<<<(rows + 7) / 8, 256, 0, stream>>>(
      pp, chunks, out.data_ptr<int64_t>(), out.dim() > 0 ? out.stride(0) : 1,
      rows);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess,
              "row_argmax_final launch failed");
}

// ============================================ second part: host ops
// ============================================
void conv_tree2(at::Tensor& x, at::Tensor& conv_state, at::Tensor const& weight,
                c10::optional<at::Tensor> const& bias,
                at::Tensor const& state_indices, at::Tensor const& num_accepted,
                at::Tensor const& cu_seqlens, int64_t num_chain_rows,
                int64_t num_leaves, c10::optional<at::Tensor> const& save_x) {
  using at::ScalarType;
  TORCH_CHECK(x.scalar_type() == ScalarType::BFloat16 && x.dim() == 2 &&
              x.stride(1) == 1);
  TORCH_CHECK(conv_state.scalar_type() == ScalarType::BFloat16 &&
              conv_state.dim() == 3);
  TORCH_CHECK(weight.dim() == 2 && weight.size(1) == 4 &&
              weight.scalar_type() == ScalarType::BFloat16);
  TORCH_CHECK(state_indices.dim() == 2 && state_indices.is_contiguous() &&
              state_indices.scalar_type() == ScalarType::Int);
  TORCH_CHECK(num_accepted.is_contiguous() && cu_seqlens.is_contiguous());
  TORCH_CHECK(num_leaves >= 0 && num_leaves <= kMaxLeaves16,
              "conv_tree2: 0 <= L <= 16");
  const int dim = static_cast<int>(x.size(1));
  TORCH_CHECK(conv_state.size(1) == dim && weight.size(0) == dim);
  const int n = static_cast<int>(state_indices.size(0));
  const int state_len = static_cast<int>(conv_state.size(2));
  const int width = static_cast<int>(state_indices.size(1));
  TORCH_CHECK(width <= kMaxMtpTokens,
              "conv_tree2: <= 17 chain rows per request");
  TORCH_CHECK(state_len - width >= 0 && state_len - width <= 3,
              "conv_tree2: uniform rows, keep <= 3");
  TORCH_CHECK(x.size(0) >= num_chain_rows + n * num_leaves);
  if (n == 0) return;
  c10::cuda::CUDAGuard const device_guard(x.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device());
  const dim3 grid(n, (dim + kConv2Ch - 1) / kConv2Ch);
  conv_tree2_kernel<<<grid, kConv2Threads, 0, stream>>>(
      static_cast<__nv_bfloat16*>(x.data_ptr()), x.stride(0),
      static_cast<__nv_bfloat16*>(conv_state.data_ptr()), conv_state.stride(0),
      conv_state.stride(1), conv_state.stride(2), state_len,
      static_cast<const __nv_bfloat16*>(weight.data_ptr()), weight.stride(0),
      weight.stride(1), static_cast<const __nv_bfloat16*>(opt_ptr(bias)),
      state_indices.data_ptr<int>(), width, num_accepted.data_ptr<int>(),
      cu_seqlens.data_ptr<int>(), dim, static_cast<int>(num_chain_rows),
      static_cast<int>(num_leaves),
      static_cast<__nv_bfloat16*>(const_cast<void*>(opt_ptr(save_x))));
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "conv_tree2 launch failed");
}

// ints: [0..15] the strides and sizes of the GDN and attention layers
// (tree_verify._commit_leaf_hits), [16] mode (7 recompute | 8 saved delta),
// [17] chunks per GDN block (1 | 4)
void tree_commit2(at::Tensor const& hit, at::Tensor const& state_ptrs,
                  at::Tensor const& save_slots, at::Tensor const& save_k,
                  at::Tensor const& save_v, at::Tensor const& save_gb,
                  c10::optional<at::Tensor> const& save_delta,
                  at::Tensor const& conv_ptrs, at::Tensor const& save_x,
                  at::Tensor const& key_ptrs, at::Tensor const& value_ptrs,
                  at::Tensor const& kv_slots, at::Tensor const& save_kv,
                  std::vector<int64_t> ints) {
  TORCH_CHECK(ints.size() == 18, "tree_commit2: 18 ints");
  const int mode = static_cast<int>(ints[16]);
  const int cpb = static_cast<int>(ints[17]);
  TORCH_CHECK(mode == 7 || mode == 8, "tree_commit2: mode 7 or 8");
  TORCH_CHECK(cpb == 1 || cpb == 4, "tree_commit2: 1 or 4 chunks per block");
  c10::cuda::CUDAGuard const device_guard(hit.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream(hit.get_device());
  const int num_gdn = static_cast<int>(state_ptrs.numel());
  const int num_attn = static_cast<int>(key_ptrs.numel());
  const int H = static_cast<int>(ints[11]), HV = static_cast<int>(ints[12]);
  const int n = static_cast<int>(ints[13]), L = static_cast<int>(ints[14]),
            R = static_cast<int>(ints[15]);
  TORCH_CHECK(R >= n, "tree_commit2: R < n");
  if (n == 0 || L == 0) return;
  Commit2Args args{};
  CommitGdnArgs& g = args.g;
  if (num_gdn > 0) {
    g.state_ptrs = state_ptrs.data_ptr<int64_t>();
    g.state_slot = ints[0];
    g.save_slots = save_slots.data_ptr<int>();
    g.save_k = save_k.data_ptr<float>();
    g.save_v = static_cast<const __nv_bfloat16*>(save_v.data_ptr());
    g.save_gb = save_gb.data_ptr<float>();
  }
  g.hit = hit.data_ptr<int>();
  g.n = n;
  g.L = L;
  g.H = H;
  g.HV = HV;
  g.num_layers = num_gdn;
  g.R = R;
  args.save_delta = static_cast<const float*>(opt_ptr(save_delta));
  TORCH_CHECK(mode == 7 || args.save_delta != nullptr || num_gdn == 0,
              "tree_commit2: mode 8 needs save_delta");
  CommitCopyArgs& c = args.c;
  c.conv_ptrs = conv_ptrs.numel() > 0 ? conv_ptrs.data_ptr<int64_t>() : nullptr;
  c.cs_seq = ints[1];
  c.cs_dim = ints[2];
  c.cs_tok = ints[3];
  c.save_slots = save_slots.data_ptr<int>();
  c.save_x = static_cast<const __nv_bfloat16*>(save_x.data_ptr());
  c.conv_dim = static_cast<int>(ints[4]);
  c.num_gdn = num_gdn;
  c.key_ptrs = key_ptrs.numel() > 0 ? key_ptrs.data_ptr<int64_t>() : nullptr;
  c.value_ptrs =
      value_ptrs.numel() > 0 ? value_ptrs.data_ptr<int64_t>() : nullptr;
  c.kv_blk = ints[5];
  c.kv_tok = ints[6];
  c.kv_head = ints[7];
  c.block_size = static_cast<int>(ints[8]);
  c.num_kv_heads = static_cast<int>(ints[9]);
  c.head_dim = static_cast<int>(ints[10]);
  c.num_attn = num_attn;
  c.kv_slots = kv_slots.numel() > 0 ? kv_slots.data_ptr<int64_t>() : nullptr;
  c.save_kv = static_cast<const __nv_bfloat16*>(save_kv.data_ptr());
  c.hit = hit.data_ptr<int>();
  c.n = n;
  c.L = L;
  c.R = R;
  args.gdn_blocks = num_gdn * n * HV * (kNumChunks / cpb);
  const int blocks = args.gdn_blocks + (num_gdn + num_attn) * n;
  if (blocks == 0) return;
  const int vpk = H > 0 ? HV / H : 4;
#define UNO_COMMIT2(VPK)                                                     \
  do {                                                                       \
    if (mode == 7 && cpb == 1)                                               \
      tree_commit2_kernel<VPK, 7, 1><<<blocks, kThreads, 0, stream>>>(args); \
    else if (mode == 7)                                                      \
      tree_commit2_kernel<VPK, 7, 4><<<blocks, kThreads, 0, stream>>>(args); \
    else if (cpb == 1)                                                       \
      tree_commit2_kernel<VPK, 8, 1><<<blocks, kThreads, 0, stream>>>(args); \
    else                                                                     \
      tree_commit2_kernel<VPK, 8, 4><<<blocks, kThreads, 0, stream>>>(args); \
  } while (0)
  switch (vpk) {
    case 1:
      UNO_COMMIT2(1);
      break;
    case 2:
      UNO_COMMIT2(2);
      break;
    case 3:
      UNO_COMMIT2(3);
      break;
    default:
      UNO_COMMIT2(4);
      break;
  }
#undef UNO_COMMIT2
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "tree_commit2 launch failed");
}

// ids (int32/int64, may be empty), positions [D, >= M] or [>= M] int64 (last
// dim contiguous), seq_lens int32 [n], pre_seqused int32 (n or 2n written),
// slot_mapping int64 [>= N], kv_slots int64 [n L], leaf_in int64 [n L], emb [>=
// M, hidden] bf16 + embed_w [V, hidden] bf16 (both empty to skip)
void tree_prep(at::Tensor& ids, at::Tensor& positions,
               at::Tensor const& seq_lens, at::Tensor& pre_seqused,
               at::Tensor const& slot_mapping, at::Tensor& kv_slots,
               at::Tensor const& leaf_in, at::Tensor& emb,
               at::Tensor const& embed_w, int64_t n, int64_t W, int64_t L) {
  TORCH_CHECK(positions.scalar_type() == at::kLong &&
              positions.stride(-1) == 1);
  TORCH_CHECK(leaf_in.scalar_type() == at::kLong && leaf_in.is_contiguous());
  TORCH_CHECK(seq_lens.scalar_type() == at::kInt &&
              pre_seqused.scalar_type() == at::kInt);
  TORCH_CHECK(slot_mapping.numel() == 0 ||
              slot_mapping.scalar_type() == at::kLong);
  TORCH_CHECK(kv_slots.scalar_type() == at::kLong && kv_slots.is_contiguous());
  const int N = static_cast<int>(n * W);
  const int nl = static_cast<int>(n * L);
  const int pos_dims =
      positions.dim() == 2 ? static_cast<int>(positions.size(0)) : 1;
  const int64_t pos_dim_stride = positions.dim() == 2 ? positions.stride(0) : 0;
  TORCH_CHECK(positions.size(-1) >= N + nl);
  const bool has_emb = emb.numel() > 0 && embed_w.numel() > 0;
  int hidden = 0;
  if (has_emb) {
    TORCH_CHECK(emb.scalar_type() == at::kBFloat16 &&
                embed_w.scalar_type() == at::kBFloat16 && emb.stride(1) == 1 &&
                embed_w.stride(1) == 1 && emb.size(1) == embed_w.size(1) &&
                (emb.size(1) % 8) == 0 && (emb.stride(0) % 8) == 0 &&
                (embed_w.stride(0) % 8) == 0 && emb.size(0) >= N + nl);
    hidden = static_cast<int>(emb.size(1));
  }
  c10::cuda::CUDAGuard const device_guard(leaf_in.device());
  const cudaStream_t stream =
      at::cuda::getCurrentCUDAStream(leaf_in.get_device());
  const int blocks = 1 + (has_emb ? nl : 0);
  auto* emb_p = has_emb ? static_cast<__nv_bfloat16*>(emb.data_ptr()) : nullptr;
  auto* ew_p =
      has_emb ? static_cast<const __nv_bfloat16*>(embed_w.data_ptr()) : nullptr;
  const int64_t* sm =
      slot_mapping.numel() > 0 ? slot_mapping.data_ptr<int64_t>() : nullptr;
  if (ids.numel() > 0 && ids.scalar_type() == at::kInt) {
    tree_prep_kernel<int><<<blocks, 256, 0, stream>>>(
        ids.data_ptr<int>(), positions.data_ptr<int64_t>(), pos_dim_stride,
        pos_dims, seq_lens.data_ptr<int>(), pre_seqused.data_ptr<int>(), sm,
        kv_slots.data_ptr<int64_t>(), leaf_in.data_ptr<int64_t>(), emb_p,
        has_emb ? emb.stride(0) : 0, ew_p, has_emb ? embed_w.stride(0) : 0,
        hidden, static_cast<int>(n), static_cast<int>(W), static_cast<int>(L));
  } else {
    TORCH_CHECK(ids.numel() == 0 || ids.scalar_type() == at::kLong);
    tree_prep_kernel<int64_t><<<blocks, 256, 0, stream>>>(
        ids.numel() > 0 ? ids.data_ptr<int64_t>() : nullptr,
        positions.data_ptr<int64_t>(), pos_dim_stride, pos_dims,
        seq_lens.data_ptr<int>(), pre_seqused.data_ptr<int>(), sm,
        kv_slots.data_ptr<int64_t>(), leaf_in.data_ptr<int64_t>(), emb_p,
        has_emb ? emb.stride(0) : 0, ew_p, has_emb ? embed_w.stride(0) : 0,
        hidden, static_cast<int>(n), static_cast<int>(W), static_cast<int>(L));
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "tree_prep launch failed");
}

TORCH_LIBRARY(uno_tree, m) {
  m.def(
      "conv_tree2(Tensor(a!) x, Tensor(b!) conv_state, Tensor weight, Tensor? "
      "bias, Tensor state_indices, Tensor num_accepted, Tensor cu_seqlens, int "
      "num_chain_rows, int num_leaves, Tensor(c!)? save_x) -> ()");
  m.def(
      "tree_commit2(Tensor hit, Tensor state_ptrs, Tensor save_slots, Tensor "
      "save_k, Tensor save_v, Tensor save_gb, Tensor? save_delta, Tensor "
      "conv_ptrs, Tensor save_x, Tensor key_ptrs, Tensor value_ptrs, Tensor "
      "kv_slots, Tensor save_kv, int[] ints) -> ()");
  m.def(
      "tree_prep(Tensor(a!) ids, Tensor(b!) positions, Tensor seq_lens, "
      "Tensor(c!) pre_seqused, Tensor slot_mapping, Tensor(d!) kv_slots, "
      "Tensor leaf_in, Tensor(e!) emb, Tensor embed_w, int n, int W, int L) -> "
      "()");
  m.def(
      "tree_attn_local(Tensor q, Tensor k, Tensor v, Tensor o_pre, Tensor lse, "
      "Tensor(a!) out, Tensor(b!)? save_kv, int n, int W, int L, float scale) "
      "-> ()");
  m.def(
      "row_argmax_excl(Tensor logits, Tensor? exclude, Tensor(a!) out, "
      "Tensor(b!) partial) -> ()");
  m.def(
      "tree_accept(Tensor(a!) sampled, Tensor(b!) num_sampled, Tensor(c!) "
      "num_rejected, Tensor leaf_tokens, Tensor leaf_argmax, Tensor(d!) hit, "
      "Tensor(e!)? stats, int num_leaves, int num_drafts) -> ()");
}
TORCH_LIBRARY_IMPL(uno_tree, CUDA, m) {
  m.impl("conv_tree2", TORCH_FN(conv_tree2));
  m.impl("tree_commit2", TORCH_FN(tree_commit2));
  m.impl("tree_prep", TORCH_FN(tree_prep));
  m.impl("tree_attn_local", TORCH_FN(tree_attn_local));
  m.impl("row_argmax_excl", TORCH_FN(row_argmax_excl));
  m.impl("tree_accept", TORCH_FN(tree_accept));
}
