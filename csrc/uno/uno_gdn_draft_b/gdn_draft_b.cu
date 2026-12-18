// SPDX-License-Identifier: Apache-2.0
// Batched draft GDN post-conv for n >= 2 requests, bitwise equal to
// gdn_draft_n.
//
// gdn_draft_n (uno_gdn_draft's op, gdn_draft.cu: 1xTF32 products, for n
// requests) runs one CTA per (request, value head, 32 value rows): 192 n CTAs,
// each a long serial chain (token phase, products, G prefix, a 16-step
// triangular solve on one warp, U, o, a cluster barrier for the RMSNorm), at
// most 4 per SM. The per-head work (token phase, KK / QK, the solve) is redone
// by all 4 CTAs of a head.
//
// Here: one CTA per (value head, request), 256 threads, the whole head.
//   - The head's 128 x 128 fp32 state is read once (cp.async, 16-byte chunks,
//   issued before griddepcontrol.wait as
//     gdn_draft_n's), into an XOR-swizzled 64 KB smem tile; warp w computes KS
//     / QS for value rows 16 w .. 16 w + 15. (Loading the B fragments straight
//     into registers with 4-byte loads touches 8 lines per warp instruction,
//     which caps the state stream far below the floor.)
//   - Token phase, KK / QK, the G prefix and the solve run once per head; K and
//   Q are rounded to tf32 once per element
//     (gdn_draft_n rounds each operand at every use, which makes its cvt.rna
//     the busiest pipe) and kept in smem in fragment order.
//   - Rows t >= T (padding) skip the solve, R, U, o (their o never reaches the
//   output; see below).
//   - The RMSNorm's per-token sum of squares is formed as gdn_draft_n forms it:
//   a warp_sum over each 32-row chunk,
//     then the 4 chunk partials added in chunk (= cluster rank) order, inside
//     the CTA.
// Every arithmetic expression is gdn_draft_n's (same operands, same order, same
// intrinsics), so each output element is bitwise equal (checked in testing).
// One theoretical exception: for i >= T, gdn_draft_n adds Mm[t][i] * U[i] =
// (+0) * U[i] = +-0 to o[t]; here U[i >= T] = +0. The two differ only when the
// running sum is exactly -0 (o[t] == 0 by exact cancellation), where the sign
// of a zero output may differ.
#ifndef UNO_GDN_LIB
  #define UNO_GDN_LIB uno_gdn_draft_b
#endif

#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdlib>

#define UNO_TRIGGER_START() asm volatile("griddepcontrol.launch_dependents;")

namespace {

constexpr int kD = 128;        // key / value head dim
constexpr int kT = 16;         // max tokens per request
constexpr int kVS = kD + 8;    // per-value rows [16][136] (lane-consecutive
                               // accesses; padded for store_tile)
constexpr int kThreads = 512;  // v4: 16 warps per head (v3: 8), two CTAs per SM
constexpr int kFS = 33;        // padded fragment rows (uint4)

struct SmemB {
  // the head's state S0 [128 value rows][128 key cols] fp32, column
  // XOR-swizzled by row: element (r, c) at S[r][c ^ (4 * (r & 7))] (16-byte
  // chunks stay whole; the B-fragment loads S[n0 + gid][k0 + tig] hit 32 banks)
  float S[kD][kD];
  // K / Q (normalised, tf32-rounded: the only use of either is as an MMA
  // operand, which gdn_draft_n rounds with cvt.rna.tf32 at every use) in
  // m16n8k8 A-fragment order: Kf[m][lane] = {K[gid][8m+tig], K[gid+8][8m+tig],
  // K[gid][8m+tig+4], K[gid+8][8m+tig+4]} (gid = lane >> 2, tig = lane & 3):
  // one 16-byte load per k-step and lane, and one rounding per element per head
  // instead of one per use.
  uint4 Kf[kD / 8][kFS];
  uint4 Qf[kD / 8][kFS];
  float VR[kT][kVS];   // V, then R = beta (V - exp(G) KS) in place
  float KSU[kT][kVS];  // KS, then U
  float QS[kT][kVS];
  float KK[kT][kT];
  float QK[kT][kT];
  float Ti[kT][kT];
  float Am[kT][kT];
  float Mm[kT][kT];
  float g[kT];
  float G[kT];
  float beta[kT];
  float rstd[kT];
  float part[4][kT];  // part[c][t]: value-row chunk c's sum of squares of o[t]
                      // (gdn_draft_n's rank-c partial)
};

// --- helpers: gdn_draft.cu's, verbatim (1xTF32)
// --------------------------------------------------------------------
__device__ __forceinline__ uint32_t tf32(float x) {
  uint32_t r;
  asm("cvt.rna.tf32.f32 %0, %1;\n" : "=r"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ void mma_tf32(float* c, const uint32_t* a,
                                         const uint32_t* b) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, "
      "{%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// gdn_draft_n's gemm_tile (1xTF32) on fragment-ordered operands: C[16 x 8] =
// A[16 x 128] . B rows n0..n0+7 (B = the token rows of `bf`: n0 = 0 -> slots x
// / z, n0 = 8 -> slots y / w). Same operands, same chains, same order.
__device__ __forceinline__ void gemm_tile_f(float* c, const uint4 (*af)[kFS],
                                            const uint4 (*bf)[kFS], int n0) {
  const int lane = threadIdx.x & 31;
  float d[2][4] = {};  // two independent chains over alternate k-steps
#pragma unroll 4
  for (int m = 0; m < kD / 8; ++m) {
    float* acc = d[m & 1];
    const uint4 av = af[m][lane], bv = bf[m][lane];
    const uint32_t ab[4] = {av.x, av.y, av.z, av.w};
    const uint32_t bb[2] = {n0 == 0 ? bv.x : bv.y, n0 == 0 ? bv.z : bv.w};
    mma_tf32(acc, ab, bb);
  }
#pragma unroll
  for (int r = 0; r < 4; ++r) c[r] = d[0][r] + d[1][r];
}

template <int LD>
__device__ __forceinline__ void store_tile(float (*dst)[LD], const float* c,
                                           int n0) {
  const int lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
  dst[gid][n0 + 2 * tig] = c[0];
  dst[gid][n0 + 2 * tig + 1] = c[1];
  dst[gid + 8][n0 + 2 * tig] = c[2];
  dst[gid + 8][n0 + 2 * tig + 1] = c[3];
}

__device__ __forceinline__ float sigmoid_fast(float x) {
  return 1.0f / (1.0f + __expf(-x));
}
__device__ __forceinline__ float softplus_fast(float x) {
  return x > 20.0f ? x : log1pf(__expf(x));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// --- the kernel
// -----------------------------------------------------------------------------------------------------
template <bool SigmoidGate>
__global__ void __launch_bounds__(kThreads, 2)
    gdn_draft_b_kernel(const __nv_bfloat16* __restrict__ mixed_qkv,
                       int64_t mixed_row, const __nv_bfloat16* __restrict__ a,
                       int64_t a_row, const __nv_bfloat16* __restrict__ b,
                       int64_t b_row, const float* __restrict__ a_log,
                       const void* __restrict__ dt_bias, int dt_bias_type,
                       const int* __restrict__ state_indices, int width,
                       const int* __restrict__ cu_seqlens,
                       const int* __restrict__ num_accepted,
                       const float* __restrict__ state, int64_t state_slot,
                       const __nv_bfloat16* __restrict__ gate, int64_t gate_row,
                       const void* __restrict__ norm_w, bool norm_w_bf16,
                       __nv_bfloat16* __restrict__ out, int H, int HV,
                       int ratio, float scale, float eps) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  SmemB& s = *reinterpret_cast<SmemB*>(smem_raw);
  const int hv = blockIdx.x, req = blockIdx.y;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int gid = lane >> 2, tig = lane & 3;
  const int bos = cu_seqlens[req];
  const int T = cu_seqlens[req + 1] - bos;
  const int acc = num_accepted[req];
  const int src =
      acc > 0 && acc <= width ? state_indices[req * width + acc - 1] : 0;
  if (T <= 0) return;
  if (src <= 0) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    for (int i = tid; i < T * kD; i += kThreads)
      out[((int64_t)(bos + i / kD) * HV + hv) * kD + i % kD] =
          __float2bfloat16(0.f);
    return;
  }
  const int kh = hv / ratio;
  // this thread's (token, value row) set in the R / U / o / out phases: chunk
  // oc = warp & 3 (value rows 32 oc + lane), tokens (warp >> 2) + 4 k, k = 0..3
  const int oc = warp & 3, ov = oc * 32 + lane, t_base = warp >> 2;
  // static weights before the wait (as gdn_draft.cu)
  const float w_h =
      norm_w_bf16
          ? __bfloat162float(static_cast<const __nv_bfloat16*>(norm_w)[ov])
          : static_cast<const float*>(norm_w)[ov];
  const float alog_h = a_log[hv];
  const float dtb_h =
      dt_bias_type == 0 ? static_cast<const float*>(dt_bias)[hv]
      : dt_bias_type == 1
          ? __bfloat162float(static_cast<const __nv_bfloat16*>(dt_bias)[hv])
          : __half2float(static_cast<const __half*>(dt_bias)[hv]);

  UNO_TRIGGER_START();
  // S0 -> smem with cp.async, 16-byte chunks (one 512-byte row per warp
  // instruction); written by the verify forward, long finished: safe before the
  // wait, as gdn_draft_n's cp.async of S0
  {
    const float* s0 = state + (int64_t)src * state_slot + (int64_t)hv * kD * kD;
#pragma unroll 4
    for (int i = tid; i < kD * kD / 4; i += kThreads) {
      const int r = i >> 5, c4 = (i & 31) * 4;
      const uint32_t dst = static_cast<uint32_t>(
          __cvta_generic_to_shared(&s.S[r][c4 ^ (4 * (r & 7))]));
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst),
                   "l"(s0 + r * kD + c4));
    }
    asm volatile("cp.async.commit_group;\n" ::);
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  // gate values of this thread's output entries (gdn_draft_n's HOIST loads them
  // right after the wait)
  float gi_h[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int t = t_base + 4 * k;
    gi_h[k] = t < T ? __bfloat162float(
                          gate[(int64_t)(bos + t) * gate_row + hv * kD + ov])
                    : 0.f;
  }

  // tokens (gdn_draft.cu's token form): normalised q, k; v (all 128 value
  // rows); log decay and beta. Rows past T are zero.
  {
    uint2 qr_[2], kr_[2], vr_[2];
    __nv_bfloat16 ar_[2], br_[2];
#pragma unroll
    for (int j = 0; j < 1; ++j) {
      const int t = warp;
      const int64_t base = (int64_t)(bos + t) * mixed_row;
      qr_[j] = make_uint2(0u, 0u);
      kr_[j] = make_uint2(0u, 0u);
      vr_[j] = make_uint2(0u, 0u);
      ar_[j] = br_[j] = __float2bfloat16(0.f);
      if (t < T) {
        qr_[j] = *reinterpret_cast<const uint2*>(mixed_qkv + base + kh * kD +
                                                 4 * lane);
        kr_[j] = *reinterpret_cast<const uint2*>(mixed_qkv + base + H * kD +
                                                 kh * kD + 4 * lane);
        vr_[j] = *reinterpret_cast<const uint2*>(mixed_qkv + base + 2 * H * kD +
                                                 hv * kD + 4 * lane);
        if (lane == 0) {
          ar_[j] = a[(int64_t)(bos + t) * a_row + hv];
          br_[j] = b[(int64_t)(bos + t) * b_row + hv];
        }
      }
    }
#pragma unroll
    for (int j = 0; j < 1; ++j) {
      const int t = warp;
      float qv[4] = {0.f, 0.f, 0.f, 0.f}, kv[4] = {0.f, 0.f, 0.f, 0.f},
            q2 = 0.f, k2 = 0.f;
      if (t < T) {
        const uint2 qr = qr_[j], kr = kr_[j];
        qv[0] = __uint_as_float(qr.x << 16);
        qv[1] = __uint_as_float(qr.x & 0xFFFF0000u);
        qv[2] = __uint_as_float(qr.y << 16);
        qv[3] = __uint_as_float(qr.y & 0xFFFF0000u);
        kv[0] = __uint_as_float(kr.x << 16);
        kv[1] = __uint_as_float(kr.x & 0xFFFF0000u);
        kv[2] = __uint_as_float(kr.y << 16);
        kv[3] = __uint_as_float(kr.y & 0xFFFF0000u);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        q2 += qv[i] * qv[i];
        k2 += kv[i] * kv[i];
      }
      q2 = warp_sum(q2);
      k2 = warp_sum(k2);
      const float qs = rsqrtf(q2 + 1.0e-6f) * scale, ks = rsqrtf(k2 + 1.0e-6f);
      {  // dims 4 lane + i -> k-step m = lane >> 1, half = lane & 1, tig = i;
         // row t -> gid = t & 7, hi = t >> 3
        uint32_t* kf = reinterpret_cast<uint32_t*>(&s.Kf[lane >> 1][0]);
        uint32_t* qf = reinterpret_cast<uint32_t*>(&s.Qf[lane >> 1][0]);
        const int slot = (t >> 3) + 2 * (lane & 1);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int fl = (t & 7) * 4 + i;
          qf[fl * 4 + slot] = tf32(qv[i] * qs);
          kf[fl * 4 + slot] = tf32(kv[i] * ks);
        }
      }
      {
        const uint2 vr = vr_[j];  // bf16 -> fp32 is exact; rows past T are zero
        *reinterpret_cast<float4*>(&s.VR[t][4 * lane]) = make_float4(
            __uint_as_float(vr.x << 16), __uint_as_float(vr.x & 0xFFFF0000u),
            __uint_as_float(vr.y << 16), __uint_as_float(vr.y & 0xFFFF0000u));
      }
      if (lane == 0) {
        float g = 0.f, be = 0.f;
        if (t < T) {
          const float av = __bfloat162float(ar_[j]);
          const float bv = __bfloat162float(br_[j]);
          const float bias = dtb_h;
          g = -__expf(alog_h) * softplus_fast(av + bias);
          be = sigmoid_fast(bv);
        }
        s.g[t] = g;
        s.beta[t] = be;
      }
    }
  }
  asm volatile("cp.async.wait_all;\n" ::: "memory");
  __syncthreads();

  // KS / QS for value rows 8 warp .. + 7 (one n8 tile each, B from the swizzled
  // S), gemm_tile's chains: chain m & 1 accumulates k-step m in ascending
  // order, the tile is chain 0 + chain 1.
#pragma unroll
  for (int g = 0; g < 1; ++g) {
    float dk[2][4] = {}, dq[2][4] = {};
#pragma unroll
    for (int m = 0; m < 16; ++m) {
      const uint4 kv4 = s.Kf[m][lane], qv4 = s.Qf[m][lane];
      const uint32_t ak[4] = {kv4.x, kv4.y, kv4.z, kv4.w};
      const uint32_t aq[4] = {qv4.x, qv4.y, qv4.z, qv4.w};
      uint32_t bb[2];
      {
        const int row = 8 * warp + gid, sw = 4 * (row & 7);  // row & 7 == gid
        bb[0] = tf32(s.S[row][(8 * m + tig) ^ sw]);
        bb[1] = tf32(s.S[row][(8 * m + tig + 4) ^ sw]);
      }
      mma_tf32(dk[m & 1], ak, bb);
      mma_tf32(dq[m & 1], aq, bb);
    }
    float c[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) c[r] = dk[0][r] + dk[1][r];
    store_tile<kVS>(s.KSU, c, 8 * warp);
#pragma unroll
    for (int r = 0; r < 4; ++r) c[r] = dq[0][r] + dq[1][r];
    store_tile<kVS>(s.QS, c, 8 * warp);
  }
  // KK / QK: once per head (gdn_draft_n's warps 0-3 of every chunk CTA)
  if (warp < 4) {
    float c[4];
    if (warp < 2) {
      gemm_tile_f(c, s.Kf, s.Kf, warp * 8);
      store_tile<kT>(s.KK, c, warp * 8);
    } else {
      gemm_tile_f(c, s.Qf, s.Kf, (warp - 2) * 8);
      store_tile<kT>(s.QK, c, (warp - 2) * 8);
    }
  }
  if (tid == 0) {
    float acc_g = 0.f;
    for (int t = 0; t < kT; ++t) {
      acc_g += s.g[t];
      s.G[t] = acc_g;
    }
  }
  __syncthreads();

  // A and M, one entry per thread; R = beta (v - exp(G) KS) in place of V, rows
  // t < T.
  if (tid < kT * kT) {
    const int i = tid / kT, j = tid % kT;
    const float e = __expf(s.G[i] - s.G[j]);
    s.Am[i][j] = j < i ? s.beta[i] * e * s.KK[i][j] : 0.f;
    s.Mm[i][j] = j <= i ? e * s.QK[i][j] : 0.f;
  }
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int t = t_base + 4 * k;
    if (t < T)
      s.VR[t][ov] = s.beta[t] * (s.VR[t][ov] - __expf(s.G[t]) * s.KSU[t][ov]);
  }
  __syncthreads();
  // (I + A)^{-1} rows i < T, forward substitution: one column per lane of warp
  // 0 (gdn_draft_n's loop, cut at T).
  if (warp == 0 && lane < kT) {
    const int c = lane;
    float col[kT];
#pragma unroll
    for (int i = 0; i < kT; ++i) {
      if (i >= T) break;
      float v0 = 0.f, v1 = 0.f;
#pragma unroll
      for (int j = 0; j < i; j += 2) {
        v0 += s.Am[i][j] * col[j];
        if (j + 1 < i) v1 += s.Am[i][j + 1] * col[j + 1];
      }
      col[i] = (i == c ? 1.f : 0.f) - v0 - v1;
      s.Ti[i][c] = col[i];
    }
  }
  __syncthreads();
  // U = Ti R in place of KS, rows t < T; rows t >= T = 0.
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int t = t_base + 4 * k;
    float u = 0.f;
    if (t < T) {  // gdn_draft_n's loop runs i = 0..15 with `if (i <= t)`: the
                  // same terms in the same order
#pragma unroll 4
      for (int i = 0; i <= t; ++i) u += s.Ti[t][i] * s.VR[i][ov];
    }
    s.KSU[t][ov] = u;
  }
  __syncthreads();
  // o = exp(G) QS + M U, rounded to bf16; the chunk's sum of squares per token
  // (warp_sum over its 32 value rows)
  float o[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int t = t_base + 4 * k;
    o[k] = 0.f;
    if (t < T) {
      float v = __expf(s.G[t]) * s.QS[t][ov];
      // gdn_draft_n's exact loop (all 16 terms, fully unrolled): a shorter loop
      // lets the compiler contract the first product differently (v4 tried i <
      // T: 104 of 152 op checks differed)
#pragma unroll
      for (int i = 0; i < kT; ++i) v += s.Mm[t][i] * s.KSU[i][ov];
      o[k] = __bfloat162float(
          __float2bfloat16(v));  // vLLM's fused GDN decode kernel stores o as
                                 // bf16 before its norm
    }
    if (t < T) {  // warp-uniform
      const float p = warp_sum(o[k] * o[k]);
      if (lane == 0) s.part[oc][t] = p;
    }
  }
  __syncthreads();
  if (tid < T) {
    float tot = 0.f;
#pragma unroll
    for (int r = 0; r < 4; ++r) tot += s.part[r][tid];
    s.rstd[tid] = tot == 0.f ? 0.f : rsqrtf(tot / kD + eps);
  }
  __syncthreads();
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int t = t_base + 4 * k;
    if (t >= T) continue;
    const float gi = gi_h[k];
    const float gt = SigmoidGate ? sigmoid_fast(gi) : gi * sigmoid_fast(gi);
    out[((int64_t)(bos + t) * HV + hv) * kD + ov] =
        __float2bfloat16(o[k] * s.rstd[t] * w_h * gt);
  }
}

bool gdn_draft_pdl() {
  static const bool on = [] {
    const char* v = std::getenv("VLLM_UNO_GDN_DRAFT_PDL");
    return v != nullptr && v[0] == '1';
  }();
  return on;
}

// gdn_draft_n's signature and checks; smem_pad is accepted and ignored (one CTA
// per head, no pad).
void gdn_draft_b(at::Tensor const& mixed_qkv, at::Tensor const& a,
                 at::Tensor const& b, at::Tensor const& a_log,
                 at::Tensor const& dt_bias, at::Tensor const& state_indices,
                 at::Tensor const& cu_seqlens,
                 at::Tensor const& num_accepted_tokens, at::Tensor& state,
                 at::Tensor const& output_gate, at::Tensor const& norm_weight,
                 at::Tensor& out, double scale, double norm_eps,
                 const std::string& output_gate_activation, int64_t smem_pad) {
  TORCH_CHECK(
      mixed_qkv.scalar_type() == at::kBFloat16 && mixed_qkv.dim() == 2 &&
          mixed_qkv.stride(1) == 1 && mixed_qkv.stride(0) % 4 == 0 &&
          reinterpret_cast<uintptr_t>(mixed_qkv.data_ptr()) % 8 == 0,
      "mixed_qkv must be bf16 [L, (2H + HV) * 128] with 8-byte aligned rows");
  TORCH_CHECK(state.scalar_type() == at::kFloat && state.dim() == 4 &&
                  state.size(2) == kD && state.size(3) == kD &&
                  state.stride(1) == kD * kD && state.stride(2) == kD &&
                  state.stride(3) == 1 && state.stride(0) % 4 == 0 &&
                  reinterpret_cast<uintptr_t>(state.data_ptr()) % 16 == 0,
              "gdn_draft takes an fp32 state [slots, HV, 128, 128]");
  TORCH_CHECK(a.stride(1) == 1 && b.stride(1) == 1 &&
                  a.scalar_type() == at::kBFloat16 &&
                  b.scalar_type() == at::kBFloat16,
              "a / b must be bf16 with contiguous heads");
  TORCH_CHECK(a_log.scalar_type() == at::kFloat && a_log.is_contiguous(),
              "A_log must be fp32");
  TORCH_CHECK(state_indices.scalar_type() == at::kInt &&
                  state_indices.is_contiguous() && state_indices.dim() == 2,
              "state_indices must be int32 [N, S]");
  TORCH_CHECK(output_gate.dim() == 3 && output_gate.stride(2) == 1 &&
                  output_gate.stride(1) == kD,
              "output_gate must be [L, HV, 128] with contiguous heads");
  TORCH_CHECK(out.is_contiguous() && out.scalar_type() == at::kBFloat16,
              "out must be contiguous bf16");
  TORCH_CHECK(
      output_gate_activation == "silu" || output_gate_activation == "sigmoid",
      "bad gate activation");
  const int HV = state.size(1);
  const int64_t key_width = mixed_qkv.size(1) - (int64_t)HV * kD;
  const int H = key_width / (2 * kD);
  TORCH_CHECK(key_width % (2 * kD) == 0 && HV % H == 0,
              "mixed_qkv width inconsistent with the state");
  const int R = state_indices.size(0);
  TORCH_CHECK(state_indices.size(1) <= kT + 1,
              "gdn_draft takes at most 16 tokens per request");
  TORCH_CHECK(smem_pad >= 0, "smem_pad must be >= 0");
  const int dt_type = dt_bias.scalar_type() == at::kFloat      ? 0
                      : dt_bias.scalar_type() == at::kBFloat16 ? 1
                                                               : 2;
  const at::cuda::OptionalCUDAGuard guard(mixed_qkv.device());
  const int smem = sizeof(SmemB);
  const bool sig = output_gate_activation == "sigmoid";
  auto kern = sig ? gdn_draft_b_kernel<true> : gdn_draft_b_kernel<false>;
  static bool configured[2] = {false, false};
  if (!configured[sig]) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    configured[sig] = true;
  }
  if (R == 0) return;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(HV, R);
  cfg.blockDim = dim3(kThreads);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = gdn_draft_pdl() ? 1 : 0;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(
      &cfg, kern, reinterpret_cast<const __nv_bfloat16*>(mixed_qkv.data_ptr()),
      (int64_t)mixed_qkv.stride(0),
      reinterpret_cast<const __nv_bfloat16*>(a.data_ptr()),
      (int64_t)a.stride(0),
      reinterpret_cast<const __nv_bfloat16*>(b.data_ptr()),
      (int64_t)b.stride(0), a_log.data_ptr<float>(), dt_bias.data_ptr(),
      dt_type, state_indices.data_ptr<int>(), (int)state_indices.size(1),
      cu_seqlens.data_ptr<int>(), num_accepted_tokens.data_ptr<int>(),
      state.data_ptr<float>(), (int64_t)state.stride(0),
      reinterpret_cast<const __nv_bfloat16*>(output_gate.data_ptr()),
      (int64_t)output_gate.stride(0), norm_weight.data_ptr(),
      norm_weight.scalar_type() == at::kBFloat16,
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), H, HV, HV / H,
      (float)scale, (float)norm_eps));
}

}  // namespace

#define UNO_LIB_DEF(ns, m) TORCH_LIBRARY(ns, m)
#define UNO_LIB_IMPL(ns, k, m) TORCH_LIBRARY_IMPL(ns, k, m)

UNO_LIB_DEF(UNO_GDN_LIB, m) {
  m.def(
      "gdn_draft_n(Tensor mixed_qkv, Tensor a, Tensor b, Tensor a_log, Tensor "
      "dt_bias, Tensor state_indices, "
      "Tensor cu_seqlens, Tensor num_accepted_tokens, Tensor(a!) state, Tensor "
      "output_gate, Tensor norm_weight, "
      "Tensor(b!) out, float scale, float norm_eps, str "
      "output_gate_activation, int smem_pad) -> ()");
}

UNO_LIB_IMPL(UNO_GDN_LIB, CUDA, m) { m.impl("gdn_draft_n", &gdn_draft_b); }
