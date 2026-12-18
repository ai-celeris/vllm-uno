// SPDX-License-Identifier: Apache-2.0
// Draft-only GDN post-conv for Uno: the gated delta rule over one request's <=
// 16 draft tokens in chunked form, plus the gated RMSNorm, with no state
// writes.
//
// The target's GDN verify kernel runs the recurrence token by token, two warp
// reductions per token, and writes the state after each token whose slot is
// set. The draft needs neither the order nor the states: with
//   G_t = sum_{j<=t} g_j (log decay), KS = K S0^T, QS = Q S0^T, KK = K K^T, QK
//   = Q K^T (per value row of S0), A[t][i] = beta_t exp(G_t - G_i) KK[t][i] (i
//   < t),   R_t = beta_t (v_t - exp(G_t) KS_t), delta = (I + A)^{-1} R,   o_t =
//   exp(G_t) QS_t + sum_{i<=t} exp(G_t - G_i) QK[t][i] delta_i,
// which is the same recurrence (h_t = decay_t h_{t-1}; delta_t = beta_t (v_t -
// h_t k_t); h_t += delta_t k_t; o_t = h_t q_t) solved at once. The four
// products run on tensor cores in 1xTF32 (m16n8k8, operands rounded to tf32
// once per use, fp32 accumulate).
//
// One CTA per (request, value head, 32 value rows); the 4 CTAs of a head form a
// cluster and exchange the norm's sums of squares through distributed shared
// memory. Output matches the target's split GDN spec-decode kernel up to the
// products' tf32 rounding; o is rounded to bf16 before the norm, as vLLM's
// fused GDN decode kernel does.
//
// The state stays fp32 in memory and shared memory; only the MMA operands are
// rounded. UNO_GDN_LIB names the torch library; the host function has internal
// linkage.
#ifndef UNO_GDN_LIB
  #define UNO_GDN_LIB uno_gdn_draft
#endif

//
// Scheduling (the same arithmetic as a plain version of the kernel):
//   - the norm weight, A_log and dt_bias are read before griddepcontrol.wait
//   (static weights), and the two gate
//     values each thread multiplies by are loaded right after the wait;
//   - the head's RMS takes one cluster barrier: every CTA pushes its 16 token
//   partials into slot [rank] of each CTA
//     of the cluster, then sums its slots in rank order (arrive.relaxed at the
//     start, wait before the push);
//   - the token phase issues both tokens' global loads (q, k, v, a, b) before
//   any arithmetic;
//   - each CTA takes kSmemPad unused bytes of dynamic shared memory, which caps
//   the CTAs per SM.

#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cstdlib>

namespace cg = cooperative_groups;

// Dependents may launch right at the start (programmatic dependent launch).
#define UNO_TRIGGER_START() asm volatile("griddepcontrol.launch_dependents;")

namespace {

constexpr int kD = 128;  // key / value head dim
constexpr int kCV = 32;  // value rows per CTA
constexpr int kT = 16;   // max tokens per request
constexpr int kP =
    kD + 4;  // padded smem row (floats): conflict-free fragment loads
constexpr int kThreads = 256;

struct Smem {
  float S[kCV][kP];
  float K[kT][kP];
  float Q[kT][kP];
  float V[kT][kCV];
  float KS[kT][kCV];
  float QS[kT][kCV];
  float KK[kT][kT];
  float QK[kT][kT];
  float Ti[kT][kT];
  float Am[kT][kT];  // beta_i exp(G_i - G_j) KK[i][j], j < i
  float Mm[kT][kT];  // exp(G_t - G_i) QK[t][i], i <= t
  float R[kT][kCV];
  float U[kT][kCV];
  float g[kT];
  float G[kT];
  float beta[kT];
  float ssum[kT];
  float rstd[kT];
};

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

// C[16 x 8] = A[16 x 128] (rows of `a`) . B rows n0..n0+7 of `b` (both [*][kP]
// in smem), in 1xTF32.
__device__ __forceinline__ void gemm_tile(float* c, const float (*a)[kP],
                                          const float (*b)[kP], int n0) {
  const int lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
  float d[2][4] = {};  // two independent chains over alternate k-steps
#pragma unroll 4
  for (int k0 = 0; k0 < kD; k0 += 8) {
    float* acc = d[(k0 >> 3) & 1];
    uint32_t ab[4], bb[2];
    ab[0] = tf32(a[gid][k0 + tig]);
    ab[1] = tf32(a[gid + 8][k0 + tig]);
    ab[2] = tf32(a[gid][k0 + tig + 4]);
    ab[3] = tf32(a[gid + 8][k0 + tig + 4]);
    bb[0] = tf32(b[n0 + gid][k0 + tig]);
    bb[1] = tf32(b[n0 + gid][k0 + tig + 4]);
    mma_tf32(acc, ab, bb);
  }
#pragma unroll
  for (int r = 0; r < 4; ++r) c[r] = d[0][r] + d[1][r];
}

// Store a 16 x 8 C fragment into dst[16][ld] at column n0.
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

template <bool SigmoidGate>
__global__ void __launch_bounds__(kThreads)
    gdn_draft_kernel(const __nv_bfloat16* __restrict__ mixed_qkv,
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
                     __nv_bfloat16* __restrict__ out, int H, int HV, int ratio,
                     float scale, float eps) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  Smem& s = *reinterpret_cast<Smem*>(smem_raw);
  cg::cluster_group cluster = cg::this_cluster();
  const int chunk = blockIdx.x, hv = blockIdx.y, req = blockIdx.z;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int bos = cu_seqlens[req];
  const int T = cu_seqlens[req + 1] - bos;
  const int acc = num_accepted[req];
  const int src =
      acc > 0 && acc <= width ? state_indices[req * width + acc - 1] : 0;
  const int v0 = chunk * kCV;
  // Whole clusters take the same branch (same request and head).
  if (T <= 0) return;
  if (src <= 0) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    for (int i = tid; i < T * kCV; i += kThreads)
      out[((int64_t)(bos + i / kCV) * HV + hv) * kD + v0 + i % kCV] =
          __float2bfloat16(0.f);
    return;
  }
  const int kh = hv / ratio;
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
  const float w_h =
      norm_w_bf16 ? __bfloat162float(
                        static_cast<const __nv_bfloat16*>(norm_w)[v0 + lane])
                  : static_cast<const float*>(norm_w)[v0 + lane];
  const float alog_h = a_log[hv];
  const float dtb_h =
      dt_bias_type == 0 ? static_cast<const float*>(dt_bias)[hv]
      : dt_bias_type == 1
          ? __bfloat162float(static_cast<const __nv_bfloat16*>(dt_bias)[hv])
          : __half2float(static_cast<const __half*>(dt_bias)[hv]);

  UNO_TRIGGER_START();
  // S0 rows v0..v0+31 of this head -> s.S (written by the verify forward, long
  // finished: safe before the wait)
  const float* s0 =
      state + (int64_t)src * state_slot + ((int64_t)hv * kD + v0) * kD;
  for (int i = tid; i < kCV * kD / 4; i += kThreads) {
    const int r = i / (kD / 4), c4 = (i % (kD / 4)) * 4;
    const uint32_t dst =
        static_cast<uint32_t>(__cvta_generic_to_shared(&s.S[r][c4]));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst),
                 "l"(s0 + r * kD + c4));
  }
  asm volatile("cp.async.commit_group;\n" ::);
  asm volatile("griddepcontrol.wait;" ::: "memory");
  // the gate values of this thread's two output entries (t0 = warp, t1 = warp +
  // 8; value row v0 + lane)
  float gi_h[2];
  {
    const int tt[2] = {warp, warp + 8};
#pragma unroll
    for (int k = 0; k < 2; ++k)
      gi_h[k] = tt[k] < T
                    ? __bfloat162float(gate[(int64_t)(bos + tt[k]) * gate_row +
                                            hv * kD + v0 + lane])
                    : 0.f;
  }

  // tokens: normalised q, k; v slice; log decay and beta. Rows past T are zero.
  // the same per-token arithmetic, but both tokens' loads (q, k, v, a, b) are
  // issued before any of it
  {
    uint2 qr_[2], kr_[2];
    __nv_bfloat16 vr_[2], ar_[2], br_[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int t = warp + 8 * j;
      const int64_t base = (int64_t)(bos + t) * mixed_row;
      qr_[j] = make_uint2(0u, 0u);
      kr_[j] = make_uint2(0u, 0u);
      vr_[j] = ar_[j] = br_[j] = __float2bfloat16(0.f);
      if (t < T) {
        qr_[j] = *reinterpret_cast<const uint2*>(mixed_qkv + base + kh * kD +
                                                 4 * lane);
        kr_[j] = *reinterpret_cast<const uint2*>(mixed_qkv + base + H * kD +
                                                 kh * kD + 4 * lane);
        vr_[j] = mixed_qkv[base + 2 * H * kD + hv * kD + v0 + lane];
        if (lane == 0) {
          ar_[j] = a[(int64_t)(bos + t) * a_row + hv];
          br_[j] = b[(int64_t)(bos + t) * b_row + hv];
        }
      }
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int t = warp + 8 * j;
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
      *reinterpret_cast<float4*>(&s.Q[t][4 * lane]) =
          make_float4(qv[0] * qs, qv[1] * qs, qv[2] * qs, qv[3] * qs);
      *reinterpret_cast<float4*>(&s.K[t][4 * lane]) =
          make_float4(kv[0] * ks, kv[1] * ks, kv[2] * ks, kv[3] * ks);
      s.V[t][lane] = t < T ? __bfloat162float(vr_[j]) : 0.f;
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

  // KS / QS (4 n8 tiles each over the 32 value rows), KK / QK (2 n8 tiles each
  // over the tokens)
  {
    float c[4];
    if (warp < 4) {
      gemm_tile(c, s.K, s.S, warp * 8);
      store_tile<kCV>(s.KS, c, warp * 8);
      if (warp < 2) {
        gemm_tile(c, s.K, s.K, warp * 8);
        store_tile<kT>(s.KK, c, warp * 8);
      } else {
        gemm_tile(c, s.Q, s.K, (warp - 2) * 8);
        store_tile<kT>(s.QK, c, (warp - 2) * 8);
      }
    } else {
      gemm_tile(c, s.Q, s.S, (warp - 4) * 8);
      store_tile<kCV>(s.QS, c, (warp - 4) * 8);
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

  // A and M, one entry per thread; R = beta (v - exp(G) KS), two (t, v) entries
  // per thread: t = warp, warp + 8.
  {
    const int i = tid / kT, j = tid % kT;
    const float e = __expf(s.G[i] - s.G[j]);
    s.Am[i][j] = j < i ? s.beta[i] * e * s.KK[i][j] : 0.f;
    s.Mm[i][j] = j <= i ? e * s.QK[i][j] : 0.f;
  }
  const int t0 = warp, t1 = warp + 8;
  s.R[t0][lane] =
      s.beta[t0] * (s.V[t0][lane] - __expf(s.G[t0]) * s.KS[t0][lane]);
  s.R[t1][lane] =
      s.beta[t1] * (s.V[t1][lane] - __expf(s.G[t1]) * s.KS[t1][lane]);
  __syncthreads();
  // (I + A)^{-1}, unit lower triangular, by forward substitution: one column
  // per lane of warp 0.
  if (warp == 0 && lane < kT) {
    const int c = lane;
    float col[kT];
#pragma unroll
    for (int i = 0; i < kT; ++i) {
      float v0 = 0.f, v1 = 0.f;
#pragma unroll
      for (int j = 0; j < i; j += 2) {
        v0 += s.Am[i][j] * col[j];
        if (j + 1 < i) v1 += s.Am[i][j + 1] * col[j + 1];
      }
      col[i] = (i == c ? 1.f : 0.f) - v0 - v1;
    }
#pragma unroll
    for (int i = 0; i < kT; ++i) s.Ti[i][c] = col[i];
  }
  __syncthreads();
  {
    float u0 = 0.f, u1 = 0.f;
#pragma unroll
    for (int i = 0; i < kT; ++i) {
      if (i <= t0) u0 += s.Ti[t0][i] * s.R[i][lane];
      if (i <= t1) u1 += s.Ti[t1][i] * s.R[i][lane];
    }
    s.U[t0][lane] = u0;
    s.U[t1][lane] = u1;
  }
  __syncthreads();
  float o[2];
  {
    const int ts[2] = {t0, t1};
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int t = ts[k];
      float v = __expf(s.G[t]) * s.QS[t][lane];
#pragma unroll
      for (int i = 0; i < kT; ++i) v += s.Mm[t][i] * s.U[i][lane];
      o[k] = __bfloat162float(
          __float2bfloat16(v));  // vLLM's fused GDN decode kernel stores o as
                                 // bf16 before its norm
    }
  }
  // gated RMSNorm over the head's 128 value rows: partial sums here, totals
  // across the cluster
  const float p0 = warp_sum(o[0] * o[0]), p1 = warp_sum(o[1] * o[1]);
  // lanes 0..3 push p0 (token t0) to rank `lane`, lanes 4..7 push p1 (token t1)
  // to rank `lane - 4`
  __shared__ float sslot[4][kT];  // sslot[r][t]: rank r's partial of token t
  asm volatile("barrier.cluster.wait.aligned;\n" ::
                   : "memory");  // every CTA of the cluster has started
  {
    const int my = cluster.block_rank();
    if (lane < 8)
      cluster.map_shared_rank(&sslot[0][0],
                              lane & 3)[my * kT + (lane < 4 ? t0 : t1)] =
          lane < 4 ? p0 : p1;
  }
  asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
  asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
  if (tid < kT) {
    float tot = 0.f;
#pragma unroll
    for (int r = 0; r < 4; ++r) tot += sslot[r][tid];
    s.rstd[tid] = tot == 0.f ? 0.f : rsqrtf(tot / kD + eps);
  }
  __syncthreads();
  const int v = v0 + lane;
  const float w = w_h;
  const int ts[2] = {t0, t1};
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int t = ts[k];
    if (t >= T) continue;
    const float gi = gi_h[k];
    const float gt = SigmoidGate ? sigmoid_fast(gi) : gi * sigmoid_fast(gi);
    out[((int64_t)(bos + t) * HV + hv) * kD + v] =
        __float2bfloat16(o[k] * s.rstd[t] * w * gt);
  }
}

// VLLM_UNO_GDN_DRAFT_PDL=1: launch with programmatic stream serialisation (the
// op's signature is unchanged).
bool gdn_draft_pdl() {
  static const bool on = [] {
    const char* v = std::getenv("VLLM_UNO_GDN_DRAFT_PDL");
    return v != nullptr && v[0] == '1';
  }();
  return on;
}

// Same arguments as vLLM's fused_gdn_decode_post_conv_mtp op; the state is
// read, never written. fp32 state, <= 16 tokens per request. (Inside the
// anonymous namespace, so variants loaded side by side don't share the symbol.)
void gdn_draft(at::Tensor const& mixed_qkv, at::Tensor const& a,
               at::Tensor const& b, at::Tensor const& a_log,
               at::Tensor const& dt_bias, at::Tensor const& state_indices,
               at::Tensor const& cu_seqlens,
               at::Tensor const& num_accepted_tokens, at::Tensor& state,
               at::Tensor const& output_gate, at::Tensor const& norm_weight,
               at::Tensor& out, double scale, double norm_eps,
               const std::string& output_gate_activation) {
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
  const int dt_type = dt_bias.scalar_type() == at::kFloat      ? 0
                      : dt_bias.scalar_type() == at::kBFloat16 ? 1
                                                               : 2;
  const at::cuda::OptionalCUDAGuard guard(mixed_qkv.device());
  // extra (unused) dynamic shared memory per CTA, to cap how many CTAs share an
  // SM
  constexpr int kSmemPad = 26112;
  const int smem = sizeof(Smem) + kSmemPad;
  const bool sig = output_gate_activation == "sigmoid";
  auto kern = sig ? gdn_draft_kernel<true> : gdn_draft_kernel<false>;
  static bool configured[2] = {false, false};
  if (!configured[sig]) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    configured[sig] = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(kD / kCV, HV, R);
  cfg.blockDim = dim3(kThreads);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = kD / kCV;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[1].val.programmaticStreamSerializationAllowed = gdn_draft_pdl() ? 1 : 0;
  cfg.attrs = attr;
  cfg.numAttrs = 2;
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

// one level of indirection so UNO_GDN_LIB is expanded before TORCH_LIBRARY
// pastes it
#define UNO_LIB_DEF(ns, m) TORCH_LIBRARY(ns, m)
#define UNO_LIB_IMPL(ns, k, m) TORCH_LIBRARY_IMPL(ns, k, m)

UNO_LIB_DEF(UNO_GDN_LIB, m) {
  m.def(
      "gdn_draft(Tensor mixed_qkv, Tensor a, Tensor b, Tensor a_log, Tensor "
      "dt_bias, Tensor state_indices, "
      "Tensor cu_seqlens, Tensor num_accepted_tokens, Tensor(a!) state, Tensor "
      "output_gate, Tensor norm_weight, "
      "Tensor(b!) out, float scale, float norm_eps, str "
      "output_gate_activation) -> ()");
}

UNO_LIB_IMPL(UNO_GDN_LIB, CUDA, m) { m.impl("gdn_draft", &gdn_draft); }
