// SPDX-License-Identifier: Apache-2.0
// The Uno draft's fused LoRA epilogues for n >= 1 requests (16-row tiles, one
// tile per request).
//
// Source: uno_fused.cu's kernels (static weights loaded before
// griddepcontrol.wait, per-warp row partials summed in warp order, one cluster
// barrier). The per-row arithmetic of each 16-row tile is that code, unchanged:
// a tile is offset into the batch by pointer arithmetic at kernel entry, and
// the tile's own row count Mt = min(16, M - 16 t) plays the role of the
// original M. So every output row equals what uno_fused's n=1 kernel computes
// for that request's 16 rows (checked bit for bit).
//
//   silu_mul_lora_n:    grid (inter / 64, ceil(tiles / tpc)); each CTA stages
//   its 64-column B slice once and loops over
//                       its tpc tiles (tpc = 1: one tile per CTA, the original
//                       kernel with a row offset).
//   lora_add_rmsnorm_n: one cluster of CL CTAs per tile (grid CL * tiles,
//   clusterDim CL); the cluster's row-sum
//                       exchange is the original one (per-warp partials in warp
//                       order, one slot per rank, one cluster barrier).
// Rows of different tiles never meet in any reduction, so a request's rows
// don't depend on the other requests. The speculator keeps calling uno_fused at
// <= 16 rows (it dispatches on rows); these ops serve rows > 16 only. Library
// name uno_fusedn (UNO_FUSEDN_LIB), loaded next to uno_fused.
#ifndef UNO_FUSEDN_LIB
  #define UNO_FUSEDN_LIB uno_fusedn
#endif

#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cooperative_groups.h>
#include <cuda_bf16.h>

namespace cg = cooperative_groups;

// PDL: let the dependent kernel launch as soon as every CTA has started.
#define UNO_TRIGGER_START() asm volatile("griddepcontrol.launch_dependents;")

namespace {

constexpr int RANK = 128;
constexpr int USTR =
    RANK + 8;  // padded smem row stride of h (bf16), conflict-free ldmatrix

__device__ __forceinline__ void mma16816(float* c, const uint32_t* a,
                                         uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, "
      "{%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ldsm_x4(uint32_t* r, const void* p) {
  uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(s));
}

__device__ __forceinline__ void ldsm_x4_t(uint32_t* r, const void* p) {
  uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
      : "r"(s));
}

__device__ __forceinline__ void ldsm_x2_t(uint32_t* r, const void* p) {
  uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r[0]), "=r"(r[1])
               : "r"(s));
}

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
  uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s),
               "l"(gmem));
}
__device__ __forceinline__ void cp_async16_z(void* smem, const void* gmem,
                                             bool valid) {
  uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s),
               "l"(gmem), "r"(valid ? 16 : 0));
}
// h rows (rows >= M zero-filled) -> smem [16][USTR], asynchronously; the row
// mask is applied to the delta later.
__device__ __forceinline__ void stage_h_async(__nv_bfloat16* hs,
                                              const __nv_bfloat16* h, long ldh,
                                              int M) {
  for (int i = threadIdx.x; i < 16 * RANK / 8; i += blockDim.x) {
    int r = i / (RANK / 8), c8 = (i % (RANK / 8)) * 8;
    cp_async16_z(hs + r * USTR + c8, h + (r < M ? r : 0) * ldh + c8, r < M);
  }
}
// rows x cols bf16 slice -> smem [16][cols + 8], asynchronously, rows >= M
// zero-filled.
template <int COLS>
__device__ __forceinline__ void stage_rows_async(__nv_bfloat16* dst,
                                                 const __nv_bfloat16* src,
                                                 long ld, int M) {
  for (int i = threadIdx.x; i < 16 * COLS / 8; i += blockDim.x) {
    int r = i / (COLS / 8), c8 = (i % (COLS / 8)) * 8;
    cp_async16_z(dst + r * (COLS + 8) + c8, src + (r < M ? r : 0) * ld + c8,
                 r < M);
  }
}
__device__ __forceinline__ void cp_async_wait_all() {
  asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::);
}

// A fragments of h for the 8 k16 steps.
__device__ __forceinline__ void load_a(uint32_t (*a)[4],
                                       const __nv_bfloat16* hs) {
  int lane = threadIdx.x & 31, q = lane >> 3;
  int row = (q & 1) * 8 + (lane & 7), kc = (q >> 1) * 8;
#pragma unroll
  for (int ks = 0; ks < RANK / 16; ++ks)
    ldsm_x4(a[ks], hs + row * USTR + ks * 16 + kc);
}

__device__ __forceinline__ float silu(float x) {
  return x / (1.f + __expf(-x));
}

// L2 prefetch (evict_last) of the next fused kernel's B, spread over every
// thread of the grid (only with VLLM_UNO_FUSE_PREFETCH=1, off by default; the
// op's signature matches uno_fused's).
__device__ __forceinline__ void prefetch_next(const unsigned char* pf,
                                              long pf_bytes) {
  if (pf == nullptr) return;
  const long lines = pf_bytes >> 7;
  const long nthreads = (long)gridDim.x * gridDim.y * blockDim.x;
  long i =
      ((long)blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
  for (; i < lines; i += nthreads)
    asm volatile("prefetch.global.L2::evict_last [%0];" ::"l"(pf + (i << 7)));
}

// ---------------------------------------------------------------------------------------------------------------
// silu_mul_lora_n: CTA (x, y) owns intermediate columns [64x, 64x + 64) of
// tiles [y * tpc, y * tpc + tpc); 4 warps, warp w owns gate/up columns [16w,
// 16w + 16). h is [M, 256] (gate rank | up rank), bt [256, 2 * inter].
constexpr int F1_NC = 64;
constexpr int F1_BSTR = F1_NC + 8;

__global__ void __launch_bounds__(128)
    silu_mul_lora_n_kernel(const __nv_bfloat16* __restrict__ base, long ldb,
                           const __nv_bfloat16* __restrict__ h, long ldh,
                           const __nv_bfloat16* __restrict__ bt, int inter,
                           const __nv_bfloat16* __restrict__ mask, int M,
                           __nv_bfloat16* __restrict__ act,
                           const unsigned char* __restrict__ pf, long pf_bytes,
                           int tpc) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  __nv_bfloat16* hs =
      reinterpret_cast<__nv_bfloat16*>(smem_raw);  // [16][USTR] gate rank
  __nv_bfloat16* hus = hs + 16 * USTR;             // [16][USTR] up rank
  __nv_bfloat16* bg = hus + 16 * USTR;             // [128][F1_BSTR]
  __nv_bfloat16* bu = bg + RANK * F1_BSTR;
  __nv_bfloat16* xg = bu + RANK * F1_BSTR;  // base gate slice [16][F1_BSTR]
  __nv_bfloat16* xu = xg + 16 * F1_BSTR;    // base up slice
  UNO_TRIGGER_START();
  prefetch_next(pf, pf_bytes);
  const int c0 = blockIdx.x * F1_NC;
  const long ldbt = 2L * inter;
  for (int i = threadIdx.x; i < RANK * F1_NC / 8; i += blockDim.x) {
    int k = i / (F1_NC / 8), n8 = (i % (F1_NC / 8)) * 8;
    cp_async16(bg + k * F1_BSTR + n8, bt + k * ldbt + c0 + n8);
    cp_async16(bu + k * F1_BSTR + n8, bt + (RANK + k) * ldbt + inter + c0 + n8);
  }
  const int lane = threadIdx.x & 31;
  const int tiles = (M + 15) / 16;
  const int t_begin = blockIdx.y * tpc;
  const int t_end = min(t_begin + tpc, tiles);
  asm volatile("griddepcontrol.wait;" ::: "memory");
  for (int tile = t_begin; tile < t_end; ++tile) {
    // this tile's rows, as the original kernel's whole input
    const int r0 = tile * 16;
    const int Mt = min(16, M - r0);
    const __nv_bfloat16* base_t = base + (long)r0 * ldb;
    const __nv_bfloat16* h_t = h + (long)r0 * ldh;
    const __nv_bfloat16* mask_t = mask + r0;
    __nv_bfloat16* act_t = act + (long)r0 * inter;
    const float m_lo =
        (lane >> 2) < Mt ? __bfloat162float(mask_t[lane >> 2]) : 0.f;
    const float m_hi =
        (lane >> 2) + 8 < Mt ? __bfloat162float(mask_t[(lane >> 2) + 8]) : 0.f;
    stage_h_async(hs, h_t, ldh, Mt);
    stage_h_async(hus, h_t + RANK, ldh, Mt);
    stage_rows_async<F1_NC>(xg, base_t + c0, ldb, Mt);
    stage_rows_async<F1_NC>(xu, base_t + inter + c0, ldb, Mt);
    cp_async_wait_all();
    __syncthreads();

    const int warp = threadIdx.x >> 5, q = lane >> 3;
    uint32_t a[RANK / 16][4], au[RANK / 16][4];
    load_a(a, hs);
    load_a(au, hus);
    float accg[2][4] = {}, accu[2][4] = {};
    const int n0 = warp * 16;
#pragma unroll
    for (int ks = 0; ks < RANK / 16; ++ks) {
      // matrices: (k lo, n lo), (k hi, n lo), (k lo, n hi), (k hi, n hi)
      int krow = ks * 16 + (q & 1) * 8 + (lane & 7), ncol = n0 + (q >> 1) * 8;
      uint32_t b[4];
      ldsm_x4_t(b, bg + krow * F1_BSTR + ncol);
      mma16816(accg[0], a[ks], b[0], b[1]);
      mma16816(accg[1], a[ks], b[2], b[3]);
      ldsm_x4_t(b, bu + krow * F1_BSTR + ncol);
      mma16816(accu[0], au[ks], b[0], b[1]);
      mma16816(accu[1], au[ks], b[2], b[3]);
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      int cl = n0 + j * 8 + 2 * (lane & 3);
#pragma unroll
      for (int hrow = 0; hrow < 2; ++hrow) {
        int r = (lane >> 2) + hrow * 8;
        if (r >= Mt) continue;
        const float mk = hrow ? m_hi : m_lo;
        __nv_bfloat162 g2 =
            *reinterpret_cast<const __nv_bfloat162*>(xg + r * F1_BSTR + cl);
        __nv_bfloat162 u2 =
            *reinterpret_cast<const __nv_bfloat162*>(xu + r * F1_BSTR + cl);
        float g0 = __bfloat162float(
            __float2bfloat16(__bfloat162float(g2.x) + mk * accg[j][2 * hrow]));
        float g1 = __bfloat162float(__float2bfloat16(
            __bfloat162float(g2.y) + mk * accg[j][2 * hrow + 1]));
        float u0 = __bfloat162float(
            __float2bfloat16(__bfloat162float(u2.x) + mk * accu[j][2 * hrow]));
        float u1 = __bfloat162float(__float2bfloat16(
            __bfloat162float(u2.y) + mk * accu[j][2 * hrow + 1]));
        *reinterpret_cast<__nv_bfloat162*>(act_t + (long)r * inter + c0 + cl) =
            __floats2bfloat162_rn(silu(g0) * u0, silu(g1) * u1);
      }
    }
    __syncthreads();  // the next tile restages hs / hus / xg / xu
  }
}
constexpr int F1_SMEM =
    (2 * 16 * USTR + 2 * RANK * F1_BSTR + 2 * 16 * F1_BSTR) * 2;

// ---------------------------------------------------------------------------------------------------------------
// lora_add_rmsnorm_n: one cluster of CL CTAs per 16-row tile, 8 warps each; CTA
// owns NC = width / CL columns of its tile's rows, warp w owns the n8 tiles w,
// w + 8, ... of its slice.
template <int CL, int NC>
__global__ void __launch_bounds__(256)
    lora_add_rmsnorm_n_kernel(const __nv_bfloat16* __restrict__ base, long ldb,
                              const __nv_bfloat16* __restrict__ h, long ldh,
                              const __nv_bfloat16* __restrict__ bt, int width,
                              const __nv_bfloat16* __restrict__ res, long ldr,
                              const float* __restrict__ w, float eps,
                              const __nv_bfloat16* __restrict__ mask, int M,
                              __nv_bfloat16* __restrict__ y,
                              __nv_bfloat16* __restrict__ res_out,
                              const unsigned char* __restrict__ pf,
                              long pf_bytes) {
  constexpr int BSTR = NC + 8;
  constexpr int TILES = NC / 8 / 8;  // n8 tiles per warp
  extern __shared__ __align__(16) unsigned char smem_raw[];
  __nv_bfloat16* hs = reinterpret_cast<__nv_bfloat16*>(smem_raw);
  __nv_bfloat16* bs = hs + 16 * USTR;
  __nv_bfloat16* xs = bs + RANK * BSTR;  // base slice [16][BSTR]
  __nv_bfloat16* rs = xs + 16 * BSTR;    // residual slice [16][BSTR]
  __shared__ float ssum[16];
  __shared__ float stot[16];
  __shared__ float sslot[CL][16];  // sslot[k][r]: rank k's partial sum of
                                   // squares of row r, pushed by rank k
  __shared__ float wsum[8][16];
  UNO_TRIGGER_START();
  prefetch_next(pf, pf_bytes);
  cg::cluster_group cluster = cg::this_cluster();
  const int rank = cluster.block_rank();
  const int cb = rank * NC;
  // this cluster's tile (rows r0 .. r0 + 15 of the batch) is the original
  // kernel's whole input
  {
    const int r0 = (blockIdx.x / CL) * 16;
    M = min(16, M - r0);
    base += (long)r0 * ldb;
    h += (long)r0 * ldh;
    res += (long)r0 * ldr;
    mask += r0;
    y += (long)r0 * width;
    res_out += (long)r0 * width;
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");

  for (int i = threadIdx.x; i < RANK * NC / 8; i += blockDim.x) {
    int k = i / (NC / 8), n8 = (i % (NC / 8)) * 8;
    cp_async16(bs + k * BSTR + n8, bt + (long)k * width + cb + n8);
  }
  if (threadIdx.x < 16) ssum[threadIdx.x] = 0.f;
  const int lane = threadIdx.x & 31;
  const float m_lo = (lane >> 2) < M ? __bfloat162float(mask[lane >> 2]) : 0.f;
  const float m_hi =
      (lane >> 2) + 8 < M ? __bfloat162float(mask[(lane >> 2) + 8]) : 0.f;
  float wv[TILES][2];
  {
    const int wp = threadIdx.x >> 5;
#pragma unroll
    for (int t = 0; t < TILES; ++t) {
      const int c = cb + (wp + 8 * t) * 8 + 2 * (lane & 3);
      wv[t][0] = w[c];
      wv[t][1] = w[c + 1];
    }
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  stage_h_async(hs, h, ldh, M);
  stage_rows_async<NC>(xs, base + cb, ldb, M);
  stage_rows_async<NC>(rs, res + cb, ldr, M);
  cp_async_wait_all();
  __syncthreads();

  const int warp = threadIdx.x >> 5, q = lane >> 3;
  uint32_t a[RANK / 16][4];
  load_a(a, hs);
  float acc[TILES][4] = {};
#pragma unroll
  for (int ks = 0; ks < RANK / 16; ++ks) {
    int krow = ks * 16 + (q & 1) * 8 + (lane & 7);
#pragma unroll
    for (int t = 0; t < TILES; ++t) {
      int n0 = (warp + 8 * t) * 8;
      uint32_t b[2];
      ldsm_x2_t(b, bs + krow * BSTR + n0);
      mma16816(acc[t], a[ks], b[0], b[1]);
    }
  }
  // z = bf16(base + delta) + residual, kept in acc; partial sums of squares per
  // row.
  float sq[2] = {0.f, 0.f};
#pragma unroll
  for (int t = 0; t < TILES; ++t) {
    int cl = (warp + 8 * t) * 8 + 2 * (lane & 3), c = cb + cl;
#pragma unroll
    for (int hrow = 0; hrow < 2; ++hrow) {
      int r = (lane >> 2) + hrow * 8;
      float z0 = 0.f, z1 = 0.f;
      if (r < M) {
        const float mk = hrow ? m_hi : m_lo;
        __nv_bfloat162 b2 =
            *reinterpret_cast<const __nv_bfloat162*>(xs + r * BSTR + cl);
        __nv_bfloat162 r2 =
            *reinterpret_cast<const __nv_bfloat162*>(rs + r * BSTR + cl);
        z0 = __bfloat162float(__float2bfloat16(__bfloat162float(b2.x) +
                                               mk * acc[t][2 * hrow])) +
             __bfloat162float(r2.x);
        z1 = __bfloat162float(__float2bfloat16(__bfloat162float(b2.y) +
                                               mk * acc[t][2 * hrow + 1])) +
             __bfloat162float(r2.y);
        *reinterpret_cast<__nv_bfloat162*>(res_out + (long)r * width + c) =
            __floats2bfloat162_rn(z0, z1);
      }
      acc[t][2 * hrow] = z0;
      acc[t][2 * hrow + 1] = z1;
      sq[hrow] += z0 * z0 + z1 * z1;
    }
  }
#pragma unroll
  for (int hrow = 0; hrow < 2; ++hrow) {
    sq[hrow] += __shfl_xor_sync(0xffffffff, sq[hrow], 1);
    sq[hrow] += __shfl_xor_sync(0xffffffff, sq[hrow], 2);
  }
  // per-warp partials summed in warp order (deterministic)
  if ((lane & 3) == 0) {
    wsum[warp][lane >> 2] = sq[0];
    wsum[warp][(lane >> 2) + 8] = sq[1];
  }
  __syncthreads();
  if (threadIdx.x < 16) {
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) s += wsum[k][threadIdx.x];
    ssum[threadIdx.x] = s;
  }
  // push the row partials into slot [rank] of every CTA of the cluster, one
  // barrier
  __syncthreads();  // ssum complete in this CTA
  asm volatile("barrier.cluster.wait.aligned;\n" ::
                   : "memory");  // every CTA of the cluster has started
  if (threadIdx.x < 16 * CL) {
    const int r = threadIdx.x & 15,
              k = threadIdx.x >> 4;  // push row r's partial to rank k
    cluster.map_shared_rank(&sslot[0][0], k)[rank * 16 + r] = ssum[r];
  }
  asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
  asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
  if (threadIdx.x < 16) {
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < CL; ++k) s += sslot[k][threadIdx.x];
    stot[threadIdx.x] = rsqrtf(s / width + eps);
  }
  __syncthreads();  // stot visible to the CTA; no remote access after the
                    // cluster barrier
#pragma unroll
  for (int t = 0; t < TILES; ++t) {
    int c = cb + (warp + 8 * t) * 8 + 2 * (lane & 3);
    float w0 = wv[t][0], w1 = wv[t][1];
#pragma unroll
    for (int hrow = 0; hrow < 2; ++hrow) {
      int r = (lane >> 2) + hrow * 8;
      if (r >= M) continue;
      float s = stot[r];
      *reinterpret_cast<__nv_bfloat162*>(y + (long)r * width + c) =
          __floats2bfloat162_rn(acc[t][2 * hrow] * s * w0,
                                acc[t][2 * hrow + 1] * s * w1);
    }
  }
}

void check_view(const torch::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kBFloat16, name,
              " must be a CUDA bf16 tensor");
  TORCH_CHECK(t.dim() == 2 && t.stride(1) == 1, name,
              " must be 2-D with unit column stride");
  TORCH_CHECK(t.stride(0) % 8 == 0 &&
                  reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
              name, " must be 16-byte aligned per row");
}

// base: [M, >= 2 * inter] view (gate | up), h: [M, 256] view, bt: [256, 2 *
// inter] block-diagonal, mask: [>= M(, 1)] (the row mask of the whole batch:
// rows 16 t of every request are its seed rows); any M >= 1.
torch::Tensor silu_mul_lora_n(torch::Tensor base, torch::Tensor h,
                              torch::Tensor bt, torch::Tensor mask, int64_t pdl,
                              const std::optional<torch::Tensor>& pf,
                              int64_t tpc) {
  check_view(base, "base");
  check_view(h, "h");
  TORCH_CHECK(
      bt.is_contiguous() && bt.size(0) == 2 * RANK && bt.size(1) % 2 == 0,
      "bt must be [256, 2 * inter]");
  const int M = base.size(0);
  const int inter = bt.size(1) / 2;
  TORCH_CHECK(h.size(0) == M && h.size(1) == 2 * RANK,
              "silu_mul_lora_n: h must be [M, 2 x 128]");
  TORCH_CHECK(inter % F1_NC == 0 && base.size(1) >= 2 * inter, "bad widths");
  TORCH_CHECK(mask.scalar_type() == at::kBFloat16 && mask.is_contiguous() &&
                  mask.numel() >= M,
              "bad mask");
  const at::cuda::OptionalCUDAGuard guard(base.device());
  auto act = torch::empty({M, inter}, base.options());
  if (M == 0) return act;
  const int tiles = (M + 15) / 16;
  const int t = (int)std::max<int64_t>(1, std::min<int64_t>(tpc, tiles));
  cudaLaunchConfig_t cfg = {};
  static bool f1_configured = false;
  if (!f1_configured) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        silu_mul_lora_n_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
        F1_SMEM));
    f1_configured = true;
  }
  cfg.gridDim = dim3(inter / F1_NC, (tiles + t - 1) / t);
  cfg.blockDim = dim3(128);
  cfg.dynamicSmemBytes = F1_SMEM;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(
      &cfg, silu_mul_lora_n_kernel,
      reinterpret_cast<const __nv_bfloat16*>(base.data_ptr()),
      (long)base.stride(0),
      reinterpret_cast<const __nv_bfloat16*>(h.data_ptr()), (long)h.stride(0),
      reinterpret_cast<const __nv_bfloat16*>(bt.data_ptr()), inter,
      reinterpret_cast<const __nv_bfloat16*>(mask.data_ptr()), M,
      reinterpret_cast<__nv_bfloat16*>(act.data_ptr()),
      pf.has_value() ? reinterpret_cast<const unsigned char*>(pf->data_ptr())
                     : nullptr,
      pf.has_value() ? (long)(pf->numel() * pf->element_size()) : 0L, t));
  return act;
}

template <int CL, int NC>
void launch_norm_n(const torch::Tensor& base, const torch::Tensor& h,
                   const torch::Tensor& bt, const torch::Tensor& res,
                   const torch::Tensor& w, double eps,
                   const torch::Tensor& mask, int M, torch::Tensor& y,
                   torch::Tensor& res_out, int64_t pdl,
                   const std::optional<torch::Tensor>& pf) {
  auto kern = lora_add_rmsnorm_n_kernel<CL, NC>;
  const int smem = (16 * USTR + RANK * (NC + 8) + 2 * 16 * (NC + 8)) * 2;
  static bool configured = false;
  if (!configured) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    if (CL > 8)
      C10_CUDA_CHECK(cudaFuncSetAttribute(
          kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
    configured = true;
  }
  const int tiles = (M + 15) / 16;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(CL * tiles);
  cfg.blockDim = dim3(256);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = CL;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[1].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
  cfg.attrs = attr;
  cfg.numAttrs = 2;
  C10_CUDA_CHECK(cudaLaunchKernelEx(
      &cfg, kern, reinterpret_cast<const __nv_bfloat16*>(base.data_ptr()),
      (long)base.stride(0),
      reinterpret_cast<const __nv_bfloat16*>(h.data_ptr()), (long)h.stride(0),
      reinterpret_cast<const __nv_bfloat16*>(bt.data_ptr()), (int)bt.size(1),
      reinterpret_cast<const __nv_bfloat16*>(res.data_ptr()),
      (long)res.stride(0), w.data_ptr<float>(), (float)eps,
      reinterpret_cast<const __nv_bfloat16*>(mask.data_ptr()), M,
      reinterpret_cast<__nv_bfloat16*>(y.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(res_out.data_ptr()),
      pf.has_value() ? reinterpret_cast<const unsigned char*>(pf->data_ptr())
                     : nullptr,
      pf.has_value() ? (long)(pf->numel() * pf->element_size()) : 0L));
}

// base: [M, width] view, h: [M, 128] view, bt: [128, width], res: [M, width],
// w: fp32 [width] (1 + weight); any M >= 1
std::vector<torch::Tensor> lora_add_rmsnorm_n(
    torch::Tensor base, torch::Tensor h, torch::Tensor bt, torch::Tensor res,
    torch::Tensor w, double eps, torch::Tensor mask, int64_t cluster,
    int64_t pdl, const std::optional<torch::Tensor>& pf) {
  check_view(base, "base");
  check_view(h, "h");
  check_view(res, "res");
  const int M = base.size(0), width = bt.size(1);
  TORCH_CHECK(bt.is_contiguous() && bt.size(0) == RANK,
              "bt must be [128, width]");
  TORCH_CHECK(h.size(0) == M && res.size(0) == M && base.size(1) >= width &&
                  res.size(1) == width,
              "lora_add_rmsnorm_n: inconsistent rows / widths");
  TORCH_CHECK(
      w.scalar_type() == at::kFloat && w.is_contiguous() && w.numel() == width,
      "w must be fp32 [width]");
  TORCH_CHECK(mask.scalar_type() == at::kBFloat16 && mask.is_contiguous() &&
                  mask.numel() >= M,
              "bad mask");
  TORCH_CHECK(width == 5120, "lora_add_rmsnorm_n is built for width 5120");
  const at::cuda::OptionalCUDAGuard guard(base.device());
  auto y = torch::empty({M, width}, base.options());
  auto res_out = torch::empty({M, width}, base.options());
  if (M == 0) return {y, res_out};
  if (cluster == 16)
    launch_norm_n<16, 320>(base, h, bt, res, w, eps, mask, M, y, res_out, pdl,
                           pf);
  else if (cluster == 8)
    launch_norm_n<8, 640>(base, h, bt, res, w, eps, mask, M, y, res_out, pdl,
                          pf);
  else
    TORCH_CHECK(false, "cluster must be 8 or 16");
  return {y, res_out};
}

}  // namespace

#define UNO_LIB_DEF(ns, m) TORCH_LIBRARY(ns, m)
#define UNO_LIB_IMPL(ns, k, m) TORCH_LIBRARY_IMPL(ns, k, m)

UNO_LIB_DEF(UNO_FUSEDN_LIB, m) {
  m.def(
      "silu_mul_lora_n(Tensor base, Tensor h, Tensor bt, Tensor mask, int "
      "pdl=0, Tensor? pf=None, int tpc=1) -> Tensor");
  m.def(
      "lora_add_rmsnorm_n(Tensor base, Tensor h, Tensor bt, Tensor res, Tensor "
      "w, float eps, Tensor mask, int cluster, "
      "int pdl=0, Tensor? pf=None) -> Tensor[]");
}

UNO_LIB_IMPL(UNO_FUSEDN_LIB, CUDA, m) {
  m.impl("silu_mul_lora_n", &silu_mul_lora_n);
  m.impl("lora_add_rmsnorm_n", &lora_add_rmsnorm_n);
}
