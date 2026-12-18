# SPDX-License-Identifier: Apache-2.0
"""Low-bit copies of the target's linear weights for the Uno draft forward.

The draft forward is a second full-depth pass over a handful of rows, so its
cost is the bytes of weight it reads. These copies are read by that pass only,
through vLLM's Marlin kernels; the target keeps its own weights for prefill
and verification, so the output stays the target's.

Quantisation is round-to-nearest from the loaded weights, with no calibration:
    fp8      float8_e4m3fn, one scale per output channel, half the bytes
    int4     signed 4-bit, one scale per 128 inputs per output channel, a quarter
    int4g32  the same with one scale per 32 inputs (4.5 bits per weight)

Precomputed 4-bit weights (draft_linear_packed) at up to 16 rows can run
uno_marlin::gemm, a copy of vLLM's GPTQ-Marlin kernel with programmatic dependent launch
and a configuration per weight shape (the setting marlin_small_rows,
envs.marlin_small_rows_table).
"""

import sys
from collections.abc import Callable

import torch

import vllm._custom_ops as ops
from vllm.model_executor.layers.quantization.utils.marlin_utils import (
    apply_gptq_marlin_linear,
    marlin_make_workspace_new,
    marlin_permute_scales,
)
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp8 import (
    apply_fp8_marlin_linear,
    marlin_quant_fp8_torch,
)
from vllm.scalar_type import scalar_types
from vllm.v1.worker.gpu.spec_decode.uno import envs
from vllm.v1.worker.gpu.spec_decode.uno.kernel_libs import kernel_path

KINDS = ("fp8", "int4", "int4g32", "w8a8")
INT4_GROUPS = {"int4": 128, "int4g32": 32}


def _marlin_int4(weight: torch.Tensor, group: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack an [N, K] weight as Marlin uint4b8 with one scale per `group` inputs."""
    size_n, size_k = weight.shape
    grouped = weight.float().view(size_n, size_k // group, group)
    scale = torch.maximum(grouped.amax(-1) / 7, -grouped.amin(-1) / 8).clamp_(min=1e-8)
    codes = torch.round(grouped / scale.unsqueeze(-1)).clamp_(-8, 7).to(torch.int64) + 8
    # GPTQ layout: [K / 8, N] int32, input k = 8 i + j in nibble j of row i.
    codes = codes.view(size_n, size_k).t().reshape(size_k // 8, 8, size_n)
    shifts = (4 * torch.arange(8, device=weight.device)).view(1, 8, 1)
    packed = (codes << shifts).sum(1)
    packed = torch.where(packed >= 2**31, packed - 2**32, packed).to(torch.int32)
    qweight = ops.gptq_marlin_repack(packed.contiguous(), size_k, size_n, 4)
    scales = marlin_permute_scales(
        scale.t().contiguous().to(weight.dtype), size_k, size_n, group
    )
    return qweight, scales


def draft_linear(
    weight: torch.Tensor, kind: str, fp32_reduce: bool = True
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Return x -> x @ W^T computed from a `kind` copy of the [out, in] weight W.

    The output has `out` rounded up to a multiple of 64 columns. `fp32_reduce`
    is the kernels' own switch: sum the partial products of a long input in
    fp32 (vLLM's default) or in the model dtype.
    """
    if kind not in KINDS:
        raise ValueError(f"Uno draft weights must be one of {KINDS}; got {kind!r}.")
    weight = weight.detach()
    if weight.shape[1] % 128:
        raise ValueError(
            f"Uno draft weights need in % 128 == 0; got {weight.shape[0]} x "
            f"{weight.shape[1]}."
        )
    # The kernels work on 64 output channels at a time. Pad by repeating the
    # last row (an all-zero row has no fp8 scale); the caller gets the padded
    # output and takes the columns it knows.
    pad = -weight.shape[0] % 64
    if pad:
        weight = torch.cat([weight, weight[-1:].expand(pad, -1)], dim=0)
    size_n, size_k = weight.shape
    workspace = marlin_make_workspace_new(weight.device)

    if kind == "w8a8":
        # fp8 weights (one scale per output channel) x fp8 activations (one dynamic
        # scale per row), CUTLASS on Hopper tensor cores: the format for large row
        # counts, where Marlin's weight-only kernels lose.
        s_w = (weight.float().abs().amax(1, keepdim=True) / 448.0).clamp_(min=1e-12)
        w_q = (weight.float() / s_w).to(torch.float8_e4m3fn)
        b = w_q.t()
        s_b = s_w.t().contiguous().float()

        def apply(x: torch.Tensor) -> torch.Tensor:
            x_q, s_a = ops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)
            return ops.cutlass_scaled_mm(x_q, b, s_a, s_b, x.dtype)

        return apply

    if kind == "fp8":
        _, qweight, scales = marlin_quant_fp8_torch(weight, -1)

        def apply(x: torch.Tensor) -> torch.Tensor:
            return apply_fp8_marlin_linear(
                x,
                qweight,
                scales,
                workspace,
                size_n,
                size_k,
                None,
                use_fp32_reduce=fp32_reduce,
            )

        return apply

    qweight, scales = _marlin_int4(weight, INT4_GROUPS[kind])
    no_zero_points = torch.empty(0, dtype=torch.int, device=weight.device)

    def apply(x: torch.Tensor) -> torch.Tensor:
        return apply_gptq_marlin_linear(
            x,
            qweight,
            scales,
            no_zero_points,
            workspace,
            scalar_types.uint4b8,
            size_n,
            size_k,
            use_fp32_reduce=fp32_reduce,
        )

    return apply


# uno_marlin::gemm for 4-bit draft GEMMs at <= 16 bf16 rows, on the weights and scales
# vLLM's Marlin kernel takes (same repack, same scale permutation, same padding). Rows
# 1-8 run its 8-row instantiation with SMALL_ROWS_CONFIG; rows 9-16 the table's entry
# for the weight shape, SMALL_ROWS_CONFIG for shapes without one. A config is (thread
# config, blocks per SM, pipeline stages, PDL mode). More rows, other dtypes and shapes
# the kernel does not support run vLLM's apply_gptq_marlin_linear.
SMALL_ROWS_CONFIG = (
    0,
    1,
    4,
    3,
)  # thread_k = thread_n = 128 (256 threads), 1 block per SM, 4 stages, PDL mode 3
_small_rows: dict = {}


def _small_rows_locks(device: torch.device) -> torch.Tensor:
    """Loads uno_marlin and its table on first use; returns one weight's lock array."""
    if not _small_rows:
        cfg = envs.marlin_small_rows_table()
        path = cfg["source"]
        so = kernel_path("uno_marlin")
        table = {k: tuple(int(x) for x in v) for k, v in cfg["shapes"].items()}
        torch.ops.load_library(so)
        _small_rows.update(
            table=table,
            sms=torch.cuda.get_device_properties(device).multi_processor_count,
            shown=set(),
        )
        print(
            f"[uno-marlin] int4 draft GEMMs -> uno_marlin::gemm, table {path} {table} "
            f"({so})",
            file=sys.stderr,
            flush=True,
        )
    return torch.zeros(_small_rows["sms"] * 8 + 8, dtype=torch.int32, device=device)


def _small_rows_configs(
    size_n: int, size_k: int, marlin_scales: torch.Tensor
) -> tuple[tuple, bool, bool]:
    """(config at 9-16 rows, whether the kernel takes this shape at 9-16 rows, at 1-8
    rows)."""
    supported = torch.ops.uno_marlin.supported
    big = _small_rows["table"].get(f"{size_n}x{size_k}", SMALL_ROWS_CONFIG)
    ok_big = marlin_scales.dtype == torch.bfloat16 and supported(
        16, size_n, size_k, big[0]
    )
    ok_small = marlin_scales.dtype == torch.bfloat16 and supported(8, size_n, size_k, 0)
    if (size_n, size_k) not in _small_rows["shown"]:
        _small_rows["shown"].add((size_n, size_k))
        print(
            f"[uno-marlin] {size_n}x{size_k}: rows 9-16 -> "
            f"{big if ok_big else 'stock'}, rows 1-8 -> "
            f"{SMALL_ROWS_CONFIG if ok_small else 'stock'}",
            file=sys.stderr,
            flush=True,
        )
    return big, ok_big, ok_small


def draft_linear_packed(
    packed: torch.Tensor, scales: torch.Tensor, fp32_reduce: bool = True
) -> Callable[[torch.Tensor], torch.Tensor]:
    """x -> x @ W^T from precomputed 4-bit weights (e.g. GPTQ-calibrated, see
    gptq_draft.py): GPTQ-packed uint4b8 codes [K/8, N] int32 and scales [K/128, N], the
    tensors _marlin_int4 builds from round-to-nearest. The output has N rounded up to a
    multiple of 64 columns, padded by repeating the last column, as draft_linear does.
    """
    size_k, size_n = packed.shape[0] * 8, packed.shape[1]
    pad = -size_n % 64
    if pad:
        packed = torch.cat([packed, packed[:, -1:].expand(-1, pad)], dim=1)
        scales = torch.cat([scales, scales[:, -1:].expand(-1, pad)], dim=1)
        size_n += pad
    workspace = marlin_make_workspace_new(packed.device)
    small_rows = fp32_reduce and envs.marlin_small_rows_table() is not None
    locks = _small_rows_locks(packed.device) if small_rows else None
    qweight = ops.gptq_marlin_repack(packed.contiguous(), size_k, size_n, 4)
    marlin_scales = marlin_permute_scales(scales.contiguous(), size_k, size_n, 128)
    no_zero_points = torch.empty(0, dtype=torch.int, device=packed.device)

    if small_rows:
        big, ok_big, ok_small = _small_rows_configs(size_n, size_k, marlin_scales)
        gemm = torch.ops.uno_marlin.gemm

        def apply_small_rows(x: torch.Tensor) -> torch.Tensor:
            x2 = x.reshape(-1, x.shape[-1])
            m = x2.shape[0]
            if x2.dtype == torch.bfloat16 and 8 < m <= 16 and ok_big:
                out = gemm(x2, qweight, marlin_scales, locks, size_n, size_k, *big, 1)
            elif x2.dtype == torch.bfloat16 and 1 <= m <= 8 and ok_small:
                out = gemm(
                    x2,
                    qweight,
                    marlin_scales,
                    locks,
                    size_n,
                    size_k,
                    *SMALL_ROWS_CONFIG,
                    1,
                )
            else:
                out = apply_gptq_marlin_linear(
                    x2,
                    qweight,
                    marlin_scales,
                    no_zero_points,
                    workspace,
                    scalar_types.uint4b8,
                    size_n,
                    size_k,
                    use_fp32_reduce=fp32_reduce,
                )
            return out.reshape(x.shape[:-1] + (size_n,))

        return apply_small_rows

    def apply(x: torch.Tensor) -> torch.Tensor:
        return apply_gptq_marlin_linear(
            x,
            qweight,
            marlin_scales,
            no_zero_points,
            workspace,
            scalar_types.uint4b8,
            size_n,
            size_k,
            use_fp32_reduce=fp32_reduce,
        )

    return apply
