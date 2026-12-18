# SPDX-License-Identifier: Apache-2.0
"""Fused RMSNorm for the Uno draft forward.

The decoder's RMSNorm scales by (1 + w) in fp32, which vLLM's C kernel does not
take, so it runs the native fp32 formula. Inside the model's compiled forward
that formula is fused; the draft forward calls the layers directly, where it is
a dozen small kernels per norm, twice per layer. Here the same formula is
compiled on its own, once, and swapped in for the draft forward only.

A merged draft (no LoRA delta to add) runs the residual norms as one
PDL-launched kernel instead (uno_fusedm::add_rmsnorm, use_merged_kernel).
"""

import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager

import torch
import torch.nn as nn

from vllm.config import CompilationMode
from vllm.config.compilation import CompilationConfig
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.utils import maybe_disable_graph_partition
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.spec_decode.uno.gated_lora import FUSED_TILE_ROWS
from vllm.v1.worker.gpu.spec_decode.uno.kernel_libs import kernel_path


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    # ir.ops.rms_norm, with weight = 1 + w already in fp32.
    out = x.to(torch.float32)
    variance = out.pow(2).mean(dim=-1, keepdim=True)
    out = out * torch.rsqrt(variance + eps)
    return (out * weight).to(x.dtype)


def _add_rms_norm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    # ir.ops.fused_add_rms_norm, likewise.
    out = x.to(torch.float32) + residual.to(torch.float32)
    residual = out.to(x.dtype)
    variance = out.pow(2).mean(dim=-1, keepdim=True)
    out = out * torch.rsqrt(variance + eps)
    return (out * weight).to(x.dtype), residual


def compilation_enabled(compilation_config: CompilationConfig) -> bool:
    """Whether vLLM compiles at all: without it the swap would gain nothing."""
    return (
        compilation_config.mode != CompilationMode.NONE
        and compilation_config.backend != "eager"
    )


def _compile(fn: Callable) -> Callable:
    backend = current_platform.simple_compile_backend
    return torch.compile(
        fn,
        dynamic=True,
        backend=backend,
        options=maybe_disable_graph_partition(backend),
    )


class DraftNorms:
    def __init__(
        self,
        norms: list[nn.Module],
        compile_fn: Callable[[Callable], Callable] = _compile,
    ):
        rms_norm, add_rms_norm = compile_fn(_rms_norm), compile_fn(_add_rms_norm)
        # A GatedLoRA with fuse_post: its pending down / out_proj / o_proj delta is
        # added inside the norm (uno_fused::lora_add_rmsnorm, one cluster of
        # `fuse_cluster` CTAs; uno_fusedn::lora_add_rmsnorm_n above one 16-row tile).
        self.lora = None
        self.fuse_cluster = 16
        # A merged draft: the residual norms' PDL mode for uno_fusedm::add_rmsnorm
        # (None: not merged).
        self.merged_pdl: int | None = None
        self._merged_said = False
        self._forwards: list[tuple[nn.Module, Callable]] = []
        for norm in norms:
            if type(norm) is not GemmaRMSNorm:
                raise ValueError(
                    "Uno draft norms replace GemmaRMSNorm only; got "
                    f"{type(norm).__name__}."
                )
            weight = norm.weight.detach().float() + 1.0
            self._forwards.append(
                (
                    norm,
                    self._make_forward(
                        rms_norm, add_rms_norm, weight, norm.variance_epsilon
                    ),
                )
            )

    def use_merged_kernel(self, pdl: int) -> None:
        """A merged draft: residual add + RMSNorm as uno_fusedm::add_rmsnorm (bf16 rows,
        unit inner stride)."""
        if not hasattr(torch.ops, "uno_fusedm") or not hasattr(
            torch.ops.uno_fusedm, "add_rmsnorm"
        ):
            torch.ops.load_library(kernel_path("uno_fusedm"))
        self.merged_pdl = pdl

    def _merged_layout(self, x: torch.Tensor, residual: torch.Tensor) -> bool:
        return (
            x.dim() == 2
            and x.dtype == torch.bfloat16
            and residual.dtype == torch.bfloat16
            and x.stride(1) == 1
            and residual.stride(1) == 1
            and x.stride(0) % 2 == 0
            and residual.stride(0) % 2 == 0
        )

    def _make_forward(self, rms_norm, add_rms_norm, weight: torch.Tensor, eps: float):
        def forward(x, residual=None):
            if residual is None:
                return rms_norm(x, weight, eps)
            if self.merged_pdl is not None and self._merged_layout(x, residual):
                if not self._merged_said:
                    self._merged_said = True
                    print(
                        "[uno-norms] merged draft: residual RMSNorms -> "
                        "uno_fusedm::add_rmsnorm",
                        file=sys.stderr,
                        flush=True,
                    )
                y, res = torch.ops.uno_fusedm.add_rmsnorm(
                    x, residual, weight, eps, self.merged_pdl
                )
                return y, res
            delta = self.lora.pop_norm() if self.lora is not None else None
            if delta is not None:
                fused = (
                    torch.ops.uno_fused.lora_add_rmsnorm
                    if x.shape[0] <= FUSED_TILE_ROWS
                    else torch.ops.uno_fusedn.lora_add_rmsnorm_n
                )
                y, res = fused(
                    x,
                    delta[0],
                    delta[1],
                    residual,
                    weight,
                    eps,
                    self.lora.row_mask,
                    self.fuse_cluster,
                    self.lora.fuse_pdl,
                    self.lora.next_b(delta[1]),
                )
                return y, res
            return add_rms_norm(x, residual, weight, eps)

        return forward

    @contextmanager
    def active(self) -> Iterator[None]:
        for norm, forward in self._forwards:
            norm.forward = forward
        try:
            yield
        finally:
            for norm, _ in self._forwards:
                del norm.forward
