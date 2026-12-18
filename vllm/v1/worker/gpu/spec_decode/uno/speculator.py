# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# The speculator interface methods and their CUDA-graph dispatch follow vLLM's DFlash
# speculator, vllm/v1/worker/gpu/spec_decode/dflash/speculator.py (v0.30.0).
"""Uno (arXiv 2609.04010) linear sampler on a hybrid GDN + attention target.

Per round, for a request whose committed length is L:

  draft   one forward of the TARGET's own layers over [seed, noise x (K-1)] at
          positions L-1 .. L+K-2, where the seed is the last sampled token. Row 0
          uses the original weights and yields the exact next token; rows 1..K-1
          carry the Uno LoRA and yield the draft.
  verify  the target's verify step over [seed, draft x K], plus up to 8
          sibling leaves: at each of the first draft rows, the draft's best
          token other than its draft (tree_verify.py).

The draft leaves no trace. Attention K/V for its positions land in the request's
own pages and are rewritten by the verify before being read. A request holds
two GDN state pages per group, the committed one and the draft's scratch
(`state_tables.build_draft_state_table`); the verify writes no per-token state
and commits the accepted rows in place (tree_verify.py).
"""

import sys
from contextlib import nullcontext
from typing import Any

import torch
import torch.nn as nn

from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import BatchDescriptor, set_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec
from vllm.v1.worker.gpu.attn_utils import (
    build_attn_metadata,
    build_slot_mappings_by_layer,
)
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.dp_utils import DPSyncState, dispatch_cg_and_sync_dp
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.model_states.interface import ModelState
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridAttnMetadata
from vllm.v1.worker.gpu.spec_decode.dflash.cudagraph import DFlashCudaGraphManager
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import prepare_dflash_inputs
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator
from vllm.v1.worker.gpu.spec_decode.uno import (
    checkpoint,
    draft_bridge,
    envs,
    gdn_draft,
    settings,
    spec_table,
    tree_verify,
)
from vllm.v1.worker.gpu.spec_decode.uno.draft_norms import (
    DraftNorms,
    compilation_enabled,
)
from vllm.v1.worker.gpu.spec_decode.uno.draft_weights import (
    KINDS,
    draft_linear,
    draft_linear_packed,
)
from vllm.v1.worker.gpu.spec_decode.uno.gated_lora import GatedLoRA, load_uno_adapter
from vllm.v1.worker.gpu.spec_decode.uno.kernel_libs import kernel_path
from vllm.v1.worker.gpu.spec_decode.uno.prep_kernels import uno_prep
from vllm.v1.worker.gpu.spec_decode.uno.state_tables import (
    BatchedConvStager,
    build_draft_state_table,
    draft_seed_positions,
    pad_slots_past_limit,
    stage_conv_windows,
    write_mrope_positions,
)
from vllm.v1.worker.gpu.spec_decode.uno.state_tables_fast import (
    draft_rows,
    fill_draft_state_table,
)
from vllm.v1.worker.utils import AttentionGroup

logger = init_logger(__name__)

# Seed of the noise ids of the draft's placeholder rows (uniform ids, as in training).
# The ids are keyed by the request's position under this seed
# (state_tables_fast.draft_rows), so they repeat run to run.
NOISE_SEED = 718300


def _log_prep(msg: str) -> None:
    print(f"[uno-prep] {msg}", file=sys.stderr, flush=True)


def unsupported_reason(vllm_config: VllmConfig) -> str | None:
    """Why this configuration cannot run `uno`, or None if it can."""
    if vllm_config.cache_config.mamba_cache_mode != "none":
        return (
            "uno requires prefix caching to be disabled "
            "(enable_prefix_caching=False): its draft forward addresses a "
            "request's GDN state blocks by column, which only the 'none' mamba "
            "cache mode provides."
        )
    parallel = vllm_config.parallel_config
    for name in (
        "tensor_parallel_size",
        "data_parallel_size",
        "pipeline_parallel_size",
        "prefill_context_parallel_size",
    ):
        if getattr(parallel, name) != 1:
            return f"uno supports {name}=1 only."
    if vllm_config.lora_config is not None:
        return (
            "uno cannot run on a LoRA-enabled engine: its draft forward would "
            "go through the engine's LoRA layers with the target's token mapping."
        )
    return None


class _FixedBlockDraftGraphs(DFlashCudaGraphManager):
    """The draft graphs of one (b, L) shape of the speculation table: those of an engine
    that always drafts b."""

    def __init__(self, table: "spec_table.SpecTable", *args, **kwargs):
        self.spec_table = (
            table  # read by _init_candidates, which the base __init__ calls
        )
        super().__init__(*args, **kwargs)

    def _init_candidates(self) -> None:
        self.spec_table.build_draft_graphs(self, self.decode_query_len)


def _draft_graphs_name(b: int, L: int) -> str:
    return f"_draft_graphs_b{b}_l{L}"


class UnoSpeculator(DraftModelSpeculator):
    _speculator_name = "Uno"

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        super().__init__(vllm_config, device)
        reason = unsupported_reason(vllm_config)
        if reason is not None:
            raise ValueError(reason)
        # The settings (settings.py): code defaults, the draft checkpoint's
        # uno_config.json, then the speculative config's "uno" entry and VLLM_UNO_*
        # variables. The checkpoint (checkpoint.py) is the adapter or the merged draft
        # weights.
        cfg = self.settings = settings.install(vllm_config)
        self.checkpoint = cfg.checkpoint

        # K: one seed row plus K - 1 noise rows in, K proposals out.
        self.block = self.num_speculative_steps
        # State blocks a request owns in each GDN group.
        self.state_width = self.block + 1
        # "fp8" / "int4" / "int4g32" / "w8a8": the draft forward reads a low-bit copy of
        # every adapted projection (draft_weights.py). Costs acceptance, never output.
        # "bf16": a merged-bf16 checkpoint's own W + BA. The LoRA delta is computed in
        # the model's dtype.
        self.draft_weights = cfg.draft_weights
        if self.draft_weights and self.draft_weights not in KINDS + ("bf16",):
            raise ValueError(
                f"Uno setting draft_weights must be one of {KINDS + ('bf16',)}."
            )
        # The Marlin kernels reduce the draft weights' GEMMs in fp32 (see draft_linear).
        # With low-bit draft weights, the LoRA's A is folded into the draft weight as
        # extra output channels (one addmm per module instead of a GEMM and an addmm).
        self.draft_fp32_reduce = True
        #   fuse_post  at up to 128 draft rows, add the LoRA delta of gate_up inside the
        #              activation and of
        #   down / out_proj / o_proj inside the next RMSNorm (uno_fused ops for one
        #   16-row tile, uno_fusedn above)
        self.fuse_post = cfg.fuse_post
        self.fuse_cluster = cfg.fuse_cluster
        if self.fuse_post:
            torch.ops.load_library(kernel_path("uno_fused"))
            torch.ops.load_library(kernel_path("uno_fusedn"))
        # Above this many draft rows the draft reads draft_large, or the target's
        # weights: a low-bit kernel decodes per row and the dense GEMM wins once the
        # batch is large. A merged-bf16 draft reads its weights at every count.
        self.draft_weights_max_rows = cfg.draft_weights_max_rows
        #   merge_lora     the draft weights have B @ A folded in (every draft row, seed
        #                  included)
        #   fold_ba        compute in_proj_ba in the same draft GEMM as in_proj_qkvz
        #   draft_lmhead   fp8 / int4 copy of the LM head for the draft rows (greedy
        #                  drafts only)
        #   stage_batched  stage every GDN layer's conv history in one kernel per group
        self.merge_lora = cfg.merge_lora
        self.fold_ba = cfg.fold_ba
        self.draft_lmhead = cfg.draft_lmhead
        self.stage_batched = cfg.stage_batched
        #   draft_gptq   precomputed (GPTQ-calibrated) 4-bit draft weights instead of
        #                round-to-nearest
        self.draft_gptq = cfg.draft_gptq
        #   draft_large  above draft_weights_max_rows rows, read this copy instead of
        #                the target's weights
        self.draft_large = cfg.draft_large
        if self.draft_gptq and self.draft_weights != "int4":
            raise ValueError("Uno setting draft_gptq needs draft_weights int4.")
        if (self.merge_lora or self.fold_ba) and not self.draft_weights:
            raise ValueError("Uno settings merge_lora / fold_ba need draft_weights.")
        if self.draft_weights == "bf16" and (
            self.checkpoint["layout"] != "merged-bf16"
            or self.draft_large
            or self.fuse_post
        ):
            raise ValueError(
                "Uno setting draft_weights bf16 reads a merged-bf16 checkpoint's "
                "weights at every row "
                "count: no draft_large or fuse_post."
            )
        if self.checkpoint["layout"] == "merged-bf16" and self.draft_weights != "bf16":
            raise ValueError(
                "A merged-bf16 checkpoint is served with draft_weights bf16."
            )
        if self.draft_lmhead and self.draft_lmhead not in KINDS:
            raise ValueError(f"Uno setting draft_lmhead must be one of {KINDS}.")
        self._draft_lm_head = None
        # The model runner's hooks of the tree verify (tree_verify.py), set by
        # load_model.
        self.verify_hooks = None
        #   fast_tables  the draft state tables in one Triton kernel per GDN group
        #                (state_tables_fast.py)
        self.fast_tables = cfg.fast_tables
        #   fast_meta  on full-graph rounds after the first with the same shape, refresh
        #              only the GDN builders'
        #   buffers the draft reads (state indices, accepted counts, query starts; the
        #   verify overwrites them) instead of rebuilding every group's metadata in
        #   Python; attention groups are still built
        self.fast_meta = cfg.fast_meta
        self._meta_key: tuple | None = None
        #   fast_rows  seed positions, slot padding and noise ids in one kernel
        #              (state_tables_fast.py)
        self.fast_rows = cfg.fast_rows
        # With fast_rows, fast_tables, one attention group and GDN groups, a round's
        # seed rows, M-RoPE positions, draft state tables and GDN builder refresh run as
        # one launch (prep_kernels.py); decided at the first real round.
        self._fused_prep: bool | None = None
        self._eager_prep_said = False
        self._prep_pointer_key: tuple | None = None
        self._prep_pointers: torch.Tensor | None = None
        # num_accepted of the draft's GDN metadata: one constant tensor
        # (_build_draft_attn_metadata)
        self._draft_num_accepted: torch.Tensor | None = None
        #   draft_skip "4-35"  the draft forward skips these decoder layers (Uno-Half;
        #                      draft_bridge maps over them)
        skip: set[int] = set()
        for part in filter(None, cfg.draft_skip.split(",")):
            lo, _, hi = part.partition("-")
            skip.update(range(int(lo), int(hi or lo) + 1))
        self.draft_skip = frozenset(skip)
        #   draft_bridge "LO-HI:<file>[,...]"  (draft_bridge.py) fitted linear maps over
        #                                      skipped spans; the spans must
        #   be exactly draft_skip's layers. Every draft row enters layer HI+1 with h + h
        #   @ W + c, h the residual after layer LO-1. Empty: no change.
        self.draft_bridge_spec = cfg.draft_bridge
        self.draft_bridges: dict = {}
        self._stagers: dict[int, BatchedConvStager] = {}

        max_sampled = self.max_num_reqs * self.block
        self.sample_indices = torch.zeros(max_sampled, dtype=torch.int64, device=device)
        self.sample_pos = torch.zeros(max_sampled, dtype=torch.int64, device=device)
        # -1 marks an inert sampling row (see DFlashSpeculator).
        self.sample_idx_mapping = torch.full(
            (max_sampled,), -1, dtype=torch.int32, device=device
        )
        self.sample_col = torch.arange(
            self.block, dtype=torch.int32, device=device
        ).repeat(self.max_num_reqs)
        # prepare_dflash_inputs also emits the target rows' context positions
        # and slots for DFlash's K/V precompute. Uno reads the target's own
        # cache, so these are write-only scratch.
        self._context_positions = torch.zeros(
            self.max_num_tokens, dtype=torch.int64, device=device
        )
        self._context_slots = torch.zeros(
            self.max_num_tokens, dtype=torch.int64, device=device
        )

        # 1 on noise rows, 0 on seed rows. Rows are laid out K per request.
        self.row_mask = torch.ones(
            self.max_num_tokens,
            1,
            dtype=self.dtype,
            device=device,
        )
        self.row_mask[0 :: self.block] = 0
        self.noise_generator = torch.Generator(device=device).manual_seed(NOISE_SEED)
        self.rope_state = None
        self.positions_nd: torch.Tensor | None = None

        self.query_cudagraph_manager: DFlashCudaGraphManager | None = None
        # The speculation table (VLLM_UNO_SPEC_TABLE, spec_table.py): each round's chain
        # block b and leaves L by the number of running requests, with draft graphs per
        # (b, L). None: every round has this engine's shape.
        self.spec_table = spec_table.get(vllm_config)
        self._round_shape: tuple[int, int] | None = None
        self._draft_qsl_by_block: dict[int, torch.Tensor] = {}
        self.state_tables: dict[int, torch.Tensor] = {}
        self.stage: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    # ---- model: the draft is the target ----
    def load_draft_model(
        self, target_model: nn.Module, target_attn_layer_names: set[str]
    ) -> nn.Module:
        return target_model

    def load_model(self, target_model: nn.Module) -> None:
        super().load_model(target_model)
        # The draft block is text only.
        self.supports_mm_inputs = False
        causal = getattr(target_model, "language_model", target_model)
        self.decoder = causal.model
        layers = self.decoder.layers
        if not all(hasattr(layer, "layer_type") for layer in layers):
            raise ValueError(
                "uno supports the Qwen3.5-family hybrid decoder only; got "
                f"{type(target_model).__name__}."
            )
        merged_weights = None
        if self.checkpoint["layout"] == "merged-bf16":
            # the merged W + BA of every layer the draft runs, read in place of the
            # target's weights
            state, scale = {}, 0.0
            merged_weights = checkpoint.load_merged_weights(
                self.checkpoint["weights"], set(range(len(layers))) - self.draft_skip
            )
        else:
            state, scale = load_uno_adapter(self.checkpoint["adapter"])
        if self.draft_weights == "bf16":
            draft_base = lambda weight: (
                lambda x, w=weight.contiguous(): torch.nn.functional.linear(x, w)  # noqa: B008
            )  # noqa: E731
        elif self.draft_weights:
            draft_base = lambda weight: draft_linear(
                weight, self.draft_weights, self.draft_fp32_reduce
            )  # noqa: E731
        else:
            draft_base = None
        self.lora = GatedLoRA(
            layers,
            state,
            scale,
            self.row_mask,
            self.device,
            self.dtype,
            draft_base,
            fold=bool(self.draft_weights) and not self.merge_lora,
            block=self.block if self.draft_weights else None,
            max_rows=self.draft_weights_max_rows
            if self.draft_weights and self.draft_weights != "bf16"
            else None,
            merge=self.merge_lora,
            fold_ba=self.fold_ba,
            precomputed=checkpoint.load_draft_int4(self.draft_gptq)
            if self.draft_gptq
            else None,
            packed_base=(
                lambda packed, scales: draft_linear_packed(
                    packed, scales, self.draft_fp32_reduce
                )
            ),
            large_base=(
                (
                    lambda weight: draft_linear(
                        weight, self.draft_large, self.draft_fp32_reduce
                    )
                )
                if self.draft_large
                else None
            ),
            fuse_post=self.fuse_post,
            merged_weights=merged_weights,
        )
        del merged_weights
        if self.draft_lmhead:
            lm_head = getattr(causal, "lm_head", None) or target_model.lm_head
            self._draft_lm_head = draft_linear(
                lm_head.weight, self.draft_lmhead, self.draft_fp32_reduce
            )
        norms = [
            norm
            for layer in layers
            for norm in (layer.input_layernorm, layer.post_attention_layernorm)
        ] + [self.decoder.norm]
        self.draft_norms = (
            DraftNorms(norms)
            if compilation_enabled(self.vllm_config.compilation_config)
            else None
        )
        if envs.merged_kernel("norm") and self.draft_norms is not None:
            # a merged draft adds no LoRA delta: its residual norms run as one LoRA-free
            # kernel
            self.draft_norms.use_merged_kernel(envs.fuse_pdl())
        if self.fuse_post:
            if self.draft_norms is None:
                raise ValueError(
                    "VLLM_UNO_FUSE_POST needs the compiled draft norms (torch.compile "
                    "on)."
                )
            self.draft_norms.lora = self.lora
            self.draft_norms.fuse_cluster = self.fuse_cluster
        self.gdn_modules = [
            layer.linear_attn
            for layer in layers
            if layer.layer_type == "linear_attention"
        ]
        self.conv_history = self.gdn_modules[0].conv_kernel_size - 1
        logger.info(
            "%s: draft = target (%d layers, %d GDN), block %d, %d adapted modules, "
            "scale %.1f, checkpoint %s, draft weights %s, merge_lora %s, fold_ba %s, "
            "draft_lmhead %s, stage_batched %s, gptq %s",
            self._speculator_name,
            len(layers),
            len(self.gdn_modules),
            self.block,
            self.lora.num_modules,
            scale,
            checkpoint.describe(self.checkpoint),
            self.draft_weights or "the target's",
            self.merge_lora,
            self.fold_ba,
            self.draft_lmhead or "the target's",
            self.stage_batched,
            self.draft_gptq or "no",
        )
        if self.draft_bridge_spec:
            self.draft_bridges = draft_bridge.load_all(
                self.draft_bridge_spec, layers, self.draft_skip, self.device, self.dtype
            )
            for bridge in self.draft_bridges.values():
                logger.info(
                    "%s: draft bridge %s", self._speculator_name, bridge.describe()
                )
        # The verify's leaf, record and commit buffers, before any graph capture.
        self.verify_hooks = tree_verify.allocate(self, target_model)

    def set_attn(
        self,
        model_state: ModelState,
        kv_cache_config: KVCacheConfig,
        block_tables: BlockTables,
        target_input_buffers: InputBuffers,
        target_attn_groups: list[list[AttentionGroup]],
    ) -> None:
        # No super().set_attn(): the draft adds no layers, so there are no
        # draft attention groups to build. It runs the target's layers through
        # the target's own metadata builders.
        self.model_state = model_state
        self.kv_cache_config = kv_cache_config
        self.block_tables = block_tables
        self.target_input_buffers = target_input_buffers
        self.target_attn_groups = target_attn_groups
        self.attn_groups = target_attn_groups
        # M-RoPE targets take one position per axis; the runner keeps each
        # request's offset from its token index in the rope state.
        self.rope_state = getattr(model_state, "rope_state", None)
        if self.rope_state is not None:
            self.positions_nd = torch.zeros(
                self.rope_state.num_dims,
                self.max_num_tokens,
                dtype=torch.int64,
                device=self.device,
            )

        groups = kv_cache_config.kv_cache_groups
        self.mamba_gids = [
            gid
            for gid, group in enumerate(groups)
            if isinstance(group.kv_cache_spec, MambaSpec)
        ]
        self.attn_gids = [
            gid for gid in range(len(groups)) if gid not in self.mamba_gids
        ]
        self.gid_of_layer = {
            name: gid for gid, group in enumerate(groups) for name in group.layer_names
        }
        for gid in self.mamba_gids:
            self.state_tables[gid] = torch.zeros(
                self.max_num_reqs,
                self.state_width,
                dtype=torch.int32,
                device=self.device,
            )
            self.stage[gid] = tuple(
                torch.zeros(self.max_num_reqs, dtype=torch.int64, device=self.device)
                for _ in range(3)
            )
        tree_verify.check_state_pages(self)

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        wants_full = cudagraph_mode.decode_mode() == CUDAGraphMode.FULL
        mode = CUDAGraphMode.FULL_DECODE_ONLY if wants_full else CUDAGraphMode.NONE
        if self.spec_table is None:
            self.query_cudagraph_manager = DFlashCudaGraphManager(
                self.vllm_config, self.device, mode, decode_query_len=self.block
            )
        else:
            # One manager per (b, L), each a plain attribute: vLLM's graph-memory
            # profiling drops every CudaGraphManager attribute of the speculator after
            # its throwaway capture, and this re-creates them.
            for b, L in self.spec_table.shapes:
                setattr(
                    self,
                    _draft_graphs_name(b, L),
                    _FixedBlockDraftGraphs(
                        self.spec_table,
                        self.vllm_config,
                        self.device,
                        mode,
                        decode_query_len=b,
                    ),
                )
            self.query_cudagraph_manager = getattr(
                self, _draft_graphs_name(*self.spec_table.lookup(1))
            )
            self._round_shape = None
            spec_table.log(
                f"draft managers per (b, L): {self.spec_table.shapes} (mode {mode})"
            )
        logger.info("%s: draft CUDA graph mode %s", self._speculator_name, mode)

    def _set_round_shape(self, b: int, L: int) -> None:
        """The next draft forward's shape from the speculation table: chain block b (the
        seed row and b - 1 noise rows per request, b drafts out) and L sibling leaves,
        with the draft graphs captured for it. A round of a shape with leaves drafted
        without them (L = 0, a request is not greedy) uses the graphs of its block's
        shape: they depend on b alone, and the leaves they compute are not stored."""
        if self._round_shape == (b, L):
            return
        prev_b = self.block
        self.block = b
        if getattr(self.lora, "block", None) is not None:
            self.lora.block = b
        if b != prev_b:
            self.row_mask.fill_(1)
            self.row_mask[0::b] = 0
            n = self.max_num_reqs * b
            self.sample_col[:n].copy_(
                torch.arange(b, dtype=self.sample_col.dtype, device=self.device).repeat(
                    self.max_num_reqs
                )
            )
            qsl = self._draft_qsl_by_block.get(b)
            if qsl is None:
                qsl = (
                    torch.arange(
                        self.max_num_reqs + 1, dtype=torch.int32, device=self.device
                    )
                    * b
                )
                self._draft_qsl_by_block[b] = qsl
            self._draft_qsl = qsl
        mgr = getattr(self, _draft_graphs_name(b, L), None)
        if mgr is None:
            mgr = next(
                (
                    getattr(self, _draft_graphs_name(bb, LL), None)
                    for bb, LL in self.spec_table.shapes
                    if bb == b
                ),
                None,
            )
        if mgr is not None:
            self.query_cudagraph_manager = mgr
        tree_verify.set_draft_leaves(L)
        self._round_shape = (b, L)

    def capture(self) -> None:
        if self.spec_table is None:
            self._capture_draft_graphs()
            return
        try:
            for b, L in self.spec_table.shapes:
                self._set_round_shape(b, L)
                self.query_cudagraph_manager = getattr(self, _draft_graphs_name(b, L))
                self._capture_draft_graphs()
        finally:
            self._set_round_shape(*self.spec_table.lookup(1))

    def _capture_draft_graphs(self) -> None:
        assert self.query_cudagraph_manager is not None
        if self.query_cudagraph_manager.cudagraph_mode == CUDAGraphMode.NONE:
            return
        if self.stage_batched:
            dim_first = is_conv_state_dim_first()
            for gid in self.mamba_gids:
                convs = [
                    module.kv_cache[0]
                    for module in self.gdn_modules
                    if self.gid_of_layer[module.prefix] == gid
                ]
                self._stagers[gid] = BatchedConvStager(convs, dim_first)
        # Capture against null blocks: padded rows must not touch live state.
        self.sample_indices.zero_()
        self.sample_pos.zero_()
        self.sample_idx_mapping.fill_(-1)
        for gid in self.mamba_gids:
            self.state_tables[gid].zero_()
            for buffer in self.stage[gid]:
                buffer.zero_()
        self.query_cudagraph_manager.capture(
            self._generate_draft,
            self.input_buffers,
            self.block_tables,
            self.attn_groups,
            self.kv_cache_config,
            self.max_model_len,
            causal=True,
            progress_bar_desc="Capturing uno CUDA graphs",
        )

    # ---- GDN state ----
    def _stage_conv_windows(self, num_reqs: int) -> None:
        """Copy each request's committed convolution history into its scratch
        block, at the offset the kernel reads when num_accepted == state_width."""
        dim_first = is_conv_state_dim_first()
        for gid in self.mamba_gids:
            src_block, dst_block, src_offset = (b[:num_reqs] for b in self.stage[gid])
            if self.stage_batched:
                convs = [
                    module.kv_cache[0]
                    for module in self.gdn_modules
                    if self.gid_of_layer[module.prefix] == gid
                ]
                stager = self._stagers.get(gid)
                if stager is None or not stager.matches(convs):
                    if torch.cuda.is_current_stream_capturing():
                        raise RuntimeError(
                            "Uno: batched conv stager must be built before graph "
                            "capture"
                        )
                    stager = self._stagers[gid] = BatchedConvStager(convs, dim_first)
                stager(
                    src_block,
                    dst_block,
                    src_offset,
                    self.state_width - 1,
                    self.conv_history,
                )
                continue
            stage_conv_windows(
                # Resolved on every call, never cached: vLLM builds a temporary
                # KV cache for memory profiling and replaces it afterwards.
                [
                    module.kv_cache[0]
                    for module in self.gdn_modules
                    if self.gid_of_layer[module.prefix] == gid
                ],
                src_block,
                dst_block,
                src_offset,
                self.state_width - 1,
                self.conv_history,
                dim_first,
            )

    def _prepare_state_tables(
        self,
        input_batch: InputBatch,
        active: torch.Tensor,
        num_sampled: torch.Tensor | None = None,
    ) -> None:
        num_reqs = input_batch.num_reqs
        if self.fast_tables and num_sampled is not None:
            # one kernel per group instead of ~20 eager ones (state_tables_fast.py)
            for gid in self.mamba_gids:
                fill_draft_state_table(
                    self.block_tables.input_block_tables[gid],
                    input_batch.idx_mapping,
                    self.model_state.num_accepted_tokens_gpu,
                    num_sampled,
                    num_reqs,
                    self.state_tables[gid],
                    self.stage[gid],
                    self.state_width,
                )
            return
        accepted = self.model_state.num_accepted_tokens_gpu[input_batch.idx_mapping]
        for gid in self.mamba_gids:
            real = self.block_tables.input_block_tables[gid][:num_reqs]
            table, src_block, dst_block, src_offset = build_draft_state_table(
                real, accepted, active, self.state_width
            )
            self.state_tables[gid].zero_()
            self.state_tables[gid][:num_reqs] = table
            for buffer, value in zip(
                self.stage[gid], (src_block, dst_block, src_offset)
            ):
                buffer.zero_()
                buffer[:num_reqs] = value

    # ---- attention metadata ----
    def _refresh_gdn_buffers(self, num_reqs: int) -> None:
        """VLLM_UNO_FAST_META: the per-round part of the GDN builders' full-graph
        buffers for the draft."""
        if getattr(self, "_draft_qsl", None) is None:
            self._draft_qsl = (
                torch.arange(
                    self.max_num_reqs + 1, dtype=torch.int32, device=self.device
                )
                * self.block
            )
        for gid in self.mamba_gids:
            for group in self.attn_groups[gid]:
                b = group.get_metadata_builder(0)
                width = b.num_spec + 1
                b.spec_state_indices_tensor[:num_reqs].copy_(
                    self.state_tables[gid][:num_reqs, :width], non_blocking=True
                )
                b.num_accepted_tokens[:num_reqs].fill_(self.state_width)
                b.spec_query_start_loc[: num_reqs + 1].copy_(
                    self._draft_qsl[: num_reqs + 1], non_blocking=True
                )

    # ---- the fused proposer prep (prep_kernels.py) ----
    def _fused_prep_builders(self) -> list | None:
        """The GDN groups' (gid, metadata builder) when this round's prep runs as one
        launch, else None."""
        if self._fused_prep is None:
            self._fused_prep = bool(
                self.fast_rows
                and self.fast_tables
                and len(self.attn_gids) == 1
                and len(self.mamba_gids) > 0
            )
            _log_prep(
                "fused proposer prep "
                f"{'active' if self._fused_prep else 'off: eager prep'}"
            )
            if self._fused_prep:
                _log_prep("noise mode: pos")
        if not self._fused_prep:
            return None
        builders = []
        for gid in self.mamba_gids:
            groups = self.attn_groups[gid]
            if len(groups) != 1:
                return self._eager_prep_round(
                    f"GDN group {gid} has {len(groups)} attention groups"
                )
            b = groups[0].get_metadata_builder(0)
            if (
                b.num_spec + 1 > self.state_width
                or b.spec_state_indices_tensor.stride(1) != 1
            ):
                return self._eager_prep_round(
                    f"GDN group {gid}'s builder takes {b.num_spec + 1} state columns "
                    f"(draft: {self.state_width})"
                )
            builders.append((gid, b))
        return builders

    def _eager_prep_round(self, why: str) -> None:
        """A round the fused prep cannot take runs the eager prep. Said once, so a check
        can see it."""
        if not self._eager_prep_said:
            self._eager_prep_said = True
            _log_prep(f"eager prep for a round: {why}")
        return None

    def _prep_pointer_table(self, builders: list) -> torch.Tensor:
        """Per GDN group, the device pointers and strides uno_prep reads; rebuilt when
        one of them moves."""
        rows, key = [], []
        for gid, b in builders:
            real = self.block_tables.input_block_tables[gid]
            table = self.state_tables[gid]
            src, dst, off = self.stage[gid]
            row = [
                real.data_ptr(),
                real.stride(0),
                table.data_ptr(),
                table.stride(0),
                src.data_ptr(),
                dst.data_ptr(),
                off.data_ptr(),
                b.spec_state_indices_tensor.data_ptr(),
                b.spec_state_indices_tensor.stride(0),
                b.num_accepted_tokens.data_ptr(),
                b.spec_query_start_loc.data_ptr(),
            ]
            rows.append(row)
            key += row + [table.shape[0]]
        key = tuple(key)
        if self._prep_pointer_key != key:
            self._prep_pointer_key = key
            self._prep_pointers = torch.tensor(
                rows, dtype=torch.int64, device=self.device
            )
            _log_prep(f"pointer table built for {len(rows)} GDN groups")
        return self._prep_pointers

    def _run_fused_prep(
        self,
        input_batch,
        num_sampled,
        num_rejected,
        num_reqs,
        num_tokens,
        refresh,
        builders,
    ):
        """One launch for the round's seed rows, M-RoPE positions, draft state tables
        and (refresh) GDN builder buffers. Returns the seed positions."""
        has_mrope = self.positions_nd is not None
        return uno_prep(
            target_positions=input_batch.positions,
            query_start_loc=input_batch.query_start_loc,
            num_rejected=num_rejected[:num_reqs],
            slots=self.block_tables.slot_mappings[self.attn_gids[0]],
            input_ids=self.input_buffers.input_ids,
            block=self.block,
            max_model_len=self.max_model_len,
            pad_slot_id=PAD_SLOT_ID,
            vocab_size=self.vocab_size,
            rng_seed=NOISE_SEED,
            num_reqs=num_reqs,
            positions_nd=self.positions_nd if has_mrope else None,
            positions=self.input_buffers.positions,
            delta=self.rope_state.prefill_delta.gpu if has_mrope else None,
            idx_mapping=input_batch.idx_mapping if has_mrope else None,
            num_tokens=num_tokens,
            gtab=self._prep_pointer_table(builders),
            ngroups=len(builders),
            model_idx_mapping=input_batch.idx_mapping,
            num_accepted=self.model_state.num_accepted_tokens_gpu,
            num_sampled=num_sampled,
            table_rows=self.state_tables[builders[0][0]].shape[0],
            refresh=refresh,
            width=self.state_width,
            builder_width=builders[0][1].num_spec + 1,
        )

    def _build_draft_attn_metadata(
        self,
        num_reqs: int,
        batch_desc: BatchExecutionDescriptor,
        seq_lens_cpu_upper_bound: torch.Tensor,
        skip_gids: set[int] = frozenset(),
    ) -> dict[str, Any]:
        block = self.block
        num_reqs_padded = batch_desc.num_reqs or num_reqs
        num_tokens = (
            batch_desc.num_tokens
            if batch_desc.cg_mode == CUDAGraphMode.FULL
            else num_reqs * block
        )
        query_start_loc_cpu = torch.empty(num_reqs_padded + 1, dtype=torch.int32)
        query_start_loc_cpu[: num_reqs + 1] = (
            torch.arange(num_reqs + 1, dtype=torch.int32) * block
        )
        query_start_loc_cpu[num_reqs:] = num_reqs * block
        seq_lens_upper = torch.zeros(num_reqs_padded, dtype=torch.int32)
        torch.add(
            seq_lens_cpu_upper_bound[:num_reqs], block, out=seq_lens_upper[:num_reqs]
        )
        seq_lens_upper[:num_reqs].clamp_(max=self.max_model_len)

        # GDN groups get the draft tables; attention groups keep the real ones.
        block_tables = [
            self.state_tables.get(gid, table)[:num_reqs_padded]
            for gid, table in enumerate(self.block_tables.input_block_tables)
        ]
        # Mark every real row as a speculative decode of `block` rows that
        # starts from the last state column. Padded rows stay non-speculative
        # and zero-length, which the GDN builder ignores.
        num_draft_tokens_cpu = torch.full((num_reqs_padded,), -1, dtype=torch.int32)
        num_draft_tokens_cpu[:num_reqs] = block - 1
        # Every row starts from the last state column: one constant device tensor, made
        # once (every consumer only reads it; the GDN builders copy out of it) instead
        # of a torch.full per round.
        if (
            self._draft_num_accepted is None
            or self._draft_num_accepted.shape[0] < num_reqs_padded
        ):
            self._draft_num_accepted = torch.full(
                (max(num_reqs_padded, self.max_num_reqs),),
                self.state_width,
                dtype=torch.int32,
                device=self.device,
            )
        hybrid_metadata = MambaHybridAttnMetadata(
            is_prefilling=torch.zeros(num_reqs_padded, dtype=torch.bool),
            num_accepted_tokens=self._draft_num_accepted[:num_reqs_padded],
            num_decode_draft_tokens_cpu=num_draft_tokens_cpu,
        )
        return build_attn_metadata(
            attn_groups=[
                [] if gid in skip_gids else g for gid, g in enumerate(self.attn_groups)
            ],
            num_reqs=num_reqs_padded,
            num_tokens=num_tokens,
            query_start_loc_gpu=self.input_buffers.query_start_loc[
                : num_reqs_padded + 1
            ],
            query_start_loc_cpu=query_start_loc_cpu,
            max_query_len=block,
            seq_lens=self.input_buffers.seq_lens[:num_reqs_padded],
            max_seq_len=self.max_model_len,
            block_tables=block_tables,
            slot_mappings=self.block_tables.slot_mappings[:, :num_tokens],
            kv_cache_config=self.kv_cache_config,
            seq_lens_cpu_upper_bound=seq_lens_upper,
            model_specific_attn_metadata=hybrid_metadata,
            causal=True,
        )

    # ---- the draft forward (this is what the CUDA graph captures) ----
    @torch.inference_mode()
    def _generate_draft(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    ) -> None:
        self._stage_conv_windows(num_reqs)
        input_ids = self.input_buffers.input_ids[:num_tokens_padded]
        positions = (
            self.positions_nd[:, :num_tokens_padded]
            if self.positions_nd is not None
            else self.input_buffers.positions[:num_tokens_padded]
        )
        # The decoder's own layer loop, run directly: its compiled forward
        # is traced for the runner's argument pattern.
        # The GDN layers run their draft-only kernels inside draft_forward()
        # (gdn_draft.py).
        with (
            set_forward_context(
                attn_metadata,
                self.vllm_config,
                num_tokens=num_tokens_padded,
                cudagraph_runtime_mode=cudagraph_runtime_mode,
                num_tokens_across_dp=num_tokens_across_dp,
                slot_mapping=slot_mappings,
                batch_descriptor=BatchDescriptor(num_tokens=num_tokens_padded),
            ),
            self.lora.active(),
            nullcontext() if self.draft_norms is None else self.draft_norms.active(),
            gdn_draft.draft_forward(),
        ):
            hidden_states = self.decoder.embed_input_ids(input_ids)
            residual = None
            for index, layer in enumerate(self.decoder.layers):
                if index in self.draft_skip:
                    continue
                if index in self.draft_bridges:
                    hidden_states, residual = self.draft_bridges[index].enter(
                        layer, hidden_states, residual
                    )
                hidden_states, residual = layer(
                    positions=positions,
                    hidden_states=hidden_states,
                    residual=residual,
                )
            hidden_states, _ = self.decoder.norm(hidden_states, residual)
        self.lora.check_all_fired(self.draft_skip)

        num_sample = num_reqs * self.block
        draft_tokens = self.sample_draft(
            hidden_states[self.sample_indices[:num_sample]],
            # sample_pos is the predicted token's position; a draw is keyed by
            # the position before it.
            self.sample_pos[:num_sample] - 1,
            self.sample_idx_mapping[:num_sample],
            self.temperature,
            self.seeds,
            self.sample_col[:num_sample],
            self.draft_logits,
        )
        self.draft_tokens[:num_reqs, : self.block] = draft_tokens.view(
            num_reqs, self.block
        )

    def sample_draft(
        self,
        hidden_states,
        sample_src_positions,
        idx_mapping,
        temperature,
        seeds,
        draft_step,
        draft_logits,
    ):
        if self._draft_lm_head is None or draft_logits is not None:
            tree_verify.no_draft_leaves(
                "the draft has no LM head of its own, or samples from logits"
            )
            return super().sample_draft(
                hidden_states,
                sample_src_positions,
                idx_mapping,
                temperature,
                seeds,
                draft_step,
                draft_logits,
            )
        logits = self._draft_lm_head(hidden_states)[:, : self.vocab_size]
        sampled = logits.argmax(dim=-1)
        self._maybe_predict_acceptance(logits, idx_mapping, draft_step)
        # the sibling leaves of the next verify, inside the draft graph
        tree_verify.draft_leaves(self, logits, sampled)
        return sampled

    # ---- the round ----
    def propose(
        self,
        input_batch: InputBatch,
        *args,
        dummy_run: bool = False,
        is_profile: bool = False,
        **kwargs,
    ) -> torch.Tensor:
        """With a speculation table, the round's shape is set first (outside inference
        mode, like the capture)."""
        table = self.spec_table
        if table is None:
            return self._propose_drafts(
                input_batch, *args, dummy_run=dummy_run, is_profile=is_profile, **kwargs
            )
        real = not (dummy_run or is_profile)
        if real and table.next is not None:
            _, b, L = table.next
            if L and not tree_verify.leaves_exact(input_batch):
                # a request is not greedy: the leaves would be inexact (tree_verify.py),
                # the round is a chain round
                L = tree_verify.draft_without_leaves()
            self._set_round_shape(b, L)
            table.count_propose(b, L)
        drafts = self._propose_drafts(
            input_batch, *args, dummy_run=dummy_run, is_profile=is_profile, **kwargs
        )
        if real:
            table.proposed = (
                self.block,
                self._round_shape[1] if self._round_shape else table.l_max,
            )
            table.log_progress()
        return drafts

    @torch.inference_mode()
    def _propose_drafts(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        slot_mappings: dict[str, torch.Tensor],
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        dp_sync: DPSyncState | None = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        is_profile: bool = False,
    ) -> torch.Tensor:
        num_reqs = input_batch.num_reqs
        block = self.block
        if dummy_run or is_profile:
            self.draft_tokens[:num_reqs, :block].zero_()
            return self.draft_tokens[:num_reqs]
        builders = self._fused_prep_builders()  # None: the eager prep

        # Inputs for [seed, placeholder x (K-1)] per request: ids, positions,
        # sequence lengths, K/V slots in the request's own pages, and the
        # sampling indices. Every row predicts the next token
        # (sample_from_anchor), which is Uno's layout.
        for gid in self.attn_gids:
            prepare_dflash_inputs(
                input_buffers=self.input_buffers,
                query_slot_mapping=self.block_tables.slot_mappings[gid],
                context_positions=self._context_positions,
                context_slot_mapping=self._context_slots,
                sample_indices=self.sample_indices,
                sample_pos=self.sample_pos,
                sample_idx_mapping=self.sample_idx_mapping,
                temperature=self.temperature,
                seeds=self.seeds,
                input_batch=input_batch,
                num_sampled=num_sampled,
                num_rejected=num_rejected,
                last_sampled=last_sampled,
                next_prefill_tokens=next_prefill_tokens,
                input_temperature=temperature,
                input_seeds=seeds,
                block_table=self.block_tables.input_block_tables[gid],
                block_size=self.block_tables.kernel_block_sizes[gid],
                cp_rank=self.block_tables.cp_rank,
                cp_size=self.block_tables.cp_size,
                cp_interleave=self.block_tables.cp_interleave,
                parallel_drafting_token_id=0,
                num_query_per_req=block,
                num_speculative_steps=block,
                max_num_reqs=self.max_num_reqs,
                max_num_tokens=self.max_num_tokens,
                max_model_len=self.max_model_len,
                sample_from_anchor=True,
            )
        if builders is not None:
            # The CPU-only graph dispatch first, then one launch for the seed rows, the
            # M-RoPE positions, the draft state tables and the GDN builders' refresh
            # (prep_kernels.py): bitwise the eager ops below.
            batch_desc, batch_sync = dispatch_cg_and_sync_dp(
                self.query_cudagraph_manager,
                num_reqs,
                num_reqs * block,
                uniform_token_count=block,
                dp_size=self.dp_size,
                dp_rank=self.dp_rank,
                need_eager=is_profile,
                dp_sync=None,
            )
            num_tokens_padded = batch_desc.num_tokens
            key = (num_reqs, batch_desc.num_tokens, batch_desc.num_reqs)
            refresh = bool(
                self.fast_meta
                and batch_desc.cg_mode == CUDAGraphMode.FULL
                and self._meta_key == key
                and batch_desc.num_reqs in (None, num_reqs)
            )
            seed_pos = self._run_fused_prep(
                input_batch,
                num_sampled,
                num_rejected,
                num_reqs,
                num_tokens_padded,
                refresh,
                builders,
            )
        else:
            # Rows at or past the context limit must not write K/V: the kernel
            # would wrap them onto committed slots of the request's last block.
            if self.fast_rows and len(self.attn_gids) == 1:
                # seed positions, context-limit slot padding and the noise ids in one
                # kernel (state_tables_fast.py)
                seed_pos = draft_rows(
                    input_batch.positions,
                    input_batch.query_start_loc,
                    num_rejected[:num_reqs],
                    self.block_tables.slot_mappings[self.attn_gids[0]],
                    self.input_buffers.input_ids,
                    block,
                    self.max_model_len,
                    PAD_SLOT_ID,
                    self.vocab_size,
                    NOISE_SEED,
                )
            else:
                seed_pos = draft_seed_positions(
                    input_batch.positions,
                    input_batch.query_start_loc,
                    num_rejected[:num_reqs],
                )
                for gid in self.attn_gids:
                    pad_slots_past_limit(
                        self.block_tables.slot_mappings[gid],
                        seed_pos,
                        block,
                        self.max_model_len,
                        PAD_SLOT_ID,
                    )
                # The placeholders become uniform noise ids, as in training.
                noise = torch.randint(
                    0,
                    self.vocab_size,
                    (num_reqs, block - 1),
                    generator=self.noise_generator,
                    device=self.device,
                    dtype=torch.int32,
                )
                self.input_buffers.input_ids[: num_reqs * block].view(num_reqs, block)[
                    :, 1:
                ] = noise

            # A request that sampled nothing this step is still prefilling: its
            # rows run, but against null state blocks.
            active = None if self.fast_tables else num_sampled[:num_reqs] > 0
            self._prepare_state_tables(input_batch, active, num_sampled)

            batch_desc, batch_sync = dispatch_cg_and_sync_dp(
                self.query_cudagraph_manager,
                num_reqs,
                num_reqs * block,
                uniform_token_count=block,
                dp_size=self.dp_size,
                dp_rank=self.dp_rank,
                need_eager=is_profile,
                dp_sync=None,
            )
            num_tokens_padded = batch_desc.num_tokens
            if self.positions_nd is not None:
                write_mrope_positions(
                    self.positions_nd[:, :num_tokens_padded],
                    self.input_buffers.positions[:num_tokens_padded],
                    self.rope_state.prefill_delta.gpu[
                        input_batch.idx_mapping.to(torch.int64)
                    ],
                    block,
                )
            key = (num_reqs, batch_desc.num_tokens, batch_desc.num_reqs)
            refresh = bool(
                self.fast_meta
                and batch_desc.cg_mode == CUDAGraphMode.FULL
                and self._meta_key == key
                and batch_desc.num_reqs in (None, num_reqs)
            )
            if refresh:
                self._refresh_gdn_buffers(num_reqs)
        if refresh:
            draft_attn_metadata = self._build_draft_attn_metadata(
                num_reqs,
                batch_desc,
                input_batch.seq_lens_cpu_upper_bound,
                skip_gids=set(self.mamba_gids),
            )
        else:
            draft_attn_metadata = self._build_draft_attn_metadata(
                num_reqs, batch_desc, input_batch.seq_lens_cpu_upper_bound
            )
            self._meta_key = key if batch_desc.cg_mode == CUDAGraphMode.FULL else None
        draft_slot_mappings = build_slot_mappings_by_layer(
            self.block_tables.slot_mappings[:, :num_tokens_padded], self.kv_cache_config
        )

        if batch_desc.cg_mode == CUDAGraphMode.FULL:
            assert self.query_cudagraph_manager is not None
            self.query_cudagraph_manager.run_fullgraph(batch_desc)
        else:
            self._generate_draft(
                num_reqs,
                num_tokens_padded,
                draft_attn_metadata,
                draft_slot_mappings,
                num_tokens_across_dp=(
                    batch_sync.num_tokens_across_dp if batch_sync is not None else None
                ),
                cudagraph_runtime_mode=batch_desc.cg_mode,
            )

        tree_verify.store_draft_leaves(input_batch)
        return self.draft_tokens[:num_reqs]
