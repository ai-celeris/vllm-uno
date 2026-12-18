# SPDX-License-Identifier: Apache-2.0
"""State-slot tables for the Uno draft forward on a hybrid (GDN) target.

A request owns two state blocks per GDN group (MambaSpec num_speculative_blocks
= 1, tree_verify.py): the committed state in block-table column 0 and a
scratch block in column 1. The table is still `width = 1 + num_speculative_tokens`
wide; columns 2..K hold the null block 0. After a verify step that accepted `a`
rows, the verify's commit has written the recurrent state into column 0, and
the committed convolution window is in column 0 at token offset `a - 1`.

The draft forward runs the same kernels as verify, with a table that makes the
committed state read-only:

    column 0          the scratch block: the convolution kernel reads and rewrites it
    columns 1..K-1    null: the recurrent kernel skips writes to block 0
    column K          the committed block

and with `num_accepted_tokens = width` for every request, so the recurrent
kernel reads its starting state from column K. The draft has K rows, so it
writes columns 0..K-1 only and never the committed block.
"""

import torch
import triton
import triton.language as tl


def build_draft_state_table(
    real_table: torch.Tensor,
    num_accepted: torch.Tensor,
    active: torch.Tensor,
    width: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(table, conv_src_block, conv_dst_block, conv_src_offset)`.

    Before the draft forward, the caller copies the convolution history
    `conv_src_block[conv_src_offset : conv_src_offset + kernel - 1]` into
    `conv_dst_block[width - 1 : width - 1 + kernel - 1]`.
    Inactive rows get null blocks everywhere.
    """
    if width < 3:
        raise ValueError(
            "Uno needs a scratch state block besides block 0 and the committed "
            "block: num_speculative_tokens >= 2."
        )
    num_reqs = real_table.shape[0]
    committed = real_table[:, 0].to(torch.int64)
    scratch = real_table[:, 1].to(torch.int64)
    committed_col = (num_accepted.to(torch.int64) - 1).clamp(0, width - 1)

    table = torch.zeros(num_reqs, width, dtype=torch.int32, device=real_table.device)
    table[:, 0] = scratch.to(torch.int32)
    table[:, width - 1] = committed.to(torch.int32)
    table[~active] = 0

    zero = torch.zeros_like(committed)
    return (
        table,
        torch.where(active, committed, zero),
        torch.where(active, scratch, zero),
        torch.where(active, committed_col, zero),
    )


def stage_conv_windows(
    conv_states: list[torch.Tensor],
    src_block: torch.Tensor,
    dst_block: torch.Tensor,
    src_offset: torch.Tensor,
    dst_offset: int,
    history: int,
    dim_first: bool,
) -> None:
    """Copy each request's committed convolution history into its scratch block.

    `conv_states` holds one tensor per GDN layer, `[blocks, dim, state_len]` when
    `dim_first`, else `[blocks, state_len, dim]`. Entries
    `[src_offset, src_offset + history)` of `src_block` go to entries
    `[dst_offset, dst_offset + history)` of `dst_block`, which is where the
    convolution kernel reads when `num_accepted_tokens = dst_offset + 1`.
    """
    steps = torch.arange(history, device=src_block.device)
    src_tokens = src_offset[:, None] + steps[None, :]
    dst_tokens = (dst_offset + steps)[None, :]
    for conv in conv_states:
        if dim_first:
            conv[dst_block[:, None], :, dst_tokens] = conv[
                src_block[:, None], :, src_tokens
            ]
        else:
            conv[dst_block[:, None], dst_tokens] = conv[src_block[:, None], src_tokens]


def draft_seed_positions(
    target_positions: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_rejected: torch.Tensor,
) -> torch.Tensor:
    """Position of each request's seed row: one past its last accepted target row.

    Not clamped to the context limit, unlike the positions the input kernel
    writes for the draft block.
    """
    num_reqs = num_rejected.shape[0]
    last_valid = (
        query_start_loc[1 : num_reqs + 1].to(torch.int64)
        - num_rejected.to(torch.int64)
        - 1
    )
    return target_positions[last_valid].to(torch.int64) + 1


def pad_slots_past_limit(
    slots: torch.Tensor,
    seed_pos: torch.Tensor,
    block: int,
    max_model_len: int,
    pad_slot_id: int,
) -> None:
    """Stop draft rows at or past the context limit from writing K/V.

    The input kernel clamps such a row's block column to the last one but
    keeps its in-block offset, so when the block table has no spare column the
    row would land on an early slot of the request's own last block, which
    holds committed K/V.
    """
    num_reqs = seed_pos.shape[0]
    steps = torch.arange(block, device=seed_pos.device)
    positions = seed_pos[:, None] + steps[None, :]
    slots[: num_reqs * block].view(num_reqs, block)[positions >= max_model_len] = (
        pad_slot_id
    )


def write_mrope_positions(
    out: torch.Tensor,
    positions: torch.Tensor,
    delta: torch.Tensor,
    block: int,
) -> None:
    """Fill `[num_dims, T]` M-RoPE positions for the draft block.

    After its prompt, a request's position on every axis is its token index
    plus a per-request offset, which is non-zero once the prompt held an image
    or a video. `positions` holds `block` rows per request, padding after.
    """
    num_tokens = positions.shape[0]
    out[:, :num_tokens] = positions
    out[:, : delta.shape[0] * block] += delta.to(out.dtype).repeat_interleave(block)


# ---- VLLM_UNO_STAGE_BATCHED: one kernel stages every GDN layer's convolution history


@triton.jit
def _stage_conv_windows_kernel(
    ptr_table,
    src_block,
    dst_block,
    src_offset,
    dst_offset,
    stride_block,
    stride_dim,
    stride_tok,
    DIM: tl.constexpr,
    HISTORY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    layer = tl.program_id(0)
    request = tl.program_id(1)
    piece = tl.program_id(2)
    base = tl.load(ptr_table + layer).to(tl.pointer_type(tl.bfloat16))
    sb = tl.load(src_block + request)
    db = tl.load(dst_block + request)
    so = tl.load(src_offset + request)
    dims = piece * BLOCK + tl.arange(0, BLOCK)
    mask = dims < DIM
    # Source (committed) and destination (scratch) are different blocks for every live
    # request; an inactive request maps both to the null block, whose contents nobody
    # reads.
    for step in tl.static_range(HISTORY):
        value = tl.load(
            base + sb * stride_block + dims * stride_dim + (so + step) * stride_tok,
            mask=mask,
        )
        tl.store(
            base
            + db * stride_block
            + dims * stride_dim
            + (dst_offset + step) * stride_tok,
            value,
            mask=mask,
        )


class BatchedConvStager:
    """stage_conv_windows for all layers of one group in a single launch. The layers'
    conv states must share shape, strides and dtype (bf16); their base pointers go in a
    device table built outside graph capture."""

    def __init__(self, conv_states: list[torch.Tensor], dim_first: bool):
        first = conv_states[0]
        if first.dtype != torch.bfloat16 or any(
            c.shape != first.shape
            or c.stride() != first.stride()
            or c.dtype != first.dtype
            for c in conv_states
        ):
            raise ValueError("batched conv staging needs identical bf16 conv states")
        self.ptrs = tuple(c.data_ptr() for c in conv_states)
        self.table = torch.tensor(self.ptrs, dtype=torch.int64, device=first.device)
        if dim_first:  # [blocks, dim, state_len]
            self.strides = (first.stride(0), first.stride(1), first.stride(2))
            self.dim = first.shape[1]
        else:  # [blocks, state_len, dim]
            self.strides = (first.stride(0), first.stride(2), first.stride(1))
            self.dim = first.shape[2]
        self.layers = len(conv_states)

    def matches(self, conv_states: list[torch.Tensor]) -> bool:
        return tuple(c.data_ptr() for c in conv_states) == self.ptrs

    def __call__(
        self, src_block, dst_block, src_offset, dst_offset: int, history: int
    ) -> None:
        num_reqs = src_block.shape[0]
        if num_reqs == 0:
            return
        block = 1024
        grid = (self.layers, num_reqs, triton.cdiv(self.dim, block))
        _stage_conv_windows_kernel[grid](
            self.table,
            src_block,
            dst_block,
            src_offset,
            dst_offset,
            self.strides[0],
            self.strides[1],
            self.strides[2],
            DIM=self.dim,
            HISTORY=history,
            BLOCK=block,
        )
