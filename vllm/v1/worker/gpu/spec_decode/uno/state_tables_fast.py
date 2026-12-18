# SPDX-License-Identifier: Apache-2.0
"""One Triton kernel per GDN group for the draft state table and conv staging buffers
(VLLM_UNO_FAST_TABLES=1), for the two GDN state pages per request of state_tables.py
(committed = column 0, scratch = column 1).

Same result as state_tables.build_draft_state_table followed by the speculator's
zero-and-copy into its persistent buffers, which is ~20 small eager kernels per group,
each waiting on Python. The kernel also takes the accepted counts and the active mask
straight from the model state and the sampler output.
"""

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _draft_state_table_kernel(
    real_ptr,
    real_stride,
    idx_mapping_ptr,
    num_accepted_ptr,
    num_sampled_ptr,
    num_reqs,
    table_ptr,
    table_stride,
    src_ptr,
    dst_ptr,
    off_ptr,
    WIDTH: tl.constexpr,
    WP2: tl.constexpr,
):
    r = tl.program_id(0)
    cols = tl.arange(0, WP2)
    colmask = cols < WIDTH
    if r >= num_reqs:
        tl.store(
            table_ptr + r * table_stride + cols,
            tl.zeros([WP2], dtype=tl.int32),
            mask=colmask,
        )
        tl.store(src_ptr + r, 0)
        tl.store(dst_ptr + r, 0)
        tl.store(off_ptr + r, 0)
        return
    req = tl.load(idx_mapping_ptr + r).to(tl.int64)
    accepted = tl.load(num_accepted_ptr + req).to(tl.int64)
    active = tl.load(num_sampled_ptr + r) > 0
    committed_col = tl.minimum(
        tl.maximum(accepted - 1, 0), WIDTH - 1
    )  # the conv window's offset in column 0
    row = real_ptr + r.to(tl.int64) * real_stride
    committed = tl.load(row).to(tl.int64)
    scratch = tl.load(row + 1).to(tl.int64)
    vals = tl.where(cols == 0, scratch, tl.where(cols == WIDTH - 1, committed, 0))
    vals = tl.where(active, vals, 0)
    tl.store(table_ptr + r * table_stride + cols, vals.to(tl.int32), mask=colmask)
    tl.store(src_ptr + r, tl.where(active, committed, 0))
    tl.store(dst_ptr + r, tl.where(active, scratch, 0))
    tl.store(off_ptr + r, tl.where(active, committed_col, 0))


def fill_draft_state_table(
    real: torch.Tensor,
    idx_mapping: torch.Tensor,
    num_accepted: torch.Tensor,
    num_sampled: torch.Tensor,
    num_reqs: int,
    table: torch.Tensor,
    stage: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    width: int,
) -> None:
    """Rows < num_reqs from the request's real block table, the rest zero; writes table
    and stage in place."""
    if width < 3:
        raise ValueError(
            "Uno needs a scratch state block besides block 0 and the committed block."
        )
    src, dst, off = stage
    _draft_state_table_kernel[(table.shape[0],)](
        real,
        real.stride(0),
        idx_mapping,
        num_accepted,
        num_sampled,
        num_reqs,
        table,
        table.stride(0),
        src,
        dst,
        off,
        WIDTH=width,
        WP2=triton.next_power_of_2(width),
    )


@triton.jit
def _draft_rows_kernel(
    target_pos_ptr,
    qsl_ptr,
    num_rejected_ptr,
    seed_pos_ptr,
    slots_ptr,
    ids_ptr,
    max_model_len,
    pad_slot_id,
    vocab_size,
    rng_seed,
    BLOCK: tl.constexpr,
    BP2: tl.constexpr,
):
    r = tl.program_id(0)
    last_valid = (
        tl.load(qsl_ptr + r + 1).to(tl.int64)
        - tl.load(num_rejected_ptr + r).to(tl.int64)
        - 1
    )
    seed = tl.load(target_pos_ptr + last_valid).to(tl.int64) + 1
    tl.store(seed_pos_ptr + r, seed)
    j = tl.arange(0, BP2)
    rows = r * BLOCK + j
    in_block = j < BLOCK
    tl.store(
        slots_ptr + rows,
        tl.zeros([BP2], dtype=tl.int64) + pad_slot_id,
        mask=in_block & (seed + j >= max_model_len),
    )
    # Philox counter = the request's own position (seed * BLOCK + j), not the batch row
    # or the round
    offs = (seed * BLOCK + j).to(tl.int32)
    noise = (tl.randint(rng_seed, offs) >> 1).to(
        tl.int32
    ) % vocab_size  # 31 random bits, then [0, vocab)
    tl.store(ids_ptr + rows, noise.to(tl.int64), mask=in_block & (j >= 1))


def draft_rows(
    target_positions: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_rejected: torch.Tensor,
    slots: torch.Tensor,
    input_ids: torch.Tensor,
    block: int,
    max_model_len: int,
    pad_slot_id: int,
    vocab_size: int,
    rng_seed: int,
) -> torch.Tensor:
    """draft_seed_positions + pad_slots_past_limit (every attention group's slots) + the
    uniform noise ids of the placeholder rows, in one kernel per call. Returns the seed
    positions (int64 [num_reqs]).

    The noise id of placeholder row j of a request is keyed by its position:
    Philox(rng_seed, seed_pos * block + j). The noise is still uniform and independent
    across the rows and rounds of a request (its seed positions strictly increase), but
    it depends on the request's own trajectory only, so outputs repeat run to run. Keyed
    by the batch row and a count of rounds instead, any change in that count (e.g. an
    extra, discarded async-scheduling step) shifts every later round's noise and with it
    the drafts and round boundaries, which the tree verify is not invariant to."""
    num_reqs = num_rejected.shape[0]
    seed_pos = torch.empty(num_reqs, dtype=torch.int64, device=num_rejected.device)
    _draft_rows_kernel[(num_reqs,)](
        target_positions,
        query_start_loc,
        num_rejected,
        seed_pos,
        slots,
        input_ids,
        max_model_len,
        pad_slot_id,
        vocab_size,
        rng_seed,
        BLOCK=block,
        BP2=triton.next_power_of_2(block),
    )
    return seed_pos
