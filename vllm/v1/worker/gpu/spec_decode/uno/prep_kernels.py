# SPDX-License-Identifier: Apache-2.0
"""The Uno proposer's per-round preparation in one Triton launch (speculator.py,
UnoSpeculator._run_fused_prep).

Before each draft forward the proposer writes the seed rows (seed positions, slot
padding past the context limit, the noise ids of the placeholder rows), the M-RoPE
positions, the draft state tables of every GDN group and, on repeated full-graph rounds,
the GDN metadata builders' buffers. Done eagerly that is about 18 small ops; uno_prep
does it in one launch. It only moves integers, so its outputs are bitwise those of the
eager ops. Every runtime integer is excluded from specialisation, so a new batch size or
noise seed triggers no new compile.
"""

import torch

from vllm.triton_utils import tl, triton

# Per GDN group, one row of int64 in the pointer table (built once, on the device):
#   0 real (int32 block table)   1 real.stride(0)   2 table (int32)   3 table.stride(0)
#   4 src (int64)   5 dst (int64)
#   6 off (int64)   7 builder spec_state_indices (int32)   8 its stride(0)   9 builder
#   num_accepted (int32) 10 builder spec_query_start_loc (int32)
GT = 11


@triton.jit(
    do_not_specialize=[
        "max_model_len",
        "pad_slot_id",
        "vocab_size",
        "rng_seed",
        "num_reqs",
        "pnd_stride",
        "num_tokens",
        "n_delta",
        "table_rows",
        "refresh",
    ]
)
def _uno_prep_kernel(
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
    num_reqs,
    pnd_ptr,
    pnd_stride,
    pos_ptr,
    delta_ptr,
    idxmap_ptr,
    num_tokens,
    n_delta,
    gtab_ptr,
    idx_mapping_ptr,
    num_accepted_ptr,
    num_sampled_ptr,
    table_rows,
    refresh,
    BLOCK: tl.constexpr,
    BP2: tl.constexpr,
    WIDTH: tl.constexpr,
    WP2: tl.constexpr,
    BW: tl.constexpr,
    ND: tl.constexpr,
    TT: tl.constexpr,
    HAS_MROPE: tl.constexpr,
):
    r = tl.program_id(0)
    role = tl.program_id(1)
    if role == 0:
        # = state_tables_fast._draft_rows_kernel, program r (noise ids keyed by the
        # request's position)
        if r < num_reqs:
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
            offs = (seed * BLOCK + j).to(tl.int32)
            noise = (tl.randint(rng_seed, offs) >> 1).to(tl.int32) % vocab_size
            tl.store(ids_ptr + rows, noise.to(tl.int64), mask=in_block & (j >= 1))
    elif role == 1:
        # = state_tables.write_mrope_positions: out[:, :T] = positions; out[:, :n*BLOCK]
        # += delta[idx[t // BLOCK]]
        if HAS_MROPE:
            t = r * TT + tl.arange(0, TT)
            m = t < num_tokens
            p = tl.load(pos_ptr + t, mask=m, other=0).to(tl.int64)
            dm = m & (t < n_delta * BLOCK)
            req = tl.load(idxmap_ptr + t // BLOCK, mask=dm, other=0).to(tl.int64)
            d = tl.load(delta_ptr + req, mask=dm, other=0).to(tl.int64)
            v = p + d
            for dd in tl.static_range(ND):
                tl.store(pnd_ptr + dd * pnd_stride + t, v, mask=m)
    else:
        # = state_tables_fast._draft_state_table_kernel for GDN group role - 2, row r;
        # then (refresh) the speculator's _refresh_gdn_buffers for that group's builder
        if r < table_rows:
            base = gtab_ptr + (role - 2) * 11
            real_ptr = tl.load(base + 0).to(tl.pointer_type(tl.int32))
            real_stride = tl.load(base + 1)
            table_ptr = tl.load(base + 2).to(tl.pointer_type(tl.int32))
            table_stride = tl.load(base + 3)
            src_ptr = tl.load(base + 4).to(tl.pointer_type(tl.int64))
            dst_ptr = tl.load(base + 5).to(tl.pointer_type(tl.int64))
            off_ptr = tl.load(base + 6).to(tl.pointer_type(tl.int64))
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
            else:
                req = tl.load(idx_mapping_ptr + r).to(tl.int64)
                accepted = tl.load(num_accepted_ptr + req).to(tl.int64)
                active = tl.load(num_sampled_ptr + r) > 0
                committed_col = tl.minimum(tl.maximum(accepted - 1, 0), WIDTH - 1)
                row = real_ptr + r.to(tl.int64) * real_stride
                # 2 GDN state pages per request: committed = column 0, scratch = column
                # 1; the conv history is read from column 0 at offset accepted - 1 (off
                # below)
                committed = tl.load(row).to(tl.int64)
                scratch = tl.load(row + 1).to(tl.int64)
                vals = tl.where(
                    cols == 0, scratch, tl.where(cols == WIDTH - 1, committed, 0)
                )
                vals = tl.where(active, vals, 0)
                tl.store(
                    table_ptr + r * table_stride + cols, vals.to(tl.int32), mask=colmask
                )
                tl.store(src_ptr + r, tl.where(active, committed, 0))
                tl.store(dst_ptr + r, tl.where(active, scratch, 0))
                tl.store(off_ptr + r, tl.where(active, committed_col, 0))
                if refresh != 0:
                    ssi_ptr = tl.load(base + 7).to(tl.pointer_type(tl.int32))
                    ssi_stride = tl.load(base + 8)
                    tl.store(
                        ssi_ptr + r * ssi_stride + cols,
                        vals.to(tl.int32),
                        mask=cols < BW,
                    )
                    na_ptr = tl.load(base + 9).to(tl.pointer_type(tl.int32))
                    tl.store(na_ptr + r, (r * 0 + WIDTH).to(tl.int32))
            if refresh != 0:
                q_ptr = tl.load(base + 10).to(tl.pointer_type(tl.int32))
                if r <= num_reqs:
                    tl.store(q_ptr + r, (r * BLOCK).to(tl.int32))
                if r == 0:
                    tl.store(q_ptr + num_reqs, (num_reqs * BLOCK).to(tl.int32))


def uno_prep(
    *,
    target_positions,
    query_start_loc,
    num_rejected,
    slots,
    input_ids,
    block,
    max_model_len,
    pad_slot_id,
    vocab_size,
    rng_seed,
    num_reqs,
    positions_nd,
    positions,
    delta,
    idx_mapping,
    num_tokens,
    gtab,
    ngroups,
    model_idx_mapping,
    num_accepted,
    num_sampled,
    table_rows,
    refresh,
    width,
    builder_width,
):
    """One launch: draft_rows (returns seed_pos), write_mrope_positions (if positions_nd
    is not None), and per GDN group fill_draft_state_table (+ the builder refresh when
    `refresh`)."""
    seed_pos = torch.empty(num_reqs, dtype=torch.int64, device=num_rejected.device)
    TT = 128
    has_mrope = positions_nd is not None
    rows = max(num_reqs, table_rows, triton.cdiv(num_tokens, TT) if has_mrope else 1, 1)
    if has_mrope:
        pnd, pnd_stride, nd = (
            positions_nd,
            positions_nd.stride(0),
            positions_nd.shape[0],
        )
    else:
        pnd, pnd_stride, nd = seed_pos, 0, 1
        positions, delta, idx_mapping = seed_pos, seed_pos, seed_pos
    _uno_prep_kernel[(rows, 2 + ngroups)](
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
        num_reqs,
        pnd,
        pnd_stride,
        positions,
        delta,
        idx_mapping,
        num_tokens if has_mrope else 0,
        idx_mapping.shape[0] if has_mrope else 0,
        gtab,
        model_idx_mapping,
        num_accepted,
        num_sampled,
        table_rows,
        1 if refresh else 0,
        BLOCK=block,
        BP2=triton.next_power_of_2(block),
        WIDTH=width,
        WP2=triton.next_power_of_2(width),
        BW=builder_width,
        ND=nd,
        TT=TT,
        HAS_MROPE=has_mrope,
    )
    return seed_pos
