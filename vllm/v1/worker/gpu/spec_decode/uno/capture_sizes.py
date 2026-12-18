# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Transcribed from vLLM v0.30.0: VllmConfig._set_cudagraph_sizes (vllm/config/vllm.py)
# and CudaGraphManager._init_candidates (vllm/v1/worker/gpu/cudagraph_utils.py).
"""vLLM's default CUDA-graph sizes, recomputed for a fixed decode query length (no vllm
import).

A Uno engine with a speculation table (spec_table.py) verifies K + 1 tokens per request
and drafts b per request, with K and b changing with the number of requests. For each
shape it captures exactly the FULL uniform-decode graphs that an engine fixed at that
shape would capture, so a round runs the same graph as in that engine.

`default_capture_sizes` transcribes `VllmConfig._set_cudagraph_sizes`
(vllm/config/vllm.py) for the default case: no user capture sizes, no user maximum,
performance_mode "balanced", no sequence parallelism, one decode tier (no dynamic
speculative decoding). `uniform_descs` transcribes the separate-decode-routine branch of
`CudaGraphManager._init_candidates` for one decode query length.
"""


def round_up(x: int, m: int) -> int:
    return ((x + m - 1) // m) * m


def request_counts(max_reqs: int, default_max_graph_size: int = 512) -> list[int]:
    max_reqs = min(max_reqs, default_max_graph_size)
    counts = [n for n in (1, 2, 4) if n <= max_reqs]
    counts += list(range(8, min(max_reqs + 1, 256), 8))
    counts += list(range(256, max_reqs + 1, 16))
    return sorted(set(counts + [max_reqs]))


def default_capture_sizes(
    max_num_seqs: int,
    decode_query_len: int,
    max_num_batched_tokens: int = 8192,
    default_max_graph_size: int = 512,
    decode_tiers=None,
) -> list[int]:
    """The engine's cudagraph_capture_sizes (ascending); the last one is its
    max_cudagraph_capture_size. decode_tiers: [(query_len, tier_max_reqs)] (dynamic SD);
    default one tier (decode_query_len, max_num_seqs)."""
    max_cg = min(max_num_seqs * decode_query_len * 2, default_max_graph_size)
    uniform: list[int] = []
    if decode_query_len > 1:
        tiers = decode_tiers or [(decode_query_len, max_num_seqs)]
        uniform = sorted(
            {
                n * q
                for q, tmax in tiers
                for n in request_counts(tmax, default_max_graph_size)
                if n * q <= max_cg
            }
        )
    max_num_tokens = max_num_batched_tokens
    max_cg = min(max_num_tokens, max_cg)
    assert max_cg >= 1
    sizes = [i for i in (1, 2, 4) if i <= max_cg]
    if max_cg >= 8:
        sizes += list(range(8, min(max_cg + 1, 256), 8))
    if max_cg >= 256:
        sizes += list(range(256, max_cg + 1, 16))
    if max_num_tokens <= max_cg and max_num_tokens not in sizes:
        sizes.append(max_num_tokens)
    sizes += [s for s in uniform if s <= max_num_tokens]
    return sorted(set(sizes))


def uniform_descs(
    capture_sizes: list[int],
    q: int,
    max_num_reqs: int,
    manager_decode_query_len: int,
    max_cg_capture_size: int,
) -> list[tuple[int, int]]:
    """(num_tokens, num_reqs) of the FULL uniform-decode graphs a manager with
    decode_query_len `manager_decode_query_len` captures for query length q (no dynamic
    SD: q == manager_decode_query_len), in the order _init_candidates appends them
    (capture sizes ascending), without duplicates."""
    max_decode_tokens = max_num_reqs * manager_decode_query_len
    out: list[tuple[int, int]] = []
    for s in sorted(capture_sizes):
        rounded = round_up(s, q)
        reqs = rounded // q
        if (
            rounded > max_decode_tokens
            or rounded > max_cg_capture_size
            or reqs > max_num_reqs
        ):
            continue
        if (rounded, reqs) not in out:
            out.append((rounded, reqs))
    return out


def fixed_engine_descs(
    max_num_seqs: int,
    q: int,
    manager_decode_query_len: int,
    engine_decode_query_len: int,
    max_num_batched_tokens: int = 8192,
    default_max_graph_size: int = 512,
) -> list[tuple[int, int]]:
    """The uniform-decode graphs of a fixed-shape engine whose uniform decode query
    length is engine_decode_query_len (Uno: 1 + spec tokens), for a manager with
    decode_query_len manager_decode_query_len at query length q (target verify: q =
    manager = engine = K + 1; Uno draft: q = manager = b, engine = b + 1)."""
    sizes = default_capture_sizes(
        max_num_seqs,
        engine_decode_query_len,
        max_num_batched_tokens,
        default_max_graph_size,
    )
    return uniform_descs(sizes, q, max_num_seqs, manager_decode_query_len, sizes[-1])


def first_cover(descs: list[tuple[int, int]], n: int) -> int | None:
    """The request count of the smallest graph that serves n requests (dispatch's
    choice), or None."""
    fits = [r for t, r in descs if r >= n]
    return min(fits) if fits else None


def prune(descs: list[tuple[int, int]], n_hi: int) -> list[tuple[int, int]]:
    """Only the graphs a batch of at most n_hi requests can be dispatched to (what
    dispatch picks is unchanged)."""
    cover = first_cover(descs, n_hi)
    lim = cover if cover is not None else max((r for _, r in descs), default=0)
    return [(t, r) for t, r in descs if r <= lim]
