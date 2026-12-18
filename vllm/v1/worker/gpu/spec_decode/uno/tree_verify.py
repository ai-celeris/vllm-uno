# SPDX-License-Identifier: Apache-2.0
"""The Uno verify: sibling leaves on the draft chain, and GDN states verified without
per-token snapshots.

Sibling leaves. A verify round checks the n x W chain rows the scheduler placed (W = K +
1: the seed token and K drafts per request) and appends n x L leaf rows as a tail (rows
N .. N + nL, N = nW). Leaf j of a request is the draft's best token other than its draft
d_{j+1} at draft row j, a sibling of chain row j + 1 (position P + j + 1). When the
target rejects d_{j+1} and samples that leaf, the leaf row's output gives one more token
(tree_accept). L is at most envs.tree_max_leaves() (8, the buffers' size) and is set per
round with the speculation shape (set_verify_shape, set_draft_leaves); L = 0 is a chain
round.

Leaves and sampling. tree_accept emits the leaf row's argmax of the raw logits, which is
the token vLLM's sampler gives only to a greedy request with no logits processing and no
logprobs. A round has leaves only when every request of its batch is such a request
(leaves_exact): otherwise the draft computes none (UnoSpeculator.propose, L = 0) and the
round is a chain round, sampled by vLLM's rejection sampler alone. A round whose forward
computed leaves for a batch that is not all greedy (no speculation table, where every
round has leaves) is sampled the same way: the leaf rows are ignored.

Two GDN state pages. A request holds two state pages per GDN group, the committed one
(block-table column 0) and the draft's scratch (column 1), instead of 1 + K. The
target's spec-decode GDN steps read the committed page and write no per-token state;
they leave replay records, and after sampling uno_sf_verify::tree_commit_sf replays the
accepted rows (and a leaf hit) into the committed page, in place. The block table stays
1 + K wide (columns 2..K hold the null block 0), so the GDN metadata builders and the
graph shapes are those of 1 + K pages.

Where it runs (each hook is a no-op unless the speculative method is "uno"):
  speculator.py           allocate (load_model), draft_leaves (sample_draft, inside the
                          draft graph), store_draft_leaves (propose), check_state_pages
                          (set_attn)
  model_runner.py         begin_execute (execute_model: the speculation table's shapes,
                          spec_table.py), begin_step and prepare_round (prepare_inputs),
                          after_graph_replay (FULL-graph replay), sample_tree_round and
                          commit_states (sample)
  qwen3_5.py              verify_forward: in a tree round, widens ids, embeddings and
                          positions to N + nL rows on the same persistent buffers
                          (uno_tree::tree_prep), runs the model and keeps the leaf rows'
                          hidden states
  qwen_gdn_linear_attn.py gdn_verify (tree rounds: uno_tree::conv_tree2 +
                          uno_sf_verify::gdn_tree7_sf; chain rounds:
                          causal_conv1d_update + gdn_tree7_sf without leaves),
                          gdn_verify_mixed (the spec rows of a mixed prefill + spec
                          batch), state_pages_spec (the 2-page MambaSpec),
                          check_draft_only
  flash_attn.py           attention: in a tree round, one FlashAttention call over the
                          prefix for chain and leaf rows (FA3 scheduler metadata once
                          per forward), then uno_tree::tree_attn_local for the keys of
                          the round itself
  kv_cache_interface.py   MambaSpec.max_num_blocks_per_req keeps the 1 + K block-table
                          width of the 2-page spec
Kernel libraries: uno_tree and uno_sf_verify (whose chain kernel per request count
follows VLLM_UNO_CHAIN_RULE, envs.py).
"""

import atexit
import dataclasses
import sys

import torch

from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
from vllm.v1.worker.gpu.spec_decode.uno import envs, gdn_draft, spec_table
from vllm.v1.worker.gpu.spec_decode.uno.kernel_libs import kernel_path

# Record rows per request of the state-free kernels (their kMaxMtpTokens), whatever this
# round's W is.
REC_W = 17
# Column chunks of uno_tree::row_argmax_excl's partial maxima.
AM_CHUNKS = 64
# Chunks per GDN block: uno_tree::tree_commit2 (conv window and K/V of a leaf hit),
# uno_sf_verify::tree_commit_sf (state).
COMMIT_CPB = 4
STATE_COMMIT_CPB = 2
# The state commit checks on the GPU that the rows with replay records are exactly the
# batch's spec-decode rows every ROWCHECK-th time.
ROWCHECK = 64
# State commits are logged at 1, 10, 100 and every LOG_EVERY.
LOG_EVERY = 500


def log(msg):
    print(f"[uno-verify] {msg}", file=sys.stderr, flush=True)


class _State:
    def __init__(self):
        self.ready = False  # allocate() ran
        self.spec = None  # the UnoSpeculator
        self.L = 0  # the most leaves (buffer size)
        self.K = self.W = None  # this round's verify: drafts and chain rows per request
        self.Kmax = self.Wmax = (
            # the engine's: --spec-tokens and 1 + it (the GDN builders' state-index
            # width)
            None
        )
        self.Lv = 0  # this round's verify leaves (0: a chain round)
        self.Ld = 0  # the leaves the next draft computes
        self.base = None  # the L-max allocation of the leaf buffers
        self.views = {}  # L -> the leaf buffers seen with L leaves
        self.leaf_src_by = {}  # (W, L) -> chain row of each leaf
        self.in_verify = (
            0  # n while a verify forward with leaves runs (eager or capture)
        )
        self.round_n = 0  # n of the tree round being sampled (prepare_round)
        self.forward_n = (
            0  # n whose forward computed leaves (eager, or the replayed graph)
        )
        self.graph_tokens = set()  # (N, W, L) of the FULL graphs captured with leaves
        # (N, W, L) -> the captured graph's hidden states, all N + nL rows
        self.h_cap = {}
        self.h_full = None  # this round's hidden states, all N + nL rows
        self.fa_meta = None  # FA3 scheduler metadata of the current verify forward
        self.logits_rows_ok = (
            None  # the verify's logits_indices are rows 0..N-1 (checked once)
        )
        self.gdn_index = {}  # GDN layer prefix -> ordinal
        self.attn_index = {}  # attention layer name -> ordinal
        self.gdn_tensors = {}  # ordinal -> (state pool, conv state view)
        self.attn_tensors = {}  # ordinal -> (key cache view, value cache view)
        self.tables = None  # tree_commit2's pointer tables
        self.tables_key = None
        self.state_tables = (
            None  # tree_commit_sf's (state pointer table, page stride, key)
        )
        self.paths = {}  # verify path -> GDN calls (layer 0)
        # a step came through prepare_inputs (not only dummy or profiling runs)
        self.step_real = False
        self.commits = 0
        self.rowchecks = 0
        self.shown = set()
        self.sampler = (
            None  # the model runner's sampler and rejection sampler (sample_tree_round)
        )
        self.rejection_sampler = None
        self.leaf_rounds = 0  # rounds sampled with leaves (tree_accept)
        # drafts of a shape with leaves made without them: a request was not greedy
        self.leafless_drafts = 0
        # rounds whose forward computed leaves, sampled without them for the same reason
        self.leafless_rounds = 0

    def once(self, key, msg):
        if key not in self.shown:
            self.shown.add(key)
            log(msg)


T = _State()


def ready() -> bool:
    return T.ready


# ------------------------------------------------ allocation (UnoSpeculator.load_model)
def allocate(spec, target_model):
    """Load the kernel libraries, allocate the persistent buffers for spec.max_num_reqs
    requests and hook the target model and its attention layers. Runs before any graph
    capture. Returns this module: the model runner's hooks."""
    from vllm.config import get_layers_from_vllm_config
    from vllm.model_executor.layers.attention.attention import Attention
    from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl

    this = sys.modules[__name__]
    envs.export_kernel_defaults()
    torch.ops.load_library(kernel_path("uno_tree"))
    torch.ops.load_library(kernel_path("uno_sf_verify"))
    L = envs.tree_max_leaves()
    dev = spec.device
    R = spec.max_num_reqs
    T.spec = spec
    T.L = L
    T.K, T.W = spec.block, spec.block + 1
    T.Kmax, T.Wmax = T.K, T.W
    T.Lv = T.Ld = L
    if T.W > REC_W:
        raise ValueError(
            f"Uno: the verify takes at most {REC_W - 1} spec tokens, got {T.K}"
        )
    nl = R * L
    cfg = spec.vllm_config.model_config.hf_text_config
    gdn = spec.gdn_modules
    m0 = gdn[0]
    T.H = m0.num_k_heads // m0.tp_size
    T.HV = m0.num_v_heads // m0.tp_size
    T.dim = (m0.key_dim * 2 + m0.value_dim) // m0.tp_size
    T.gdn_index = {m.prefix: i for i, m in enumerate(gdn)}
    layers = get_layers_from_vllm_config(spec.vllm_config, Attention)
    names = sorted(
        layers,
        key=lambda s: [
            int(t) if t.isdigit() else t for t in s.replace(".", " ").split()
        ],
    )
    T.attn_index = {nm: i for i, nm in enumerate(names)}
    T.Hk = cfg.num_key_value_heads
    T.Hq = cfg.num_attention_heads
    T.D = cfg.head_dim
    nG, nA = len(gdn), len(names)
    i64, i32, bf, f32 = torch.int64, torch.int32, torch.bfloat16, torch.float32
    # leaves: the draft's (per batch row), the store (per request state), this round's
    # (per verify row)
    T.leaf_draft = torch.zeros(R, L, dtype=i64, device=dev)
    T.leaf_store = torch.zeros(R + 1, L, dtype=i64, device=dev)
    T.leaf_in = torch.zeros(nl, dtype=i64, device=dev)
    T.leaf_arg = torch.zeros(
        nl, dtype=i64, device=dev
    )  # the target's best token at each leaf row
    T.leaf_full = torch.zeros(R * spec.block, dtype=i64, device=dev)
    T.am_partial = torch.zeros(R * spec.block * AM_CHUNKS, dtype=i64, device=dev)
    T.leaf_src = torch.tensor(
        [r * T.W + j + 1 for r in range(R) for j in range(L)], dtype=i64, device=dev
    )
    T.kv_slots = torch.full((nl,), -1, dtype=i64, device=dev)
    # what a leaf hit commits: its conv input, GDN step inputs and K/V per layer
    T.save_x = torch.zeros(nG, nl, T.dim, dtype=bf, device=dev)
    T.save_k = torch.zeros(nG, nl, T.H, 128, dtype=f32, device=dev)
    T.save_v = torch.zeros(nG, nl, T.HV, 128, dtype=bf, device=dev)
    T.save_gb = torch.zeros(nG, nl, T.HV, 2, dtype=f32, device=dev)
    T.save_slots = torch.zeros(nG, R, L + 2, dtype=i32, device=dev)
    T.save_kv = torch.zeros(nA, nl, 2, T.Hk, T.D, dtype=bf, device=dev)
    T.hit = torch.full((R,), -1, dtype=i32, device=dev)
    T.stats = torch.zeros(1 + 2 * L, dtype=i64, device=dev)
    T.empty_bf16 = torch.zeros(0, dtype=bf, device=dev)
    T.empty_i64 = torch.zeros(0, dtype=i64, device=dev)
    # replay records of the state-free GDN verify (per layer, R requests x REC_W rows)
    # and the commit's slot rows
    T.rec_k = torch.zeros(nG, R * REC_W, T.H, 128, dtype=f32, device=dev)
    T.rec_delta = torch.zeros(nG, R * REC_W, T.HV, 128, dtype=f32, device=dev)
    T.rec_dec = torch.zeros(nG, R * REC_W, T.HV, dtype=f32, device=dev)
    T.sf_slots = torch.zeros(nG, R, REC_W + 2, dtype=i32, device=dev)
    T.sf_R = R
    T.nohit = torch.full(
        (R,), -1, dtype=i32, device=dev
    )  # hit of the rounds without leaves
    T.row_idx = torch.arange(R, dtype=i32, device=dev)
    mb = (
        sum(
            t.numel() * t.element_size()
            for t in (T.rec_k, T.rec_delta, T.rec_dec, T.sf_slots)
        )
        / 2**20
    )
    log(
        f"state-free GDN verify: replay records {mb:.0f} MiB for R={R}, state commit "
        f"{STATE_COMMIT_CPB} chunks per "
        f"block"
    )
    T.base = dict(
        save_x=T.save_x,
        save_k=T.save_k,
        save_v=T.save_v,
        save_gb=T.save_gb,
        save_slots=T.save_slots,
        save_kv=T.save_kv,
        stats=T.stats,
        leaf_draft=T.leaf_draft,
        leaf_src=T.leaf_src,
        R=R,
        nG=nG,
        nA=nA,
    )
    T.views[L] = {k: v for k, v in T.base.items() if k not in ("R", "nG", "nA")}
    T.leaf_src_by[(T.W, L)] = T.leaf_src
    for name in names:
        impl = layers[name].impl
        if not isinstance(impl, FlashAttentionImpl):
            raise ValueError(
                f"Uno's tree verify needs the FlashAttention backend; {name} has "
                f"{type(impl).__name__}"
            )
        impl.uno_verify = this
    target_model.uno_verify = this
    T.ready = True
    if L > T.K:  # never more leaves than drafts
        set_verify_shape(T.K, T.K)
        set_draft_leaves(T.K)
    log(
        f"tree verify: up to {L} sibling leaves, K={T.K}, R={R}: {nG} GDN layers "
        f"(H={T.H}, HV={T.HV}, dim={T.dim}), "
        f"{nA} attention layers (Hq={T.Hq}, Hk={T.Hk}, D={T.D}); leaf commit "
        f"{COMMIT_CPB} chunks per block"
    )
    atexit.register(_at_exit)
    return this


def _at_exit():
    if T.commits:
        log(f"at exit: {T.commits} state commits, row checks passed {T.rowchecks}")
    log(
        f"leaf rounds at exit: {T.leaf_rounds} sampled with sibling leaves; "
        f"{T.leafless_drafts} drafts and "
        f"{T.leafless_rounds} rounds without them for requests that are not greedy"
    )


# ---------------------------------------------------- the round's shape (spec_table.py)
def _leaf_views(Lr):
    """The leaf buffers the kernels index with their L argument, seen with L = Lr:
    contiguous prefixes of the L-max allocation (layer stride R * Lr rows, save_slots
    rows Lr + 2). Lr = L max, and Lr = 0 (nothing reads them): the allocation itself."""
    v = T.views.get(Lr)
    if v is not None:
        return v
    if Lr == 0:
        v = dict(T.views[T.L])
        v["stats"] = torch.zeros(1, dtype=torch.int64, device=T.hit.device)
        T.views[0] = v
        return v
    b = T.base
    R, nG, nA = b["R"], b["nG"], b["nA"]
    assert 0 < Lr <= T.L, f"Uno: {Lr} leaves, outside 1..{T.L}"

    def flat(t, shape):
        n = 1
        for d in shape:
            n *= d
        return t.reshape(-1)[:n].view(shape)

    nl = R * Lr
    v = dict(
        save_x=flat(b["save_x"], (nG, nl, T.dim)),
        save_k=flat(b["save_k"], (nG, nl, T.H, 128)),
        save_v=flat(b["save_v"], (nG, nl, T.HV, 128)),
        save_gb=flat(b["save_gb"], (nG, nl, T.HV, 2)),
        save_slots=flat(b["save_slots"], (nG, R, Lr + 2)),
        save_kv=flat(b["save_kv"], (nA, nl, 2, T.Hk, T.D)),
        stats=torch.zeros(1 + 2 * Lr, dtype=torch.int64, device=T.hit.device),
        leaf_draft=flat(b["leaf_draft"], (R, Lr)),
    )
    T.views[Lr] = v
    return v


def _leaf_src_for(W, Lr):
    key = (W, Lr)
    t = T.leaf_src_by.get(key)
    if t is None:
        R = T.base["R"]
        t = torch.tensor(
            [r * W + j + 1 for r in range(R) for j in range(Lr)] or [0],
            dtype=torch.int64,
            device=T.hit.device,
        )
        T.leaf_src_by[key] = t
    return t


def set_verify_shape(K, Lv):
    """This round's verify: K drafts per request (W = K + 1 chain rows) and Lv leaves
    (0: a chain round)."""
    if not T.ready:
        return
    K = T.Kmax if K is None else int(K)
    Lv = int(Lv)
    if not (1 <= K <= T.Kmax and 0 <= Lv <= min(T.L, K)):
        raise RuntimeError(
            f"Uno: verify shape K={K} L={Lv} outside K 1..{T.Kmax}, L 0..min({T.L}, K)"
        )
    if (K, Lv) == (T.K, T.Lv):
        return
    v = _leaf_views(Lv)
    T.K, T.W, T.Lv = K, K + 1, Lv
    for k in (
        "save_x",
        "save_k",
        "save_v",
        "save_gb",
        "save_slots",
        "save_kv",
        "stats",
    ):
        setattr(T, k, v[k])
    T.leaf_src = _leaf_src_for(T.W, Lv) if Lv else T.base["leaf_src"]


def set_draft_leaves(Ld):
    """The leaves the next draft forward computes (its round's L)."""
    if not T.ready:
        return
    Ld = int(Ld)
    if not 0 <= Ld <= T.L:
        raise RuntimeError(f"Uno: draft leaves {Ld} outside 0..{T.L}")
    if Ld == T.Ld:
        return
    T.Ld = Ld
    T.leaf_draft = _leaf_views(Ld)["leaf_draft"]


# ------------------------------------------------------------------ sampling
def leaves_exact(input_batch) -> bool:
    """Whether the leaf rows give every request of the batch the token vLLM's sampler
    would: each request decodes greedily (temperature 0) with no logits processing
    (penalties, logit bias, min_tokens, allowed_token_ids, bad words, thinking budget,
    min_p, top_k, top_p) and no logprobs (top-k or of given token ids), through vLLM's
    own Sampler (no watermark, no trace replay) and a rejection sampler without
    synthetic acceptance. CPU only."""
    from vllm.v1.worker.gpu.sample.sampler import Sampler

    s, rs = T.sampler, T.rejection_sampler
    n = input_batch.num_reqs
    if (
        n <= 0
        or type(s) is not Sampler
        or rs is None
        or s.trace_replay_state is not None
        or getattr(rs, "synthetic_conditional_rates", None) is not None
    ):
        return False
    idx = input_batch.idx_mapping_np[:n]
    st = s.sampling_states
    return bool(
        (st.temperature.np[idx] == 0.0).all()
        and not s.needs_logits_processing[idx].any()
        and s.get_logprobs_dims(idx) is None
    )


def draft_without_leaves() -> int:
    """UnoSpeculator.propose: the round's shape has leaves but a request of the batch is
    not greedy. Returns the round's leaves, 0."""
    T.leafless_drafts += 1
    T.once(
        "leafless",
        "a request is not greedy: rounds run without sibling leaves while it is in the "
        "batch",
    )
    return 0


# ------------------------------------------------------------------ speculator
def no_draft_leaves(why):
    """The draft's sample step that writes no leaves: said once, so a check can see
    it."""
    T.once(
        "no_leaves", f"sample_draft: no sibling leaves ({why}); the leaves stay zero"
    )


def draft_leaves(spec, logits, sampled):
    """UnoSpeculator.sample_draft, inside the draft forward: the leaves of the first Ld
    draft rows of each request (the best token other than the drafted one, lowest index
    on ties) into the leaf buffer."""
    if not T.ready:
        no_draft_leaves("the tree verify is not allocated")
        return
    L = T.Ld
    if L == 0:  # a chain round next
        return
    nreq = logits.shape[0] // spec.block
    if nreq == 1 or spec.block == L:
        # only the rows that carry leaves, straight into the leaf buffer
        rows = nreq * L
        out = T.leaf_draft[0] if nreq == 1 else T.leaf_draft[:nreq].view(-1)
        torch.ops.uno_tree.row_argmax_excl(
            logits[:rows], sampled[:rows], out, T.am_partial[: rows * AM_CHUNKS]
        )
    else:
        rows = nreq * spec.block
        torch.ops.uno_tree.row_argmax_excl(
            logits, sampled, T.leaf_full[:rows], T.am_partial[: rows * AM_CHUNKS]
        )
        T.leaf_draft[:nreq].copy_(T.leaf_full[:rows].view(nreq, spec.block)[:, :L])


def store_draft_leaves(input_batch):
    """UnoSpeculator.propose, after a real draft: its leaves into the per-request store
    (eager)."""
    L = T.Ld
    if not T.ready or L == 0:
        return
    n = input_batch.num_reqs
    idx = input_batch.idx_mapping[:n].long()
    if L == T.L:
        T.leaf_store.index_copy_(0, idx, T.leaf_draft[:n])
    else:  # the first L columns: the verify reads [:, :Lv] with Lv = this L
        T.leaf_store.narrow(1, 0, L).index_copy_(0, idx, T.leaf_draft[:n])


def check_state_pages(spec):
    """UnoSpeculator.set_attn: every GDN group's KV spec has 2 pages per request and its
    block table is 1 + K wide (columns 2..K the null block). Raises otherwise: the
    draft's 2-page tables on another layout would corrupt state."""
    for gid in spec.mamba_gids:
        ks = spec.kv_cache_config.kv_cache_groups[gid].kv_cache_spec
        ks = getattr(ks, "first_spec", ks)
        width = spec.block_tables.input_block_tables[gid].shape[1]
        if (
            getattr(ks, "num_speculative_blocks", None) != 1
            or width != spec.state_width
        ):
            raise RuntimeError(
                f"Uno: GDN group {gid} has num_speculative_blocks "
                f"{getattr(ks, 'num_speculative_blocks', None)} and block-table width "
                f"{width} "
                f"(need 1 and {spec.state_width})"
            )
    log(
        f"draft state layout ok: GDN groups {list(spec.mamba_gids)} at 2 pages per "
        "request, block-table width "
        f"{spec.state_width}"
    )


# ------------------------------------------------------------------ model runner
def begin_execute(scheduler_output):
    """GPUModelRunner.execute_model, first, for a step with tokens: this step's verify
    shape and the next draft's, from the speculation table (spec_table.py; nothing
    without one)."""
    spec_table.begin_execute(scheduler_output)


def begin_step():
    """GPUModelRunner.prepare_inputs, first: only this step's verify may leave replay
    records for this step's commit (a dummy or profiling forward is never sampled and
    must not leave any). The whole row is cleared, so the row check can tell which rows
    a verify kernel processed (column 1 is the table width)."""
    if T.ready:
        T.sf_slots.zero_()
        T.step_real = True


def prepare_round(ib):
    """GPUModelRunner.prepare_inputs, last: a pure spec-decode batch of n x W rows with
    leaves this round is a tree round; gather its requests' leaves (eager)."""
    L = T.Lv
    T.forward_n = 0
    T.round_n = 0
    if not T.ready:
        return
    n = ib.num_reqs
    if (
        L > 0
        and n > 0
        and not ib.has_prefill
        and ib.num_draft_tokens == T.K * n
        and ib.num_tokens == T.W * n
    ):
        idx = ib.idx_mapping[:n].long()
        if L == T.L:
            T.leaf_in[: n * L].copy_(T.leaf_store.index_select(0, idx).view(-1))
        else:  # the round's leaves are the first L columns
            T.leaf_in[: n * L].copy_(
                T.leaf_store.index_select(0, idx)[:, :L].reshape(-1)
            )
        T.round_n = n


def after_graph_replay(desc):
    """GPUModelRunner.execute_model, after a FULL-graph replay: if the graph was
    captured with this round's leaves, its hidden states (all N + nL rows) are this
    round's."""
    key = (desc.num_tokens, T.W, T.Lv)
    if key in T.graph_tokens:
        T.forward_n = desc.num_reqs or 0
        T.h_full = T.h_cap.get(key)


def sample_tree_round(runner, hidden_states, input_batch, grammar_output):
    """GPUModelRunner.sample, first: a tree round's sampling. One LM-head GEMM over
    chain and leaf rows, vLLM's rejection sampler on the chain, uno_tree::tree_accept
    (one more token when the target's token at the first rejected row is that row's
    leaf), then the commits. Returns sample()'s outputs, or None for any other round and
    for a batch whose requests are not all greedy (leaves_exact): vLLM then samples the
    chain rows alone."""
    T.sampler, T.rejection_sampler = runner.sampler, runner.rejection_sampler
    n = T.round_n
    if (
        not n
        or T.forward_n != n
        or grammar_output is not None
        or runner.batch_sharder is not None
        or input_batch.num_reqs != n
        or runner.rejection_sampler is None
    ):
        if n and T.forward_n != n:
            T.once(
                f"noleaf{n}",
                f"tree round without leaves in the forward: n={n} "
                f"(forward_n={T.forward_n})",
            )
        return None
    if not leaves_exact(input_batch):
        T.leafless_rounds += 1
        T.once(
            "leafless_round",
            "a request is not greedy: a round with sibling leaves is sampled without "
            "them",
        )
        return None
    L = T.Lv
    nl = n * L
    nc = input_batch.logits_indices.shape[0]
    if (
        T.logits_rows_ok is None
    ):  # once: the verify's logits rows are exactly rows 0..N-1 (one host sync)
        li = input_batch.logits_indices
        T.logits_rows_ok = bool(
            nc == n * T.W
            and torch.equal(
                li.to(torch.int64),
                torch.arange(nc, device=li.device, dtype=torch.int64),
            )
        )
        log(f"verify logits_indices == arange({nc}): {T.logits_rows_ok}")
    if T.logits_rows_ok:
        logits_all = runner.model.compute_logits(T.h_full[: nc + nl])
    else:
        hs = hidden_states[input_batch.logits_indices]
        logits_all = runner.model.compute_logits(
            torch.cat([hs, T.h_full[n * T.W : n * T.W + nl]], 0)
        )
    logits = logits_all[:nc]
    torch.ops.uno_tree.row_argmax_excl(
        logits_all[nc:], None, T.leaf_arg[:nl], T.am_partial[: nl * AM_CHUNKS]
    )
    so = runner.rejection_sampler(logits, input_batch, runner.speculator.draft_logits)
    sampled, ns, nr = so.sampled_token_ids, so.num_sampled, so.num_rejected
    T.once(
        "dtypes",
        f"sample: sampled {tuple(sampled.shape)} {sampled.dtype}, num_sampled "
        f"{ns.dtype}, "
        f"num_rejected {nr.dtype}, logits {tuple(logits_all.shape)} {logits_all.dtype}",
    )
    torch.ops.uno_tree.tree_accept(
        sampled, ns, nr, T.leaf_in[:nl], T.leaf_arg[:nl], T.hit[:n], T.stats, L, T.K
    )
    T.leaf_rounds += 1
    _commit_leaf_hits(n)
    k = _spec_rows(input_batch)
    if T.step_real and k != n:
        raise RuntimeError(
            f"Uno: a tree round of {n} requests with {k} spec-decode rows"
        )
    _commit_states(input_batch.num_reqs, ns, T.hit[:n], k)
    return so, ns, nr


def commit_states(input_batch, num_sampled):
    """GPUModelRunner.sample, after any round sample_tree_round did not take (chain
    rounds, mixed prefill + spec batches): replay-commit what this step's verify
    recorded; no leaf hit is possible here."""
    if T.ready:
        _commit_states(input_batch.num_reqs, num_sampled, None, _spec_rows(input_batch))


def _commit_leaf_hits(n):
    """uno_tree::tree_commit2: for a leaf hit, the conv window and the K/V slot of chain
    row j + 1 become the leaf's (pointer tables over every GDN and attention layer,
    built once and rebuilt when the caches move)."""
    nG, nA = len(T.gdn_index), len(T.attn_index)
    if len(T.gdn_tensors) != nG or len(T.attn_tensors) != nA:
        T.once(
            "commit_missing",
            f"commit skipped: tensors registered gdn {len(T.gdn_tensors)}/{nG}, "
            f"attn {len(T.attn_tensors)}/{nA}",
        )
        return
    key = (T.gdn_tensors[0][0].data_ptr(), T.attn_tensors[0][0].data_ptr())
    if T.tables is None or T.tables_key != key:
        dev = T.hit.device
        st = [T.gdn_tensors[i][0] for i in range(nG)]
        cv = [T.gdn_tensors[i][1] for i in range(nG)]
        kc = [T.attn_tensors[i][0] for i in range(nA)]
        vc = [T.attn_tensors[i][1] for i in range(nA)]
        for lst in (st, cv, kc, vc):
            assert all(t.stride() == lst[0].stride() for t in lst), (
                "per-layer strides differ"
            )
        assert all(a.stride() == b.stride() for a, b in zip(kc, vc))
        ptr = lambda ts: torch.tensor(
            [t.data_ptr() for t in ts], dtype=torch.int64, device=dev
        )  # noqa: E731
        block_size = kc[0].shape[1]
        ints = [
            st[0].stride(0),
            cv[0].stride(0),
            cv[0].stride(1),
            cv[0].stride(2),
            T.dim,
            kc[0].stride(0),
            kc[0].stride(1),
            kc[0].stride(2),
            block_size,
            T.Hk,
            T.D,
            T.H,
            T.HV,
            0,
            T.L,
            T.hit.shape[0],
        ]
        T.tables = (ptr(st), ptr(cv), ptr(kc), ptr(vc), ints)
        T.tables_key = key
        log(
            f"commit tables: state stride {st[0].stride()}, conv view "
            f"{tuple(cv[0].shape)} {cv[0].stride()}, "
            f"kv view {tuple(kc[0].shape)} {kc[0].stride()}, block_size {block_size}"
        )
    sp, cp, kp, vp, ints = T.tables
    ints = list(ints)
    ints[13] = n
    ints[14] = T.Lv  # this round's leaves (the save buffers are viewed with the same L)
    # mode 7: the commit recomputes the leaf's GDN delta as gdn_tree7_sf does
    torch.ops.uno_tree.tree_commit2(
        T.hit[:n],
        sp,
        T.save_slots,
        T.save_k,
        T.save_v,
        T.save_gb,
        None,
        cp,
        T.save_x,
        kp,
        vp,
        T.kv_slots,
        T.save_kv,
        ints + [7, COMMIT_CPB],
    )


def _state_table():
    """The GDN state pools of every layer, in gdn_index order (the records' layer
    order), from the speculator's GDN modules; rebuilt when vLLM replaces the KV cache
    (memory profiling)."""
    gdn = T.spec.gdn_modules
    key = gdn[0].kv_cache[1].data_ptr()
    if T.state_tables is None or T.state_tables[2] != key:
        st = [m.kv_cache[1] for m in gdn]
        assert all(
            t.stride() == st[0].stride() and t.dtype == torch.float32 for t in st
        ), "GDN state layouts differ"
        assert [T.gdn_index[m.prefix] for m in gdn] == list(range(len(gdn)))
        ptr = torch.tensor(
            [t.data_ptr() for t in st], dtype=torch.int64, device=T.hit.device
        )
        T.state_tables = (ptr, st[0].stride(0), key)
        log(
            f"state commit table: {len(st)} GDN layers, state {tuple(st[0].shape)} "
            f"stride {st[0].stride()}"
        )
    return T.state_tables


def _spec_rows(ib):
    """The number of spec-decode rows of this batch, as the GDN builder selects them
    (drafts scheduled and exactly one non-draft token: mamba_hybrid's spec_decode_mask),
    checked to lead the batch: the records' row r (the r-th spec request of the GDN
    metadata) is the commit's batch row r only then (V2 runner's sort_batch_req_ids).
    CPU only."""
    d = ib.num_draft_tokens_per_req
    nr = ib.num_reqs
    if d is None or nr == 0:
        return 0
    spec = (d[:nr] > 0) & (ib.num_scheduled_tokens[:nr] == d[:nr] + 1)
    k = int(spec.sum())
    if T.step_real and not bool(spec[:k].all()):
        raise RuntimeError(
            f"Uno: spec-decode rows do not lead the batch: {spec.astype(int).tolist()}"
        )
    return k


def _commit_states(n, ns, hit, n_spec):
    """uno_sf_verify::tree_commit_sf, in place (column 0), for every request whose
    verify this step wrote records (sf_slots[g, r, 0] = source page > 0) and that
    sampled something; then clear the records' source column so they are never replayed
    twice. hit None: no leaf hits (rounds without leaves). In real steps, the rows a
    verify kernel processed and the rows with records must be exactly the n_spec leading
    spec rows (checked every ROWCHECK-th commit)."""
    if n <= 0:
        return
    T.commits += 1
    if T.step_real and T.commits % ROWCHECK == 1:
        proc = T.sf_slots[:, :n, 1] > 0
        rec = T.sf_slots[:, :n, 0] > 0
        exp = (T.row_idx[:n] < n_spec).unsqueeze(0)
        if bool((proc != exp).any()) or bool((rec != exp).any()):
            raise RuntimeError(
                f"Uno: rows with replay records are not the {n_spec} spec rows of {n}: "
                f"processed {proc.all(0).int().tolist()} records "
                f"{rec.all(0).int().tolist()}"
            )
        T.rowchecks += 1
    if ns.dtype != torch.int32:
        raise RuntimeError(f"Uno: num_sampled dtype {ns.dtype}")
    if n > T.sf_R:
        raise RuntimeError(f"Uno: {n} requests > record rows {T.sf_R}")
    sp, stride, _ = _state_table()
    nG = len(T.gdn_index)
    ints = [stride, n, T.Lv, T.H, T.HV, nG, T.sf_R, 1, STATE_COMMIT_CPB]
    h = T.nohit[:n] if hit is None else hit
    torch.ops.uno_sf_verify.tree_commit_sf(
        h,
        ns[:n],
        sp,
        T.sf_slots,
        T.rec_k,
        T.rec_delta,
        T.rec_dec,
        T.save_k,
        T.save_v,
        T.save_gb,
        None,
        None,
        ints,
    )
    T.sf_slots[:, :, 0].zero_()
    if T.commits in (1, 10, 100) or T.commits % LOG_EVERY == 0:
        log(
            f"{T.commits} state commits; verify paths {T.paths}; row checks passed "
            f"{T.rowchecks}"
        )


def _path(name):
    T.paths[name] = T.paths.get(name, 0) + 1
    if T.paths[name] == 1:
        log(f"first {name} verify")


# ----------------------------------------------------------- model forward (qwen3_5.py)
def _verify_n(num_rows):
    """n if the current forward is a pure spec-decode verify of n x W rows with leaves
    this round (the GDN metadata says so), else 0. The builders' state-index width is 1
    + Kmax (Wmax), whatever this round's W."""
    if not T.ready or T.W is None or T.Lv == 0:
        return 0
    try:
        md = get_forward_context().attn_metadata
    except Exception:  # noqa: BLE001
        return 0
    if not isinstance(md, dict) or not md:
        return 0
    g = None
    for name in T.gdn_index:
        g = md.get(name)
        if g is not None:
            break
    if g is None or not hasattr(g, "num_spec_decodes"):
        return 0
    n = int(g.num_spec_decodes)
    if (
        n <= 0
        or g.num_prefills != 0
        or g.num_decodes != 0
        or g.num_actual_tokens != n * T.W
        or num_rows != n * T.W
        or g.spec_state_indices_tensor is None
        or g.spec_state_indices_tensor.size(1) != T.Wmax
    ):
        return 0
    return n


def _widen(t, rows, dim):
    """The same persistent buffer seen with `rows` along `dim` (t is a leading slice of
    it)."""
    shape = list(t.shape)
    shape[dim] = rows
    need = (
        t.storage_offset() + sum((s - 1) * st for s, st in zip(shape, t.stride())) + 1
    )
    assert need * t.element_size() <= t.untyped_storage().nbytes(), (
        "buffer too small to widen"
    )
    return torch.as_strided(t, shape, t.stride(), t.storage_offset())


def _prepare_attn_leaves(n, prepped):
    """The prefix call's sequences: one per request (chain and leaf rows) when n = 1,
    else n chain sequences then n leaf sequences, all over the request's prefix (seq_len
    - W keys). prepped: tree_prep already wrote the prefix lengths and the leaves' K/V
      slots."""
    L = T.Lv
    ctx = get_forward_context()
    md = ctx.attn_metadata
    fa = name = None
    for nm in T.attn_index:
        fa = md.get(nm)
        if fa is not None:
            name = nm
            break
    nl = n * L
    if fa is None:
        return
    seq = fa.seq_lens[:n]
    bt = fa.block_table[:n]
    if getattr(T, "pre_bt", None) is None or T.pre_bt.shape[1] < bt.shape[1]:
        R = T.hit.shape[0]
        T.pre_bt = torch.zeros(2 * R, bt.shape[1], dtype=bt.dtype, device=bt.device)
        if (
            getattr(T, "pre_seqused", None) is None
        ):  # (tree_prep may have created and filled it already)
            T.pre_seqused = torch.zeros(2 * R, dtype=torch.int32, device=bt.device)
        if getattr(T, "pre_cu_steps", None) is None:
            T.pre_cu_steps = {}  # key -> constant cu_seqlens_q of the prefix call
    ck = n if (T.Wmax, T.L) == (T.W, L) else (n, T.W, L)
    if ck not in T.pre_cu_steps:
        cu = (
            [0, T.W + L]
            if n == 1
            else (
                [r * T.W for r in range(n + 1)]
                + [n * T.W + (r + 1) * L for r in range(n)]
            )
        )
        T.pre_cu_steps[ck] = torch.tensor(cu, dtype=torch.int32, device=bt.device)
    T.pre_cu = T.pre_cu_steps[ck]
    if n == 1:
        if not prepped:
            torch.sub(seq, T.W, out=T.pre_seqused[:1])
        T.pre_bt_cur = bt  # the request's own block table row: no copy
        T.pre_nseq, T.pre_maxq = 1, T.W + L
    else:
        if not prepped:
            T.pre_seqused[:n].copy_(seq - T.W)
            T.pre_seqused[n : 2 * n].copy_(seq - T.W)
        T.pre_bt[:n, : bt.shape[1]].copy_(bt)
        T.pre_bt[n : 2 * n, : bt.shape[1]].copy_(bt)
        T.pre_bt_cur = T.pre_bt[: 2 * n]
        T.pre_nseq, T.pre_maxq = 2 * n, T.W
    sm = ctx.slot_mapping
    sl = sm.get(name) if isinstance(sm, dict) else None
    if sl is not None and not prepped:
        if n == 1:  # chain rows 1..L: a slice
            T.kv_slots[:L].copy_(sl[1 : L + 1])
        else:
            T.kv_slots[:nl].copy_(sl.index_select(0, T.leaf_src[:nl]).to(torch.int64))
    T.leaf_max_seq = fa.max_seq_len
    T.leaf_splits = getattr(fa, "max_num_splits", 0)


def _tree_prep(lm, input_ids, inputs_embeds, positions, n, N, nl, M):
    """One uno_tree::tree_prep launch for the leaf tail: ids, positions, embeddings,
    prefix lengths, K/V slots. Returns False (the caller runs the torch ops instead,
    logged once) for a layout it does not handle."""
    L = T.Lv
    ctx = get_forward_context()
    md = ctx.attn_metadata
    fa = name = None
    for nm in T.attn_index:
        fa = md.get(nm)
        if fa is not None:
            name = nm
            break
    if fa is None or positions.dtype != torch.int64 or positions.stride(-1) != 1:
        T.once(
            "prep_fallback",
            "tree_prep: fallback (no attention metadata or positions layout)",
        )
        return False
    sm = ctx.slot_mapping
    sl = sm.get(name) if isinstance(sm, dict) else None
    if sl is None or sl.dtype != torch.int64:
        T.once(
            "prep_fallback_sl",
            f"tree_prep: fallback (slot mapping {None if sl is None else sl.dtype})",
        )
        return False
    if getattr(T, "pre_seqused", None) is None:
        R = T.hit.shape[0]
        T.pre_seqused = torch.zeros(2 * R, dtype=torch.int32, device=positions.device)
    emb_w = None
    if inputs_embeds is not None:
        et = getattr(getattr(lm, "model", None), "embed_tokens", None)
        emb_w = getattr(et, "weight", None)
        if (
            emb_w is None
            or emb_w.dtype != torch.bfloat16
            or getattr(et, "tp_size", 1) != 1
        ):
            T.once("prep_fallback_emb", "tree_prep: fallback (embedding weight)")
            return False
    pdim = positions.dim() - 1
    ids = _widen(input_ids, M, 0) if input_ids is not None else T.empty_i64
    pos = _widen(positions, M, pdim)
    emb = _widen(inputs_embeds, M, 0) if inputs_embeds is not None else T.empty_bf16
    torch.ops.uno_tree.tree_prep(
        ids,
        pos,
        fa.seq_lens[:n],
        T.pre_seqused,
        sl,
        T.kv_slots[:nl],
        T.leaf_in[:nl],
        emb,
        emb_w if emb_w is not None else T.empty_bf16,
        n,
        T.W,
        L,
    )
    T.once(
        "prep",
        f"tree_prep: n={n} N={N} M={M} ids={input_ids is not None} "
        f"embeds={inputs_embeds is not None} "
        f"positions {tuple(pos.shape)}",
    )
    return True


def verify_forward(
    model, input_ids, positions, intermediate_tensors=None, inputs_embeds=None, **kwargs
):
    """The Qwen3.5 model's forward in a tree round: the leaf rows are appended to the
    chain rows on the same persistent buffers (ids, embeddings, positions: leaf j at
    chain row j + 1's position), the model runs on all N + nL rows, and the chain rows'
    hidden states are returned (the leaf rows' stay in h_full). The FULL verify graphs
    are captured this way. Returns None when this forward is not a tree round, and for
    the forward it runs itself: the caller then runs its own."""
    if T.in_verify:
        return None
    x = input_ids if input_ids is not None else inputs_embeds
    n = _verify_n(x.shape[0]) if (x is not None and intermediate_tensors is None) else 0
    if not n:
        return None
    L = T.Lv
    N = n * T.W
    nl = n * L
    M = N + nl
    ids = emb = None
    lm = getattr(model, "language_model", model)
    pdim = positions.dim() - 1
    prepped = _tree_prep(lm, input_ids, inputs_embeds, positions, n, N, nl, M)
    if prepped:
        ids = _widen(input_ids, M, 0) if input_ids is not None else None
        emb = _widen(inputs_embeds, M, 0) if inputs_embeds is not None else None
        pos = _widen(positions, M, pdim)
    else:
        if input_ids is not None:
            ids = _widen(input_ids, M, 0)
            ids[N:M].copy_(T.leaf_in[:nl])
        if inputs_embeds is not None:
            emb = _widen(inputs_embeds, M, 0)
            emb[N:M].copy_(lm.model.embed_input_ids(T.leaf_in[:nl]))
        pos = _widen(positions, M, pdim)
        if n == 1:  # leaf j sits at the position of chain row j + 1
            pos.narrow(pdim, N, L).copy_(pos.narrow(pdim, 1, L))
        else:
            pos.narrow(pdim, N, nl).copy_(pos.index_select(pdim, T.leaf_src[:nl]))
    _prepare_attn_leaves(n, prepped)
    T.fa_meta = None
    T.in_verify = n
    try:
        h = model.forward(ids, pos, intermediate_tensors, emb, **kwargs)
    finally:
        T.in_verify = 0
    if torch.cuda.is_current_stream_capturing():
        key = (N, T.W, L)  # a graph's leaves depend on (n, W, L), not on N alone
        T.graph_tokens.add(key)
        T.h_cap[key] = h
        T.once(
            f"cap{N}",
            f"captured verify graph with leaves: n={n} N={N} M={M} "
            f"ids={'yes' if ids is not None else 'no'} "
            f"embeds={'yes' if emb is not None else 'no'} "
            f"positions {tuple(pos.shape)}",
        )
    else:
        T.forward_n = n
        T.h_full = h
        T.once(f"eager{N}", f"eager verify forward with leaves: n={n} N={N} M={M}")
    return h[:N]


# ------------------------------------------------- GDN layers (qwen_gdn_linear_attn.py)
def gdn_verify(layer, mixed_qkv, b, a, output_gate, core_attn_out, md) -> bool:
    """QwenGatedDeltaNetAttention._forward_core_decode_spec_fused_norm, first: the
    target's spec-decode GDN step, state-free. Returns False for the draft forward (and
    before allocate()): the layer runs its own path."""
    if T.in_verify:
        _gdn_tree(layer, mixed_qkv, b, a, output_gate, core_attn_out, md)
        return True
    if T.ready and not gdn_draft.in_draft():
        _gdn_chain(layer, mixed_qkv, b, a, output_gate, core_attn_out, md)
        return True
    return False


def _gdn_tree(layer, mixed_qkv, b, a, output_gate, core_attn_out, md):
    """Chain and leaf convolution in one kernel (uno_tree::conv_tree2), then
    uno_sf_verify::gdn_tree7_sf: the chain rows from the committed page (column 0), the
    leaf rows alongside, replay records instead of state writes, and what a leaf hit
    commits."""
    n = T.in_verify
    L = T.Lv
    si = md.spec_state_indices_tensor
    qsl = md.spec_query_start_loc
    na = md.num_accepted_tokens
    nreq = md.num_spec_decodes
    N = md.num_actual_tokens
    M = N + nreq * L
    assert nreq == n and mixed_qkv.size(0) >= M, (nreq, n, mixed_qkv.shape, M)
    assert layer.activation in ("silu", "swish"), layer.activation
    conv_state = (
        layer.kv_cache[0]
        if is_conv_state_dim_first()
        else layer.kv_cache[0].transpose(-1, -2)
    )
    w = layer.conv1d.weight.view(
        layer.conv1d.weight.size(0), layer.conv1d.weight.size(2)
    )
    g = T.gdn_index[layer.prefix]
    # conv_tree2 keeps state_len - seqlen old columns. With a 3 + Kmax buffer and a
    # shorter round that is more than 2 and the history would land at the buffer's end;
    # seen with W + 2 columns (and a contiguous si[:, :W], the kernel reads column 0)
    # the layout is that of an engine whose K is this round's.
    if T.Wmax > T.W:
        if conv_state.size(2) != T.Wmax + 2:
            raise RuntimeError(
                f"Uno: conv state {tuple(conv_state.shape)} is not 3 + Kmax = "
                f"{T.Wmax + 2} wide"
            )
        cs_c, si_c = conv_state.narrow(2, 0, T.W + 2), si[:nreq, : T.W].contiguous()
    else:
        cs_c, si_c = conv_state, si[:nreq]
    torch.ops.uno_tree.conv_tree2(
        mixed_qkv[:M],
        cs_c,
        w,
        layer.conv1d.bias,
        si_c,
        na[:nreq],
        qsl[: nreq + 1],
        N,
        L,
        T.save_x[g],
    )
    torch.ops.uno_sf_verify.gdn_tree7_sf(
        mixed_qkv[:M],
        a[:M],
        b[:M],
        layer.A_log,
        layer.dt_bias,
        si[:nreq],
        qsl[: nreq + 1],
        na[:nreq],
        layer.kv_cache[1],
        output_gate[:M],
        layer.norm.weight,
        core_attn_out[:M],
        layer.head_k_dim**-0.5,
        layer.layer_norm_epsilon,
        layer.norm.activation,
        N,
        L,
        T.save_k[g],
        T.save_v[g],
        T.save_gb[g],
        T.save_slots[g],
        T.rec_k[g],
        T.rec_delta[g],
        T.rec_dec[g],
        T.sf_slots[g],
        None,
        1,
        1,
        0,
    )
    T.gdn_tensors[g] = (layer.kv_cache[1], conv_state)
    if g == 0:
        _path("tree")
    T.once(
        "gdn_tree",
        f"GDN verify with leaves (conv_tree2 + gdn_tree7_sf, snapshot-free): N={N} "
        f"M={M}",
    )


def _gdn_chain(layer, mixed_qkv, b, a, output_gate, core_attn_out, md):
    """A target spec-decode step without leaves (chain rounds, padded graph sizes): the
    layer's own convolution, then gdn_tree7_sf with L = 0 (the chain kernel
    VLLM_UNO_CHAIN_RULE picks): no state writes, records for the commit."""
    si = md.spec_state_indices_tensor
    qsl = md.spec_query_start_loc
    na = md.num_accepted_tokens
    nreq = md.num_spec_decodes
    N = md.num_actual_tokens
    conv_state = (
        layer.kv_cache[0]
        if is_conv_state_dim_first()
        else layer.kv_cache[0].transpose(-1, -2)
    )
    w = layer.conv1d.weight.view(
        layer.conv1d.weight.size(0), layer.conv1d.weight.size(2)
    )
    x = causal_conv1d_update(
        mixed_qkv[:N],
        conv_state,
        w,
        layer.conv1d.bias,
        layer.activation,
        conv_state_indices=si[:nreq, 0],
        num_accepted_tokens=na[:nreq],
        query_start_loc=qsl[: nreq + 1],
        max_query_len=si.size(1),
        validate_data=False,
    )
    g = T.gdn_index[layer.prefix]
    torch.ops.uno_sf_verify.gdn_tree7_sf(
        x,
        a[:N],
        b[:N],
        layer.A_log,
        layer.dt_bias,
        si[:nreq],
        qsl[: nreq + 1],
        na[:nreq],
        layer.kv_cache[1],
        output_gate[:N],
        layer.norm.weight,
        core_attn_out[:N],
        layer.head_k_dim**-0.5,
        layer.layer_norm_epsilon,
        layer.norm.activation,
        N,
        0,
        None,
        None,
        None,
        None,
        T.rec_k[g],
        T.rec_delta[g],
        T.rec_dec[g],
        T.sf_slots[g],
        None,
        1,
        0,
        0,
    )
    if g == 0:
        _path("chain")


def gdn_verify_mixed(
    layer,
    q,
    k,
    v,
    a,
    b,
    initial_state,
    cu_seqlens,
    ssm_state_indices,
    num_accepted_tokens,
):
    """QwenGatedDeltaNetAttention._forward_core: the spec rows of a mixed prefill + spec
    batch, in place of vLLM's fused_sigmoid_gating_delta_rule_update: gdn_tree7_sf with
    L = 0 and no norm, records for the commit, the source the committed page. Returns
    (output, None) as that function does."""
    if (
        gdn_draft.in_draft()
        or num_accepted_tokens is None
        or layer.prefix not in T.gdn_index
    ):
        raise RuntimeError(
            "Uno: a spec-decode GDN call outside the verify's paths would write "
            "per-token states into "
            "the 2-page table"
        )
    g = T.gdn_index[layer.prefix]
    rows = q.shape[1]
    packed = torch.cat(
        [q.reshape(rows, -1), k.reshape(rows, -1), v.reshape(rows, -1)], dim=1
    )
    out = torch.zeros(rows, v.shape[2], v.shape[3], dtype=v.dtype, device=v.device)
    torch.ops.uno_sf_verify.gdn_tree7_sf(
        packed,
        a,
        b,
        layer.A_log,
        layer.dt_bias,
        ssm_state_indices,
        cu_seqlens,
        num_accepted_tokens,
        initial_state,
        T.empty_bf16,
        T.empty_bf16,
        out,
        q.shape[-1] ** -0.5,
        1e-6,
        "silu",
        rows,
        0,
        None,
        None,
        None,
        None,
        T.rec_k[g],
        T.rec_delta[g],
        T.rec_dec[g],
        T.sf_slots[g],
        None,
        1,
        0,
        1,
    )
    if g == 0:
        _path("mixed")
    return out.unsqueeze(0), None


def check_draft_only():
    """QwenGatedDeltaNetAttention._forward_core_decode_spec_post_conv_fused_norm, first:
    vLLM's spec-decode kernel writes a state per token, which the 2-page table has no
    room for; only the draft (scratch states) may reach it."""
    if T.ready and not gdn_draft.in_draft():
        raise RuntimeError(
            "Uno: the target reached vLLM's spec-decode GDN kernel, which writes "
            "per-token states"
        )


def state_pages_spec(spec, vllm_config):
    """QwenGatedDeltaNetAttention.get_kv_cache_spec: 2 state pages per request
    (num_speculative_blocks = 1) instead of 1 + K. MambaSpec.max_num_blocks_per_req
    keeps the block table 1 + K wide for it."""
    sc = vllm_config.speculative_config
    if (
        spec is not None
        and sc is not None
        and sc.method == "uno"
        and vllm_config.cache_config.mamba_cache_mode == "none"
        and getattr(spec, "num_speculative_blocks", None)
        == vllm_config.num_speculative_tokens
    ):
        spec = dataclasses.replace(spec, num_speculative_blocks=1)
        T.once(
            "kvspec",
            "GDN MambaSpec num_speculative_blocks "
            f"{vllm_config.num_speculative_tokens} -> 1 (2 state "
            f"pages per request per GDN group; page {spec.page_size_bytes} B)",
        )
    return spec


# ------------------------------------------------------------ attention (flash_attn.py)
def attention(impl, layer, query, key, value, kv_cache, attn_metadata, output):
    """FlashAttentionImpl.forward in a tree round: one FlashAttention call over each
    request's prefix (the keys before this round) for the chain and leaf rows, with
    FA3's scheduler metadata computed once per forward (first layer) for every layer,
    then uno_tree::tree_attn_local merges in the keys of the round itself (a chain row
    sees the chain rows up to it, leaf j the chain rows up to j and itself) and saves
    the leaf K/V. Returns None outside a tree round: the caller runs its own attention.
    """
    n = T.in_verify
    if not n or attn_metadata is None or attn_metadata.use_cascade:
        return None
    from vllm.vllm_flash_attn import flash_attn_varlen_func

    L = T.Lv
    N = attn_metadata.num_actual_tokens
    nl = n * L
    M = N + nl
    Hq, D = impl.num_heads, impl.head_size
    key_cache, value_cache = kv_cache.transpose(1, 2).split(impl.head_size, dim=-1)
    q_all = query[:M].view(M, Hq, D)
    out_all = output[:M].view(M, Hq, D)
    ns = T.pre_nseq
    kw = {}
    if impl.vllm_flash_attn_version == 3:
        if (
            T.fa_meta is None
        ):  # first attention layer of this forward: one prepare kernel for all layers
            from vllm.vllm_flash_attn import get_scheduler_metadata

            T.fa_meta = get_scheduler_metadata(
                batch_size=ns,
                max_seqlen_q=T.pre_maxq,
                max_seqlen_k=T.leaf_max_seq,
                num_heads_q=Hq,
                num_heads_kv=impl.num_kv_heads,
                headdim=D,
                cache_seqlens=T.pre_seqused[:ns],
                qkv_dtype=query.dtype,
                cu_seqlens_q=T.pre_cu[: ns + 1],
                page_size=key_cache.shape[1],
                causal=False,
                num_splits=T.leaf_splits or 0,
            )
            T.once(
                "fameta",
                f"FA scheduler metadata once per forward: ns={ns} maxq={T.pre_maxq} "
                f"max_k={T.leaf_max_seq} page={key_cache.shape[1]} "
                f"splits={T.leaf_splits} "
                f"meta {tuple(T.fa_meta.shape)}",
            )
        kw = dict(scheduler_metadata=T.fa_meta)
    _o, lse = flash_attn_varlen_func(
        q_all,
        key_cache,
        value_cache,
        max_seqlen_q=T.pre_maxq,
        cu_seqlens_q=T.pre_cu[: ns + 1],
        max_seqlen_k=T.leaf_max_seq,
        seqused_k=T.pre_seqused[:ns],
        softmax_scale=impl.scale,
        causal=False,
        block_table=T.pre_bt_cur,
        return_softmax_lse=True,
        out=out_all,
        fa_version=impl.vllm_flash_attn_version,
        num_splits=T.leaf_splits or 0,
        **kw,
    )
    a_idx = T.attn_index[layer.layer_name]
    torch.ops.uno_tree.tree_attn_local(
        q_all,
        key[:M].view(M, impl.num_kv_heads, D),
        value[:M].view(M, impl.num_kv_heads, D),
        out_all,
        lse,
        out_all,
        T.save_kv[a_idx],
        n,
        T.W,
        L,
        impl.scale,
    )
    T.attn_tensors[a_idx] = (key_cache, value_cache)
    T.once(
        "attn_local",
        f"attention (prefix + local): N={N} M={M} seqs={ns} lse {tuple(lse.shape)}",
    )
    return output
