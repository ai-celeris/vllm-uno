# SPDX-License-Identifier: Apache-2.0
"""Uno's speculation shape per round, by the number of running requests (the setting
spec_table, settings.py).

    spec_table = "<n_lo>-<n_hi>:<b>/<L>,..."     default
    "1-2:16/8,3-8:7/0,9-16:6/0,17-64:4/0"

n is the number of requests scheduled in the engine step that drafts the round (the step
before the round's verify; vLLM's own num_speculative_tokens_per_batch_size keys the
scheduler's drafts per request the same way), b the chain block (drafts per request,
2..num_speculative_tokens) and L the sibling leaves (0..min(b, tree_max_leaves)). The
ranges follow vLLM's rules: sorted, non-overlapping, the first starts at 1; a gap or the
tail carries the previous entry forward. Empty, every round has the engine's fixed shape
(b = num_speculative_tokens, L = tree_max_leaves).

Where it acts (Uno only; with an empty table nothing here runs):
  config    EngineArgs.create_speculative_config (frontend process, settings.prepare):
            the table's (n_lo, n_hi, b) become num_speculative_tokens_per_batch_size, so
            vLLM's scheduler places b drafts per request; without num_speculative_tokens
            the engine drafts the table's largest b.
  runner    GPUModelRunner.execute_model, first (begin_execute): the next draft's shape
            (b, L) = table[n], checked against the scheduler's
            num_spec_tokens_to_schedule, and this step's verify shape (K = the step's
            uniform draft count, L = the leaves those drafts were made with) ->
            tree_verify.set_verify_shape.
  graphs    the target's FULL uniform-decode graphs (ModelCudaGraphManager): per verify
            shape (K, L), exactly the token counts an engine fixed at K would capture
            (capture_sizes.py). They are tagged with (K, L) in
            BatchExecutionDescriptor.num_active_loras (LoRA serving cannot run with
            Uno); dispatch tries the tag of the round's shape first. Each capture sets
            the verify shape from its descriptor's tag. A shape (b, L > 0) also gets the
            graphs of (b, 0) when the table has none: its rounds run without leaves
            while a request of the batch is not greedy (tree_verify.leaves_exact).
  drafter   UnoSpeculator: one draft graph manager per (b, L) with a fixed-b engine's
            graphs; each propose sets the chain block, the LoRA's block, the row mask
            and sample columns, the GDN query starts, the draft's leaves and the graph
            manager of its shape (a round of (b, L) drafted without leaves keeps (b,
            L)'s manager).
"""

import atexit
import os
import sys
from itertools import groupby

from vllm.v1.worker.gpu.spec_decode.uno import capture_sizes, envs, settings

ENV = "VLLM_UNO_SPEC_TABLE"
NAME = "Uno speculation table (spec_table)"
# Tagged verify graphs: BatchExecutionDescriptor.num_active_loras = TAG_BASE + 100 * K +
# L.
TAG_BASE = 1_000_000


def log(msg):
    print(f"[uno-spec-table pid={os.getpid()}] {msg}", file=sys.stderr, flush=True)


# ---------------------------------------------------------- the table (no torch / vllm)
def parse(text: str) -> list[tuple[int, int, int, int]]:
    """[(n_lo, n_hi, b, L)] in text order. Raises ValueError on syntax."""
    out = []
    for part in [p.strip() for p in text.split(",") if p.strip()]:
        try:
            rng, shape = part.split(":")
            lo, hi = rng.split("-")
            b, L = shape.split("/")
            out.append((int(lo), int(hi), int(b), int(L)))
        except ValueError:
            raise ValueError(
                f"{NAME}: bad entry {part!r} (want <n_lo>-<n_hi>:<b>/<L>)"
            ) from None
    if not out:
        raise ValueError(f"{NAME}: empty table")
    return out


def validate(entries, b_max: int, l_max: int) -> list[tuple[int, int, int, int]]:
    """vLLM's range rules (positive, lo <= hi, sorted non-overlapping, first starts at
    1) plus 2 <= b <= b_max and 0 <= L <= min(b, l_max). Returns the entries sorted by
    n_lo."""
    ents = sorted(entries, key=lambda e: e[0])
    prev_hi = 0
    for lo, hi, b, L in ents:
        if lo <= 0 or hi <= 0 or lo > hi:
            raise ValueError(f"{NAME}: range {lo}-{hi} must be positive with lo <= hi")
        if lo <= prev_hi:
            raise ValueError(f"{NAME}: ranges must not overlap ({lo}-{hi})")
        prev_hi = hi
        if not 2 <= b <= b_max:
            raise ValueError(
                f"{NAME}: b={b} outside 2..{b_max} (num_speculative_tokens)"
            )
        if not 0 <= L <= min(b, l_max):
            raise ValueError(
                f"{NAME}: L={L} outside 0..min(b={b}, tree_max_leaves={l_max})"
            )
    if ents[0][0] != 1:
        raise ValueError(f"{NAME}: the first range must start at 1")
    return ents


def dense(entries, max_n: int) -> list[tuple[int, int] | None]:
    """[None] + [(b, L) for n = 1..max_n]: vLLM's build_dynamic_sd_schedule_lookup rule
    (gaps and the tail carry the previous entry forward), applied to (b, L) pairs."""
    out: list = [None] * (max_n + 1)
    nxt, last = 1, None
    for lo, hi, b, L in sorted(entries, key=lambda e: e[0]):
        if lo > nxt and last is not None:
            for n in range(nxt, min(lo, max_n + 1)):
                out[n] = last
        for n in range(max(lo, nxt), min(hi, max_n) + 1):
            out[n] = (b, L)
        nxt = max(nxt, hi + 1)
        last = (b, L)
        if nxt > max_n:
            break
    for n in range(nxt, max_n + 1):
        out[n] = last
    return out


def shape_ranges(dense_tab) -> dict[tuple[int, int], int]:
    """(b, L) -> the largest n it serves (graphs beyond the first one covering it are
    never dispatched)."""
    hi: dict = {}
    for n, s in enumerate(dense_tab):
        if s is not None:
            hi[s] = max(hi.get(s, 0), n)
    return hi


def tag(K: int, L: int) -> int:
    return TAG_BASE + 100 * K + L


def untag(t: int | None) -> tuple[int, int] | None:
    if t is None or t < TAG_BASE:
        return None
    v = t - TAG_BASE
    return v // 100, v % 100


# ------------------------------------------------------------ config (frontend process)
def set_scheduler_draft_counts(
    speculative_config: dict, text: str, source: str, l_max: int
) -> None:
    """settings.prepare (EngineArgs.create_speculative_config, method "uno"): the
    table's drafts per request become vLLM's num_speculative_tokens_per_batch_size (the
    scheduler's placeholders per step); num_speculative_tokens, when not given, is the
    table's largest b. `source` says where the table came from
    (settings.Settings.source)."""
    if not text:
        if speculative_config.get("num_speculative_tokens") is None:
            raise ValueError(
                "method='uno' without a speculation table needs num_speculative_tokens"
            )
        return
    entries = parse(text)
    if speculative_config.get("num_speculative_tokens") is None:
        speculative_config["num_speculative_tokens"] = max(b for _, _, b, _ in entries)
    ents = validate(entries, int(speculative_config["num_speculative_tokens"]), l_max)
    if "num_speculative_tokens_per_batch_size" in speculative_config:
        raise ValueError(
            f"the Uno speculation table ({source}) and speculative_config"
            "['num_speculative_tokens_per_batch_size'] are both set (set spec_table to "
            '"" to use the '
            "latter)"
        )
    counts = [(lo, hi, b) for lo, hi, b, _ in ents]
    speculative_config["num_speculative_tokens_per_batch_size"] = counts
    name = (
        ENV
        if source == ENV
        else f"{os.path.basename(source)} spec_table"
        if os.path.isabs(source)
        else f"{source} spec_table"
    )
    log(
        f"speculative_config: num_speculative_tokens_per_batch_size = {counts} (from "
        f"{name}={text!r})"
    )


# ------------------------------------------------------------------ engine state
class SpecTable:
    """The table of this engine, the graphs of its shapes, and the shapes of the rounds
    in flight."""

    def __init__(self, text, entries, b_max, l_max, max_n):
        self.text, self.entries, self.b_max, self.l_max, self.max_n = (
            text,
            entries,
            b_max,
            l_max,
            max_n,
        )
        self.dense = dense(entries, max_n)
        self.max_n_of = shape_ranges(self.dense)  # (b, L) -> the largest n it serves
        self.shapes = sorted(self.max_n_of)
        # (K, L) -> the largest n of its verify graphs: the table's shapes, and (b, 0)
        # for each (b, L > 0), whose rounds run without leaves when a request is not
        # greedy
        self.verify_max_n = dict(self.max_n_of)
        for (b, L), hi in self.max_n_of.items():
            if L:
                self.verify_max_n[(b, 0)] = max(self.verify_max_n.get((b, 0), 0), hi)
        self.next = None  # (n, b, L) of this step's propose
        self.proposed = None  # (b, L) of the drafts in flight
        self.verify = (None, 0)  # (K, L) of this step's verify
        self.steps = 0
        self.propose_counts: dict = {}  # (b, L) -> proposes
        self.verify_counts: dict = {}  # (K, L) -> verifies that ran a tagged graph

    def lookup(self, n: int) -> tuple[int, int]:
        return self.dense[max(1, min(n, self.max_n))]

    def counts(self) -> str:
        return (
            f"proposes per (b, L) {dict(sorted(self.propose_counts.items()))}; tagged "
            "verify graphs per (K, L) "
            f"{dict(sorted(self.verify_counts.items()))}"
        )

    # ---- runner (tree_verify.begin_execute)
    def begin_execute(self, so) -> None:
        """A step with tokens: the next draft's shape (b, L) = table[n] and this step's
        verify shape."""
        from vllm.v1.worker.gpu.spec_decode.uno import tree_verify

        n = len(so.num_scheduled_tokens)
        b, L = self.lookup(n)
        want = int(getattr(so, "num_spec_tokens_to_schedule", 0) or 0)
        if want and want != b:
            raise RuntimeError(
                f"{NAME}: the scheduler drafts {want} for the next round at n={n}, the "
                f"table {b}"
            )
        self.next = (n, b, L)
        K = _uniform_k(so)
        Lv = (
            self.proposed[1]
            if (K is not None and self.proposed is not None and self.proposed[0] == K)
            else 0
        )
        self.verify = (K, Lv)
        tree_verify.set_verify_shape(K if K is not None else self.b_max, Lv)
        self.steps += 1

    # ---- target graphs (ModelCudaGraphManager)
    def build_verify_graphs(self, mgr) -> None:
        """Replace the target manager's FULL uniform-decode graphs by a fixed-K
        engine's, per (K, L), tagged."""
        from vllm.config.compilation import CUDAGraphMode
        from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

        FULL = CUDAGraphMode.FULL
        if (
            mgr.cudagraph_mode.decode_mode() != FULL
            or not mgr.cudagraph_mode.separate_routine()
            or mgr.varlen_decode
        ):
            log(
                f"target graphs: mode {mgr.cudagraph_mode} (no separate FULL decode "
                "routine): left native"
            )
            return
        native = list(mgr._capture_descs.get(FULL, []))
        mbt = int(mgr.vllm_config.scheduler_config.max_num_batched_tokens)
        new = []
        for K, L in self.shapes + sorted(set(self.verify_max_n) - set(self.shapes)):
            q = K + 1
            descs = capture_sizes.fixed_engine_descs(mgr.max_num_reqs, q, q, q, mbt)
            kept = capture_sizes.prune(descs, self.verify_max_n[(K, L)])
            for t, r in kept:
                new.append(
                    BatchExecutionDescriptor(
                        cg_mode=FULL,
                        num_tokens=t,
                        num_reqs=r,
                        uniform_token_count=q,
                        num_active_loras=tag(K, L),
                    )
                )
            nat = sorted(
                (d.num_tokens, d.num_reqs) for d in native if d.uniform_token_count == q
            )
            log(
                f"target graphs (K={K}, L={L}): fixed-K engine's {len(descs)} FULL "
                f"graphs, {len(kept)} kept for n <= "
                f"{self.verify_max_n[(K, L)]}: {[t for t, _ in kept]}; native "
                f"dynamic-SD set for q={q}: "
                f"{[t for t, _ in nat]}"
            )
        mgr._capture_descs[FULL] = sorted(new, key=lambda d: d.num_tokens, reverse=True)
        for key in list(mgr._candidates):
            mgr._candidates[key] = [
                d for d in mgr._candidates[key] if d.cg_mode != FULL
            ]
            if not mgr._candidates[key]:
                del mgr._candidates[key]
        by_tag = sorted(new, key=lambda d: (d.num_active_loras, d.num_tokens))
        for tg, grp in groupby(by_tag, key=lambda d: d.num_active_loras):
            _add_candidates(mgr, list(grp), tg)

    def verify_capture_fn(self, create_forward_fn):
        """ModelCudaGraphManager.capture's forward factory, with each tagged graph
        captured at its verify shape."""

        def create(desc, warmup):
            _set_verify_from_desc(desc)
            fn = create_forward_fn(desc, warmup)

            def run(cg_mode):
                _set_verify_from_desc(desc)
                return fn(cg_mode)

            return run

        return create

    def after_verify_capture(self) -> None:
        from vllm.v1.worker.gpu.spec_decode.uno import tree_verify

        tree_verify.set_verify_shape(self.b_max, min(self.l_max, self.b_max))

    def dispatch_verify(
        self,
        dispatch,
        num_reqs,
        num_tokens,
        uniform_token_count,
        max_query_len,
        num_ubatches,
    ):
        """The tagged FULL graph of this round's verify shape, or None (then the
        untagged dispatch decides)."""
        from vllm.config.compilation import CUDAGraphMode

        K, L = self.verify
        if K is None or uniform_token_count != K + 1 or (K, L) not in self.verify_max_n:
            return None
        desc = dispatch(
            num_reqs,
            num_tokens,
            uniform_token_count,
            tag(K, L),
            max_query_len,
            num_ubatches,
        )
        if desc.cg_mode != CUDAGraphMode.FULL:
            return None
        self.verify_counts[(K, L)] = self.verify_counts.get((K, L), 0) + 1
        return desc

    # ---- draft graphs and rounds (UnoSpeculator)
    def build_draft_graphs(self, mgr, b: int) -> None:
        """A draft manager's graphs for chain block b: a fixed-b engine's (decode query
        len b; that engine's uniform decode query len b + 1), only those a batch of the
        requests b serves can dispatch to."""
        from vllm.config.compilation import CUDAGraphMode
        from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

        mgr._candidates, mgr._capture_descs = {}, {}
        mode = (
            mgr.cudagraph_mode.decode_mode()
            if mgr.cudagraph_mode
            else CUDAGraphMode.NONE
        )
        if mode != CUDAGraphMode.FULL or not mgr.cudagraph_mode.separate_routine():
            return
        mbt = int(mgr.vllm_config.scheduler_config.max_num_batched_tokens)
        descs = capture_sizes.fixed_engine_descs(mgr.max_num_reqs, b, b, b + 1, mbt)
        hi = max(v for (bb, _), v in self.max_n_of.items() if bb == b)
        kept = capture_sizes.prune(descs, hi)
        new = [
            BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.FULL,
                num_tokens=t,
                num_reqs=r,
                uniform_token_count=b,
            )
            for t, r in kept
        ]
        mgr._capture_descs[CUDAGraphMode.FULL] = sorted(
            new, key=lambda d: d.num_tokens, reverse=True
        )
        _add_candidates(mgr, sorted(new, key=lambda d: d.num_tokens), 0)
        log(
            f"draft graphs b={b}: fixed-b engine's {len(descs)} FULL graphs, "
            f"{len(kept)} kept for n <= {hi}: "
            f"{[t for t, _ in kept]}"
        )

    def count_propose(self, b: int, L: int) -> None:
        self.propose_counts[(b, L)] = self.propose_counts.get((b, L), 0) + 1

    def log_progress(self) -> None:
        if self.steps in (1, 10, 100, 1000) or self.steps % 5000 == 0:
            log(f"step {self.steps}: {self.counts()}")


def _add_candidates(mgr, descs, key_loras: int) -> None:
    """Dispatch candidates for descs (ascending token counts): each token count up to a
    graph's maps to it."""
    start = 0
    for tokens, same in groupby(descs, key=lambda d: d.num_tokens):
        same = list(same)
        for i in range(start, tokens + 1):
            mgr._candidates.setdefault((i, key_loras), []).extend(same)
        start = tokens + 1


def _set_verify_from_desc(desc) -> None:
    from vllm.v1.worker.gpu.spec_decode.uno import tree_verify

    shape = untag(getattr(desc, "num_active_loras", 0))
    if shape is not None:
        tree_verify.set_verify_shape(*shape)


def _uniform_k(so):
    """The draft count shared by every spec-decode row of the step (one decode token + K
    drafts), else None."""
    drafts = so.scheduled_spec_decode_tokens
    if not drafts:
        return None
    ks = set()
    for rid, toks in drafts.items():
        k = len(toks)
        if k > 0 and so.num_scheduled_tokens.get(rid) == k + 1:
            ks.add(k)
    return ks.pop() if len(ks) == 1 else None


_table: SpecTable | None = None
_made = False


def get(vllm_config) -> SpecTable | None:
    """This engine's table (made at the first call), or None: unset, or not Uno."""
    global _table, _made
    if _made:
        return _table
    sc = vllm_config.speculative_config
    if sc is None or sc.method != "uno":
        _made = True
        return None
    settings.install(vllm_config)
    text = envs.spec_table()
    if not text:
        _made = True
        return None
    b_max = int(vllm_config.num_speculative_tokens)
    l_max = envs.tree_max_leaves()
    ents = validate(parse(text), b_max, l_max)
    native = sc.num_speculative_tokens_per_batch_size
    if [tuple(e[:3]) for e in ents] != [tuple(x) for x in (native or [])]:
        raise RuntimeError(
            f"{NAME}: the scheduler's num_speculative_tokens_per_batch_size {native} "
            "is not the table's "
            f"{[e[:3] for e in ents]} (was the speculative config made by EngineArgs?)"
        )
    if not vllm_config.scheduler_config.async_scheduling:
        raise RuntimeError(
            f"{NAME} needs async scheduling (the drafts of a step are proposed for the "
            "next one)"
        )
    table = _table = SpecTable(
        text, ents, b_max, l_max, int(vllm_config.scheduler_config.max_num_seqs)
    )
    _made = True
    log(
        f"active: table {text!r}, b_max {b_max}, L_max {l_max}, max_num_seqs "
        f"{table.max_n}; shapes (b, L) -> max n "
        f"{dict(sorted(table.max_n_of.items()))}"
    )
    atexit.register(lambda: log(f"at exit: {table.steps} steps; {table.counts()}"))
    return table


def for_target_graphs(vllm_config, decode_query_len: int) -> SpecTable | None:
    """The table whose verify graphs a target graph manager of this decode query length
    captures, or None."""
    table = get(vllm_config)
    return table if table is not None and decode_query_len == table.b_max + 1 else None


def begin_execute(scheduler_output) -> None:
    """tree_verify.begin_execute: nothing without a table."""
    if _table is not None:
        _table.begin_execute(scheduler_output)
