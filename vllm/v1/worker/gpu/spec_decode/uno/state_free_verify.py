# SPDX-License-Identifier: Apache-2.0
"""The Uno state-free GDN verify as an option of the other speculative methods (DFlash2,
MTP).

vLLM's spec-decode GDN kernel writes one state page per verified token (1 + K pages per
request), and the next step reads the page of the last accepted token. With
VLLM_UNO_STATE_FREE_VERIFY=1 (envs.state_free_verify) the target's pure spec-decode
steps run uno_sf_verify::gdn_tree7_sf instead, which writes no state and leaves replay
records. After sampling, uno_sf_verify::tree_commit_sf replays each request's accepted
rows once into state_indices[r, num_sampled - 1], the page the next step reads. The 1 +
K pages, the convolution, K/V and every other consumer are unchanged. Steps that do not
reach the fused spec-decode kernel (mixed prefill + spec batches) stay stock: they leave
no records, so the commit skips them.

VLLM_UNO_STATE_FREE_VERIFY=check runs vLLM's kernel, which serves, and the state-free
pair into scratch next to it, and logs how many outputs and committed state elements
differ. Eager only (CUDA graphs off).

Method uno has its own state-free verify with two state pages per request
(tree_verify.py); this option is for the
other methods. Where it runs:
  model_runner.py          GPUModelRunner.load_model, last: attach (the records and the
                           hooks); prepare_inputs: begin_step; sample: commit_states
  qwen_gdn_linear_attn.py  the target's fused spec-decode GDN kernel call: verify
Kernel library: uno_sf_verify, whose chain kernel per request count follows
VLLM_UNO_CHAIN_RULE (envs.KERNEL_DEFAULTS).
"""

import sys

import torch

from vllm import _custom_ops as ops
from vllm.v1.worker.gpu.spec_decode.uno import envs
from vllm.v1.worker.gpu.spec_decode.uno.kernel_libs import kernel_path

# Record rows per request of the state-free kernels (their kMaxMtpTokens), whatever the
# number of spec tokens.
REC_W = 17
# Replay slots per request and layer: what the verify leaves for the commit.
SLOTS_W = REC_W + 2
# Chunks per GDN block of the state commit.
COMMIT_CPB = 2
# GDN head dimension of the state-free kernels.
HEAD_DIM = 128


def log(message):
    print(f"[uno-sf-verify] {message}", file=sys.stderr, flush=True)


def attach(runner):
    """GPUModelRunner.load_model, last, for any speculative method: with the option on,
    allocate the records for the target's GDN layers, hook those layers and return the
    model runner's hooks. None with the option off."""
    mode = envs.state_free_verify()
    if mode == "0":
        return None
    if runner.verify_hooks is not None:
        raise ValueError(
            f"VLLM_UNO_STATE_FREE_VERIFY={mode}: method "
            f"{runner.speculative_config.method} verifies with "
            "its own hooks (the Uno verify is state-free already)"
        )
    return StateFreeVerify(runner, mode)


class StateFreeVerify:
    """The GDN layers' state-free verify and the model runner's hooks (the interface of
    tree_verify.py)."""

    def __init__(self, runner, mode):
        from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
            QwenGatedDeltaNetAttention,
        )

        envs.export_kernel_defaults()
        library = kernel_path("uno_sf_verify")
        torch.ops.load_library(library)
        self.check = mode == "check"
        # The target's GDN layers in model order; a layer's index is its slice of the
        # records.
        self.layers = [
            m for m in runner.model.modules() if type(m) is QwenGatedDeltaNetAttention
        ]
        if not self.layers:
            raise RuntimeError("state-free verify: the target model has no GDN layers")
        first = self.layers[0]
        self.H = first.num_k_heads // first.tp_size
        self.HV = first.num_v_heads // first.tp_size
        self.R = R = runner.scheduler_config.max_num_seqs
        self.index = {m.prefix: g for g, m in enumerate(self.layers)}
        nG = len(self.layers)
        dev, f32 = runner.device, torch.float32
        # Replay records of a verify step, per layer: keys, deltas and decays of every
        # row.
        self.rec_k = torch.zeros(nG, R * REC_W, self.H, HEAD_DIM, dtype=f32, device=dev)
        self.rec_delta = torch.zeros(
            nG, R * REC_W, self.HV, HEAD_DIM, dtype=f32, device=dev
        )
        self.rec_dec = torch.zeros(nG, R * REC_W, self.HV, dtype=f32, device=dev)
        self.sf_slots = torch.zeros(nG, R, SLOTS_W, dtype=torch.int32, device=dev)
        # No leaf hits: tree_commit_sf replays the accepted chain rows only.
        self.nohit = torch.full((R,), -1, dtype=torch.int32, device=dev)
        self.state_tables = None
        self.verifies = 0
        if self.check:
            # The state-free kernel's initial states and the commit's result, compared
            # with vLLM's pages.
            self.s0 = torch.zeros(
                nG, R, self.HV, HEAD_DIM, HEAD_DIM, dtype=f32, device=dev
            )
            self.dst = torch.zeros(
                nG, R, self.HV, HEAD_DIM, HEAD_DIM, dtype=f32, device=dev
            )
            self.stats = _CheckStats()
            self.state_indices = {}
        for layer in self.layers:
            layer.state_free_verify = self
        mib = sum(
            t.numel() * t.element_size()
            for t in (self.rec_k, self.rec_delta, self.rec_dec, self.sf_slots)
        )
        log(
            f"mode {mode}: {nG} GDN layers, H={self.H} HV={self.HV}, R={R}, records "
            f"{mib / 2**20:.0f} MiB, "
            f"commit cpb {COMMIT_CPB}, library {library}"
        )

    # ------------------------------------------------------------------ GDN layer
    def verify(
        self, layer, mixed_qkv, b, a, output_gate, core_attn_out, attn_metadata
    ) -> bool:
        """QwenGatedDeltaNetAttention._forward_core_decode_spec_post_conv_fused_norm:
        the target's spec-decode GDN step without state writes. Returns False when
        vLLM's kernel is to run instead (check mode, while a CUDA graph is captured)."""
        if self.check and torch.cuda.is_current_stream_capturing():
            return False
        g = self.index[layer.prefix]
        si = attn_metadata.spec_state_indices_tensor
        cu = attn_metadata.spec_query_start_loc
        na = attn_metadata.num_accepted_tokens
        n = attn_metadata.num_spec_decodes
        out = core_attn_out.clone() if self.check else core_attn_out
        torch.ops.uno_sf_verify.gdn_tree7_sf(
            mixed_qkv,
            a,
            b,
            layer.A_log,
            layer.dt_bias,
            si[:n],
            cu[: n + 1],
            na[:n],
            layer.kv_cache[1],
            output_gate,
            layer.norm.weight,
            out,
            layer.head_k_dim**-0.5,
            layer.layer_norm_epsilon,
            layer.norm.activation,
            mixed_qkv.size(0),
            0,
            None,
            None,
            None,
            None,
            self.rec_k[g],
            self.rec_delta[g],
            self.rec_dec[g],
            self.sf_slots[g],
            self.s0[g] if self.check else None,
            0,
            0,
            0,
        )
        self.verifies += 1
        if self.verifies == 1:
            log(
                f"first state-free verify: n={n} rows={mixed_qkv.size(0)} "
                f"width={si.size(1)}"
            )
        if self.check:
            # vLLM's kernel serves; the state-free output is compared with it.
            ops.fused_gdn_decode_post_conv_mtp(
                mixed_qkv=mixed_qkv,
                a=a,
                b=b,
                A_log=layer.A_log,
                dt_bias=layer.dt_bias,
                state_indices=si[:n],
                cu_seqlens=cu[: n + 1],
                num_accepted_tokens=na[:n],
                state=layer.kv_cache[1],
                output_gate=output_gate,
                norm_weight=layer.norm.weight,
                out=core_attn_out,
                scale=layer.head_k_dim**-0.5,
                norm_eps=layer.layer_norm_epsilon,
                output_gate_activation=layer.norm.activation,
            )
            self.stats.out_bad += int((out != core_attn_out).sum())
            self.stats.out_seen += out.numel()
            self.state_indices[g] = si[:n].clone()
        return True

    # --------------------------------------------------------------- model runner hooks
    def begin_execute(self, scheduler_output):
        pass

    def begin_step(self):
        """GPUModelRunner.prepare_inputs, first: only this step's verify may leave
        records for this step's commit."""
        self.sf_slots.zero_()

    def prepare_round(self, input_batch):
        pass

    def after_graph_replay(self, batch_desc):
        pass

    def sample_tree_round(self, runner, hidden_states, input_batch, grammar_output):
        return None  # vLLM samples

    def commit_states(self, input_batch, num_sampled):
        """GPUModelRunner.sample, last: replay the accepted rows of this step's verify
        into the next step's page."""
        n = input_batch.num_reqs
        if n == 0 or input_batch.num_draft_tokens == 0:
            return
        if num_sampled.dtype != torch.int32:
            raise RuntimeError(
                f"state-free verify: num_sampled is {num_sampled.dtype}, the commit "
                "reads int32"
            )
        ptr, stride = self._state_table()
        s0, dst = (self.s0, self.dst) if self.check else (None, None)
        torch.ops.uno_sf_verify.tree_commit_sf(
            self.nohit[:n],
            num_sampled[:n],
            ptr,
            self.sf_slots,
            self.rec_k,
            self.rec_delta,
            self.rec_dec,
            None,
            None,
            None,
            s0,
            dst,
            [stride, n, 0, self.H, self.HV, len(self.layers), self.R, 0, COMMIT_CPB],
        )
        if self.check:
            self._compare(n, num_sampled)

    def _state_table(self):
        """The GDN state pools' addresses in record order and their slot stride; rebuilt
        when vLLM replaces the KV cache (memory profiling)."""
        key = self.layers[0].kv_cache[1].data_ptr()
        if self.state_tables is None or self.state_tables[2] != key:
            pools = [m.kv_cache[1] for m in self.layers]
            if not all(
                p.stride() == pools[0].stride() and p.dtype == torch.float32
                for p in pools
            ):
                raise RuntimeError(
                    "state-free verify: the GDN state pools differ in layout or are "
                    "not fp32"
                )
            ptr = torch.tensor(
                [p.data_ptr() for p in pools],
                dtype=torch.int64,
                device=self.nohit.device,
            )
            self.state_tables = (ptr, pools[0].stride(0), key)
            log(
                f"state table: {len(pools)} layers, pool {tuple(pools[0].shape)}, slot "
                f"stride {pools[0].stride(0)}"
            )
        return self.state_tables[:2]

    def _compare(self, n, num_sampled):
        """Check mode: the commit's result against the page vLLM's kernel left for the
        next step."""
        st = self.stats
        live = self.sf_slots[:, :n, 0] > 0
        for g, layer in enumerate(self.layers):
            pool = layer.kv_cache[1]
            for r in range(n):
                accepted = int(num_sampled[r])
                if accepted <= 0 or not bool(live[g, r]):
                    continue
                page = pool[int(self.state_indices[g][r, accepted - 1])]
                mine = self.dst[g, r]
                diff = (page - mine).abs()
                st.state_bad += int((page != mine).sum())
                st.state_seen += page.numel()
                worst = float(diff.max())
                rel = float(diff.norm() / page.norm().clamp_min(1e-30))
                ulp = (
                    page.view(torch.int32).long() - mine.view(torch.int32).long()
                ).abs()
                st.ulp = [
                    st.ulp[i] + int((ulp <= e).sum()) for i, e in enumerate(_ULP_BOUNDS)
                ] + [st.ulp[-1] + ulp.numel()]
                st.rel_max = max(st.rel_max, rel)
                st.pages.append((g, r, accepted, rel))
                if worst > st.state_max:
                    i = int(diff.argmax())
                    st.state_max = worst
                    st.worst = (
                        g,
                        r,
                        accepted,
                        i,
                        float(page.view(-1)[i]),
                        float(mine.view(-1)[i]),
                        float(page.abs().max()),
                    )
        st.rounds += 1
        if st.rounds == 3:
            by = {}
            for g, r, accepted, rel in st.pages[-len(self.layers) * n :]:
                for key in (f"a{accepted}", f"r{r}", f"g{g // 8 * 8}"):
                    good, total = by.get(key, (0, 0))
                    by[key] = (good + (rel < 1e-5), total + 1)
            log(
                "round 3 pages with rel L2 < 1e-5, by accepted, request, layer group: "
                f"{by}"
            )
        if st.rounds % 10 == 1:
            log(
                f"check round {st.rounds}: out {st.out_bad}/{st.out_seen} differ, "
                f"state {st.state_bad}/"
                f"{st.state_seen} differ, max abs {st.state_max:.3e}, max rel L2 "
                f"{st.rel_max:.3e}, "
                f"ulp<=0,1,4,16,256 of total {st.ulp}, worst (layer, req, accepted, "
                "elem, stock, sf, page max) "
                f"{st.worst}"
            )


_ULP_BOUNDS = (0, 1, 4, 16, 256)


class _CheckStats:
    """Check mode: differences between the state-free pair and vLLM's kernel, so far."""

    def __init__(self):
        self.rounds = 0
        self.out_bad = self.out_seen = 0
        self.state_bad = self.state_seen = 0
        self.state_max = self.rel_max = 0.0
        self.ulp = [0] * (len(_ULP_BOUNDS) + 1)
        self.worst = None
        self.pages = []
