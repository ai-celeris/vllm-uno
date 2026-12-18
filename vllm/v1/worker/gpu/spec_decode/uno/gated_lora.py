# SPDX-License-Identifier: Apache-2.0
"""Row-gated dense LoRA for the Uno draft forward.

Uno's draft runs the target model with a LoRA on the noise rows and the
original weights on the seed row. The delta is added by forward hooks that are
installed only while the draft forward is traced into its CUDA graph, so the
target's modules, compiled forward and graphs never see it.

Math, per adapted projection, as in training:
    y += row_mask * scale * (x.float() @ A^T) @ B^T
Projections that vLLM packs into one module (q/k/v, gate/up, qkv/z) are
concatenated along the rank axis so each module costs two GEMMs.

Two ways to run it. With `dtype=None` the delta is computed in fp32 exactly as
in training and cast back, about six small kernels per module. With a dtype
(the model's), the matrices live in that dtype and the delta is three kernels:
a GEMM, the row mask, and an in-place addmm.

`draft_base` swaps the base projection as well, for the draft forward only: it
maps a weight to a function computing the linear output from a cheaper copy of
it (see draft_weights.py). Every draft row then reads the cheaper copy, the
seed row included, so this trades acceptance for the bytes the draft forward
has to read; the verify forward is never affected. With `fold`, A is appended
to that weight as extra output channels, so the base GEMM also produces the
LoRA's hidden and the delta costs one addmm. With `block` (rows per request),
a batch of one request adds the delta to its noise rows directly instead of
masking the seed row out. A batch of more than `max_rows` rows reads the
module's own weight: a low-bit kernel decodes per row and loses to the dense
GEMM once the batch is large.

A merged draft (`merge`, the setting merge_lora) has B @ A folded into its
draft weights, so every draft row, the seed row included, reads W + BA and no
delta is added; its MLP activation runs as one LoRA-free kernel
(uno_fusedm::silu_mul) unless merged_kernels leaves act out. Its draft weights
are the checkpoint's: precomputed 4-bit pieces of W + BA (merged-int4), or the
merged bf16 weights themselves (`merged_weights`, merged-bf16), which the draft
base reads in place of the module's weight.
"""

import json
import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn as nn

from vllm.v1.worker.gpu.spec_decode.uno import envs, gdn_draft
from vllm.v1.worker.gpu.spec_decode.uno.kernel_libs import kernel_path

# adapter projection -> (vLLM module path inside a decoder layer, slice index in that
# module)
_MODULES = {
    "linear_attn.in_proj_qkv": ("linear_attn.in_proj_qkvz", 0),
    "linear_attn.out_proj": ("linear_attn.out_proj", 0),
    "self_attn.q_proj": ("self_attn.qkv_proj", 0),
    "self_attn.k_proj": ("self_attn.qkv_proj", 1),
    "self_attn.v_proj": ("self_attn.qkv_proj", 2),
    "self_attn.o_proj": ("self_attn.o_proj", 0),
    "mlp.gate_proj": ("mlp.gate_up_proj", 0),
    "mlp.up_proj": ("mlp.gate_up_proj", 1),
    "mlp.down_proj": ("mlp.down_proj", 0),
}
_KEY = re.compile(r"^model\.layers\.(\d+)\.(.+)\.([AB])$")
# VLLM_UNO_FUSE_POST: which kernel after the module adds its LoRA delta.
# order of a decoder layer's adapted projections in its forward (fused consumers run
# right after each)
_FORWARD_RANK = {
    "linear_attn.in_proj_qkvz": 0,
    "self_attn.qkv_proj": 0,
    "linear_attn.out_proj": 1,
    "self_attn.o_proj": 1,
    "mlp.gate_up_proj": 2,
    "mlp.down_proj": 3,
}
_FUSE_KIND = {
    "mlp.gate_up_proj": "act",
    "mlp.down_proj": "norm",
    "linear_attn.out_proj": "norm",
    "self_attn.o_proj": "norm",
}
# VLLM_UNO_FUSE_POST: the most draft rows (8 requests of 16) whose LoRA delta a module
# leaves to the next kernel. Up to one 16-row tile the uno_fused kernels add it, above
# that their multi-tile versions in uno_fusedn.
FUSED_LORA_MAX_ROWS = 128
FUSED_TILE_ROWS = 16


def silu_tiles_per_cta(rows: int) -> int:
    """16-row tiles per CTA of uno_fusedn::silu_mul_lora_n: two from 8 tiles (128 rows)
    on, else one."""
    return 2 if (rows + FUSED_TILE_ROWS - 1) // FUSED_TILE_ROWS >= 8 else 1


def load_uno_adapter(path: str) -> tuple[dict[str, torch.Tensor], float]:
    """Return the adapter state dict and its alpha / rank scale.

    The scale is read from the sidecar `<path stem>.json`: loading an adapter
    at the wrong scale degrades acceptance silently.
    """
    adapter = Path(path)
    scale = float(json.loads(adapter.with_suffix(".json").read_text())["scale"])
    if adapter.suffix == ".safetensors":
        from safetensors.torch import load_file

        state = load_file(str(adapter))
    else:
        state = torch.load(adapter, map_location="cpu", weights_only=True)
    return state, scale


class GatedLoRA:
    def __init__(
        self,
        layers: nn.ModuleList,
        state: dict[str, torch.Tensor],
        scale: float,
        row_mask: torch.Tensor,
        device: torch.device,
        dtype: torch.dtype | None = None,
        draft_base: Callable[[torch.Tensor], Callable[[torch.Tensor], torch.Tensor]]
        | None = None,
        fold: bool = False,
        block: int | None = None,
        max_rows: int | None = None,
        merge: bool = False,
        fold_ba: bool = False,
        precomputed: dict | None = None,
        packed_base: Callable | None = None,
        large_base: Callable | None = None,
        fuse_post: bool = False,
        merged_weights: dict | None = None,
    ):
        if draft_base is not None and dtype is None:
            raise ValueError(
                "A draft-only base needs the LoRA delta in the model dtype; pass dtype."
            )
        if fold and draft_base is None:
            raise ValueError("Folding A into the base weight needs a draft-only base.")
        if (merge or fold_ba) and draft_base is None:
            raise ValueError(
                "Merging the LoRA or folding in_proj_ba needs a draft-only base."
            )
        if merge and fold:
            raise ValueError("A merged LoRA has no A to fold.")
        if fuse_post and not fold:
            raise ValueError(
                "Fusing the LoRA delta into the next kernel needs A folded into the "
                "draft weight."
            )
        # Precomputed draft weights may be merged ones (merge: the GPTQ of W + scale * B
        # @ A, pieces w / ba).
        if precomputed is not None and (packed_base is None or draft_base is None):
            raise ValueError(
                "Precomputed draft weights need a draft base and a packed_base."
            )
        if merged_weights is not None and (not merge or state):
            raise ValueError(
                "Merged weights replace the adapter: they need merge and no adapter "
                "state."
            )
        grouped: dict[tuple[int, str], dict[int, dict[str, torch.Tensor]]] = {}
        for layer, path in merged_weights or {}:
            grouped[(layer, path)] = {}
        for key, tensor in state.items():
            match = _KEY.match(key)
            if match is None:
                raise ValueError(f"Unexpected Uno adapter key: {key}")
            layer, name, side = int(match.group(1)), match.group(2), match.group(3)
            if name not in _MODULES:
                raise ValueError(
                    f"Uno adapter targets an unsupported projection: {name}"
                )
            path, slot = _MODULES[name]
            grouped.setdefault((layer, path), {}).setdefault(slot, {})[side] = tensor

        self.row_mask = row_mask
        self.merge = merge
        self.fold_ba = fold_ba
        # in_proj_ba module -> its output from the in_proj_qkvz GEMM of the same layer
        # (VLLM_UNO_FOLD_BA)
        self._ba_stash: dict[int, torch.Tensor | None] = {}
        self._ba_forwards: list[tuple[nn.Module, object]] = []
        self.block = block
        self.max_rows = max_rows
        self.fired = 0
        # fuse_post (VLLM_UNO_FUSE_POST): at up to FUSED_LORA_MAX_ROWS rows, gate_up /
        # down / out_proj / o_proj leave their delta (kind, h, B_t) here and the next
        # kernel adds it (uno_fused / uno_fusedn ops): the MLP's activation for "act",
        # the next RMSNorm for "norm" (draft_norms.py).
        self.fuse_post = fuse_post
        # VLLM_UNO_FUSE_PDL=0 launches the fused kernels without programmatic dependent
        # launch
        self.fuse_pdl = envs.fuse_pdl()
        # VLLM_UNO_FUSE_PREFETCH=1: each fused kernel prefetches the next fused kernel's
        # B into L2 (evict_last)
        self.fuse_prefetch = envs.fuse_prefetch()
        self._fused_seq: list[tuple[int, int, torch.Tensor]] = []
        self._next_b: dict[int, torch.Tensor] = {}
        self.pending: tuple[str, torch.Tensor, torch.Tensor] | None = None
        self.fused_pushed = 0
        self.fused_popped = 0
        self._act_forwards: list[tuple[nn.Module, object]] = []
        # VLLM_UNO_FUSE_CONV=1: in_proj_qkvz's delta goes to the GDN layer's draft
        # convolution (gdn_draft.draft_conv), when that layer's forward will take the
        # path that adds it.
        self._draft_conv = None
        if fuse_post and envs.fuse_conv():
            gdn_draft.set_conv_lora_source(self)
            self._draft_conv = gdn_draft
        self._hooks: list[tuple[nn.Module, object]] = []
        self._forwards: list[tuple[nn.Module, object]] = []
        for (layer, path), slices in sorted(grouped.items()):
            module = layers[layer].get_submodule(path)
            a = b_t = None
            if merged_weights is None:
                if sorted(slices) != list(range(len(slices))):
                    raise ValueError(
                        f"Uno adapter must cover layer {layer} {path} from its first "
                        f"slice; got slices {sorted(slices)}"
                    )
                a_cat = torch.cat(
                    [slices[i]["A"].float() for i in range(len(slices))], dim=0
                )
                b_cat = torch.block_diag(
                    *[slices[i]["B"].float() * scale for i in range(len(slices))]
                )
                if dtype is None:
                    self._hooks.append(
                        (module, self._make_hook(a_cat.to(device), b_cat.to(device)))
                    )
                    continue
                a = a_cat.to(device=device, dtype=dtype)
                b_t = b_cat.to(device=device, dtype=dtype).t().contiguous()
                if draft_base is None:
                    self._hooks.append((module, self._make_fused_hook(a, b_t)))
                    continue
            if getattr(module, "bias", None) is not None:
                raise ValueError(
                    f"A draft-only base needs a bias-free projection; layer {layer} "
                    f"{path} has a bias."
                )
            weight = module.weight.detach()
            if merged_weights is not None:
                # the checkpoint's own W + BA
                weight_for_base = self._merged_weight(
                    layer, path, merged_weights[(layer, path)], weight, device
                )
            elif merge:
                # The LoRA folded into the weight itself: every draft row, the seed row
                # too, reads W + BA.
                merged = weight.float().clone()
                merged[: b_t.shape[1]] += b_t.float().t() @ a.float()
                weight_for_base = merged.to(weight.dtype)
                del merged
            else:
                weight_for_base = weight
            pieces = [weight_for_base] + ([a.to(weight.dtype)] if fold else [])
            ba_module = None
            if fold_ba and path == "linear_attn.in_proj_qkvz":
                ba_module = layers[layer].get_submodule("linear_attn.in_proj_ba")
                if getattr(ba_module, "bias", None) is not None:
                    raise ValueError("VLLM_UNO_FOLD_BA needs a bias-free in_proj_ba.")
                pieces.append(ba_module.weight.detach().to(weight.dtype))
            if precomputed is not None:
                names = (
                    ["w"]
                    + (["a"] if fold else [])
                    + (["ba"] if ba_module is not None else [])
                )
                entry = precomputed[f"{layer}.{path}"]
                packed = torch.cat([entry[n][0] for n in names], dim=1).to(device)
                scales_p = torch.cat([entry[n][1] for n in names], dim=1).to(
                    device=device, dtype=weight.dtype
                )
                rows_expected = sum(p.shape[0] for p in pieces)
                if packed.shape != (weight.shape[1] // 8, rows_expected):
                    raise ValueError(
                        f"precomputed draft weight for layer {layer} {path} has shape "
                        f"{tuple(packed.shape)}, "
                        f"expected {(weight.shape[1] // 8, rows_expected)}"
                    )
                base = packed_base(packed, scales_p)
                del packed, scales_p
            else:
                base = draft_base(
                    torch.cat(pieces, dim=0) if len(pieces) > 1 else weight_for_base
                )
            large = None
            if large_base is not None:
                # a merged draft's large-row copy reads W + BA too, not W
                large_pieces = (
                    [weight_for_base if merge else weight]
                    + ([a.to(weight.dtype)] if fold else [])
                    + (
                        [ba_module.weight.detach().to(weight.dtype)]
                        if ba_module is not None
                        else []
                    )
                )
                large = large_base(
                    torch.cat(large_pieces, dim=0)
                    if len(large_pieces) > 1
                    else large_pieces[0]
                )
                del large_pieces
            del weight_for_base, pieces
            fuse = _FUSE_KIND.get(path) if fuse_post else None
            gdn = None
            if (
                fuse_post
                and path == "linear_attn.in_proj_qkvz"
                and self._draft_conv is not None
            ):
                fuse, gdn = "conv", layers[layer].linear_attn
            # the fused kernels take rank 128 (down / out_proj / o_proj) and gate_up's
            # stacked 2 x 128
            if fuse is not None and (
                b_t is None or b_t.shape[0] != (256 if fuse == "act" else 128)
            ):
                fuse = None
            self._forwards.append(
                (
                    module,
                    self._make_forward(
                        module,
                        base,
                        fold,
                        a,
                        b_t,
                        ba_module=ba_module,
                        large=large,
                        fuse=fuse,
                        gdn=gdn,
                    ),
                )
            )
            if fuse is not None:
                self._fused_seq.append((layer, _FORWARD_RANK.get(path, 9), b_t))
            if fuse == "act":
                act_fn = layers[layer].mlp.act_fn
                self._act_forwards.append((act_fn, self._make_act_forward(act_fn)))
            if ba_module is not None:
                self._ba_forwards.append((ba_module, self._make_ba_forward(ba_module)))
            if merge and path == "mlp.gate_up_proj" and envs.merged_kernel("act"):
                # the merged draft's MLP activation: uno_fusedm::silu_mul (no LoRA,
                # PDL-launched)
                act_fn = layers[layer].mlp.act_fn
                self._act_forwards.append(
                    (act_fn, self._make_act_forward_merged(act_fn))
                )
        self.num_modules = len(self._hooks) + len(self._forwards)
        seq = [b for _, _, b in sorted(self._fused_seq, key=lambda e: (e[0], e[1]))]
        self._next_b = {id(seq[i]): seq[i + 1] for i in range(len(seq) - 1)}
        # adapted modules per decoder layer, for a draft that skips layers
        # (VLLM_UNO_DRAFT_SKIP)
        self.modules_per_layer: dict[int, int] = {}
        for layer, _path in grouped:
            self.modules_per_layer[layer] = self.modules_per_layer.get(layer, 0) + 1

    @staticmethod
    def _merged_weight(
        layer: int, path: str, merged, weight: torch.Tensor, device
    ) -> torch.Tensor:
        """A merged-bf16 checkpoint's W + BA for one module, checked against the
        target's own weight: same shape and dtype, the rows the LoRA never adapted
        (in_proj_z) bit for bit."""
        tensor, unadapted = merged
        if tuple(tensor.shape) != tuple(weight.shape) or tensor.dtype != weight.dtype:
            raise ValueError(
                f"merged weight of layer {layer} {path} is {tensor.dtype} "
                f"{tuple(tensor.shape)}; the "
                f"target's is {weight.dtype} {tuple(weight.shape)}"
            )
        tensor = tensor.to(device)
        if unadapted is not None and not torch.equal(
            tensor[unadapted], weight[unadapted]
        ):
            raise ValueError(
                f"merged weight of layer {layer} {path}: rows "
                f"{unadapted.start}-{unadapted.stop - 1}, "
                "which the LoRA does not adapt, differ from the target's: not a "
                "checkpoint of this target"
            )
        return tensor

    def _make_hook(self, a: torch.Tensor, b: torch.Tensor):
        def hook(module, args, output):
            out = output[0] if isinstance(output, tuple) else output
            x = args[0]
            hidden = (
                torch.nn.functional.linear(x.float(), a) * self.row_mask[: x.shape[0]]
            )
            out[:, : b.shape[0]] += torch.nn.functional.linear(hidden, b).to(out.dtype)
            self.fired += 1

        return hook

    def _make_fused_hook(self, a: torch.Tensor, b_t: torch.Tensor):
        def hook(module, args, output):
            out = output[0] if isinstance(output, tuple) else output
            x = args[0]
            hidden = torch.nn.functional.linear(x, a) * self.row_mask[: x.shape[0]]
            out[:, : b_t.shape[1]].addmm_(hidden, b_t)
            self.fired += 1

        return hook

    def _make_ba_forward(self, ba_module: nn.Module):
        with_bias = getattr(ba_module, "return_bias", True)
        own_forward = type(ba_module).forward
        key = id(ba_module)

        def forward(x):
            stashed = self._ba_stash.get(key)
            self._ba_stash[key] = None
            if stashed is None:
                return own_forward(ba_module, x)
            return (stashed, None) if with_bias else stashed

        return forward

    def _make_act_forward(self, act_fn: nn.Module):
        own_forward = type(act_fn).forward

        def forward(x):
            pending = self.pending
            if pending is None or pending[0] != "act":
                return own_forward(act_fn, x)
            self.pending = None
            self.fused_popped += 1
            if x.shape[0] <= FUSED_TILE_ROWS:
                return torch.ops.uno_fused.silu_mul_lora(
                    x,
                    pending[1],
                    pending[2],
                    self.row_mask,
                    self.fuse_pdl,
                    self.next_b(pending[2]),
                )
            return torch.ops.uno_fusedn.silu_mul_lora_n(
                x,
                pending[1],
                pending[2],
                self.row_mask,
                self.fuse_pdl,
                self.next_b(pending[2]),
                silu_tiles_per_cta(x.shape[0]),
            )

        return forward

    def _make_act_forward_merged(self, act_fn: nn.Module):
        # silu(g) * u for the merged draft (library uno_fusedm), launched with
        # programmatic dependent launch
        if not hasattr(torch.ops, "uno_fusedm") or not hasattr(
            torch.ops.uno_fusedm, "silu_mul"
        ):
            torch.ops.load_library(kernel_path("uno_fusedm"))
        own_forward = type(act_fn).forward
        pdl = self.fuse_pdl

        def forward(x):
            if (
                x.dim() != 2
                or x.dtype != torch.bfloat16
                or x.stride(1) != 1
                or x.stride(0) % 4
            ):
                return own_forward(act_fn, x)
            return torch.ops.uno_fusedm.silu_mul(x, pdl)

        return forward

    def next_b(self, b_t: torch.Tensor) -> torch.Tensor | None:
        """The B of the fused kernel after the one adding `b_t`'s delta, to prefetch
        (VLLM_UNO_FUSE_PREFETCH)."""
        return self._next_b.get(id(b_t)) if self.fuse_prefetch else None

    def pop_norm(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        """The pending delta for an RMSNorm with a residual, if the module before it
        left one."""
        pending = self.pending
        if pending is None or pending[0] != "norm":
            return None
        self.pending = None
        self.fused_popped += 1
        return pending[1], pending[2]

    def _make_forward(
        self,
        module: nn.Module,
        base,
        fold: bool,
        a: torch.Tensor,
        b_t: torch.Tensor,
        ba_module: nn.Module | None = None,
        large=None,
        fuse: str | None = None,
        gdn: nn.Module | None = None,
    ):
        # vLLM's linear layers return (output, bias) unless return_bias is off.
        with_bias = getattr(module, "return_bias", True)
        own_forward = type(module).forward
        width = module.weight.shape[0]
        rank, cols = b_t.shape if b_t is not None else (0, width)
        merge = self.merge
        ba_start = width + (rank if fold else 0)
        ba_width = ba_module.weight.shape[0] if ba_module is not None else 0
        ba_key = id(ba_module) if ba_module is not None else None

        def fuses(rows):
            """Whether the next kernel adds this forward's delta (fuse_post, and the
            consumer can take it)."""
            return (
                fuse is not None
                and rows <= FUSED_LORA_MAX_ROWS
                and (fuse != "conv" or self._draft_conv.conv_fusable(gdn))
            )

        def leave_pending(hidden):
            if self.pending is not None:
                raise RuntimeError(
                    "Uno fused LoRA: a pending delta was never consumed."
                )
            self.pending = (fuse, hidden, b_t)
            self.fused_pushed += 1

        def forward(x):
            rows = x.shape[0]
            self.fired += 1
            if self.max_rows is not None and rows > self.max_rows and large is None:
                if ba_key is not None:
                    self._ba_stash[ba_key] = None
                result = own_forward(module, x)
                out = result[0] if with_bias else result
                if fuses(rows):
                    # the module's own weight: the delta's hidden is x @ A^T, unmasked
                    # as on the folded path
                    leave_pending(torch.nn.functional.linear(x, a))
                    return result
                hidden = torch.nn.functional.linear(x, a) * self.row_mask[:rows]
                out[:, :cols].addmm_(hidden, b_t)
                return result
            out = (
                large(x)
                if (
                    large is not None
                    and self.max_rows is not None
                    and rows > self.max_rows
                )
                else base(x)
            )
            if ba_key is not None:
                self._ba_stash[ba_key] = out[:, ba_start : ba_start + ba_width]
            if merge:
                out = out[:, :width]
                return (out, None) if with_bias else out
            # Folded: the columns past the module's own are x @ A^T, then
            # whatever the base pads its output with.
            hidden = (
                out[:, width : width + rank]
                if fold
                else torch.nn.functional.linear(x, a)
            )
            out = out[:, :width]
            if fuses(rows):
                leave_pending(hidden)
                return (out, None) if with_bias else out
            if self.block is not None and rows < 2 * self.block:
                # One request: row 0 is its seed row, the rest noise or padding.
                out[1:, :cols].addmm_(hidden[1:], b_t)
            else:
                out[:, :cols].addmm_(hidden * self.row_mask[:rows], b_t)
            return (out, None) if with_bias else out

        return forward

    @contextmanager
    def active(self) -> Iterator[None]:
        handles = [module.register_forward_hook(hook) for module, hook in self._hooks]
        for module, forward in self._forwards:
            module.forward = forward
        for module, forward in self._ba_forwards:
            module.forward = forward
        for module, forward in self._act_forwards:
            module.forward = forward
        self._ba_stash.clear()
        self.fired = 0
        self.pending = None
        self.fused_pushed = self.fused_popped = 0
        try:
            yield
        finally:
            for handle in handles:
                handle.remove()
            for module, _ in self._forwards:
                del module.forward
            for module, _ in self._ba_forwards:
                del module.forward
            for module, _ in self._act_forwards:
                del module.forward
            self._ba_stash.clear()

    def check_all_fired(self, skipped: frozenset = frozenset()) -> None:
        """Every adapted module must have run exactly once in the last forward.

        A module that the model reaches without calling it (a fused path that
        reads `.weight` directly) would drop its delta without any error.
        """
        expected = self.num_modules - sum(
            self.modules_per_layer.get(layer, 0) for layer in skipped
        )
        if self.fired != expected:
            raise RuntimeError(
                f"Uno LoRA reached {self.fired} of {expected} adapted "
                "modules in the draft forward."
            )
        if self.pending is not None or self.fused_popped != self.fused_pushed:
            raise RuntimeError(
                f"Uno fused LoRA: {self.fused_pushed} deltas left for the next kernel, "
                f"{self.fused_popped} added."
            )
