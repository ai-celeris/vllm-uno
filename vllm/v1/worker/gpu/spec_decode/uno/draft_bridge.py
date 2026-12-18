# SPDX-License-Identifier: Apache-2.0
"""Fitted linear bridges over skipped spans of the Uno draft.

    draft_bridge = "LO-HI:<file>[,LO-HI:<file>...]"     (settings.py; uno_config.json:
    "4-35:bridge.safetensors")

Each entry is a span of decoder layers (LO-HI inclusive, or N for one layer) and a
bridge file fitted for exactly that span: a .safetensors file with tensors W (bf16 [H,
H]) and c (fp32 [H]) and metadata lo, exit = HI + 1 (and variant), or a .pt file
{"variant", "lo", "exit", "lam", "val_rel", "W", "c", "V": None}. Paths in
uno_config.json are relative to the checkpoint folder; in VLLM_UNO_DRAFT_BRIDGE they are
absolute. The spans must be disjoint and their union must be exactly draft_skip's
layers; each span's neighbours (LO-1 and HI+1) must run. A bare path, a span that
differs from the skip or from the file, or overlapping / adjacent spans are refused with
an error. For each span lo..hi (exit = hi + 1), before layer `exit` runs, every draft
row (the seed row too) enters it with

    h_out = bf16(fp32(h) + fp32(bf16(h @ W)) + c),     h = the residual stream after
    layer lo-1,

the fit's formula op for op (the fit regressed h_exit - h_lo on [h_lo, 1]). vLLM's
decoder layer takes and returns (hidden_states, residual): the last sublayer's output is
added to the residual by the next RMSNorm, which under fuse_post also adds the LoRA
delta the module before it left pending. So h is the residual output of layer `exit`'s
own input_layernorm(hidden, residual): exactly what a plain skip feeds layer `exit`
(pending delta included); the normalised output of that call is discarded. Layer `exit`
then runs with (h_out, residual=None), the path layer 0 uses. All of it is plain torch
(one bf16 GEMM, a few elementwise kernels), captured in the draft graph.
"""

from __future__ import annotations

import hashlib
import os

import torch
import torch.nn as nn

ENV = "Uno setting draft_bridge (VLLM_UNO_DRAFT_BRIDGE)"


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_env(text: str) -> list[tuple[int, int, str]]:
    """VLLM_UNO_DRAFT_BRIDGE: "LO-HI:/abs/path[,...]" -> [(lo, hi, path)]; raises
    ValueError otherwise."""
    out = []
    for part in filter(None, (p.strip() for p in str(text).split(","))):
        span, sep, path = part.partition(":")
        if not sep:
            raise ValueError(
                f"{ENV} entries must be LO-HI:/abs/path (the span of skipped layers "
                "the bridge replaces, "
                f"then its file); got {part!r} (a bare path is not accepted)"
            )
        if not os.path.isabs(path):
            raise ValueError(
                f"{ENV} entry {part!r}: the bridge file must be an absolute path"
            )
        lo_s, dash, hi_s = span.partition("-")
        if not lo_s.isdigit() or (dash and not hi_s.isdigit()):
            raise ValueError(
                f"{ENV} entry {part!r}: the span must be LO-HI or N (layer indices)"
            )
        lo, hi = int(lo_s), int(hi_s) if dash else int(lo_s)
        if hi < lo:
            raise ValueError(f"{ENV} entry {part!r}: HI < LO")
        out.append((lo, hi, path))
    if not out:
        raise ValueError(f"{ENV} is set but names no LO-HI:/abs/path entry")
    return out


def check_spans(spans, skip) -> None:
    """Disjoint spans whose union is exactly the skip; this op also needs each span's
    neighbours to run."""
    skip = frozenset(int(x) for x in skip)
    sets = [set(range(lo, hi + 1)) for lo, hi, _ in spans]
    union = set().union(*sets)
    if sum(len(x) for x in sets) != len(union):
        raise ValueError(f"{ENV}: the bridge spans overlap")
    if union != skip:
        raise ValueError(
            f"{ENV}: the bridge spans cover layers {sorted(union)} but draft_skip "
            "skips "
            f"{sorted(skip)}; they must be exactly equal"
        )
    for lo, hi, _ in spans:
        if lo - 1 in union or hi + 1 in union:
            raise ValueError(
                f"{ENV}: span {lo}-{hi} touches another span; each span's neighbouring "
                "layers must run "
                f"(this op does not chain bridges)"
            )


def check_span(lo: int, exit_: int, n_layers: int, skip) -> None:
    """The bridge maps h_lo (after layer lo-1) to h_exit (before layer exit): lo..exit-1
    skipped, lo-1 and exit run."""
    skip = frozenset(int(x) for x in skip)
    if not (0 <= lo < exit_ < n_layers):
        raise ValueError(
            f"draft bridge span lo={lo}, exit={exit_} must satisfy 0 <= lo < exit < "
            f"{n_layers} layers"
        )
    missing = sorted(set(range(lo, exit_)) - skip)
    if missing:
        raise ValueError(
            f"draft bridge over layers {lo}-{exit_ - 1}: draft_skip must skip them; "
            f"{missing} are not skipped"
        )
    if lo > 0 and lo - 1 in skip:
        raise ValueError(
            f"draft bridge starts after layer {lo - 1}, which draft_skip skips: the "
            "map was "
            f"fitted on the residual after it"
        )
    if exit_ in skip:
        raise ValueError(f"draft bridge enters layer {exit_}, which draft_skip skips")


def _read(path: str) -> dict:
    """A bridge file's tensors and fields: .safetensors (W, c; lo, exit, variant in the
    metadata) or .pt."""
    if path.endswith(".safetensors"):
        from safetensors import safe_open

        with safe_open(path, framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            state = {key: f.get_tensor(key) for key in f.keys()}  # noqa: SIM118
        for key in ("lo", "exit"):
            if key in meta:
                state[key] = int(meta[key])
        state["variant"] = meta.get("variant")
        return state
    return torch.load(path, map_location="cpu", weights_only=True)


class DraftBridge(nn.Module):
    def __init__(
        self,
        weight: torch.Tensor,
        bias: torch.Tensor,
        lo: int,
        exit_: int,
        info: dict | None = None,
    ):
        super().__init__()
        if weight.dim() != 2 or weight.shape[0] != weight.shape[1]:
            raise ValueError(
                f"draft bridge W must be square [H, H]; got {tuple(weight.shape)}"
            )
        if bias.shape != (weight.shape[1],) or bias.dtype != torch.float32:
            raise ValueError(
                f"draft bridge c must be fp32 [{weight.shape[1]}]; got {bias.dtype} "
                f"{tuple(bias.shape)}"
            )
        # [H_in, H_out]: h @ W
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.register_buffer("bias", bias, persistent=False)
        self.lo, self.exit = int(lo), int(exit_)
        self.info = dict(info or {})

    @classmethod
    def load(cls, path: str, layers, skip, device, dtype, span=None) -> DraftBridge:
        if not path or not os.path.isabs(path):
            raise ValueError(
                f"{ENV}: the bridge file must be an absolute path; got {path!r}"
            )
        state = _read(path)
        for key in ("lo", "exit", "W", "c"):
            if key not in state:
                raise ValueError(f"{path}: not a bridge file (no '{key}')")
        if state.get("V") is not None:
            raise ValueError(
                f"{path}: variant {state.get('variant')!r} also maps layer lo-1's MLP "
                "output (V); "
                "this op serves h @ W + c bridges only"
            )
        hidden = int(layers[0].input_layernorm.weight.shape[0])
        W, c = state["W"], state["c"]
        if W.dtype != torch.bfloat16 or tuple(W.shape) != (hidden, hidden):
            raise ValueError(
                f"{path}: W must be bf16 [{hidden}, {hidden}]; got {W.dtype} "
                f"{tuple(W.shape)}"
            )
        if dtype != torch.bfloat16:
            raise ValueError(
                f"the draft bridge is served in bf16, the model dtype is {dtype}"
            )
        if c.dtype != torch.float32 or tuple(c.shape) != (hidden,):
            raise ValueError(
                f"{path}: c must be fp32 [{hidden}]; got {c.dtype} {tuple(c.shape)}"
            )
        lo, exit_ = int(state["lo"]), int(state["exit"])
        if span is not None and (int(span[0]), int(span[1]) + 1) != (lo, exit_):
            raise ValueError(
                f"{ENV}: span {span[0]}-{span[1]} but {path} was fitted for layers "
                f"{lo}-{exit_ - 1} "
                f"(h_{lo} -> h_{exit_})"
            )
        check_span(lo, exit_, len(layers), skip)
        info = dict(
            path=path,
            sha256=sha256_file(path),
            variant=state.get("variant"),
            lam=state.get("lam"),
            val_rel=state.get("val_rel"),
            lo=lo,
            exit=exit_,
            skipped=f"{lo}-{exit_ - 1}",
        )
        return cls(W.to(device=device), c.to(device=device), lo, exit_, info)

    def describe(self) -> str:
        i = self.info
        lam = f"lambda {i['lam']}, " if i.get("lam") is not None else ""
        return (
            f"layers {self.lo}-{self.exit - 1} -> layer {self.exit} by h + h @ W + c "
            f"({lam}{self.weight.numel()} new elements, file "
            f"{i.get('path')} sha256 "
            f"{str(i.get('sha256'))[:12]})"
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        d = torch.mm(h, self.weight)
        return (h.float() + d.float() + self.bias).to(h.dtype)

    def enter(
        self,
        layer: nn.Module,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ):
        """(hidden, residual) after layer lo-1 -> (h_out, None) for layer `exit`."""
        if residual is None:
            h = hidden_states
        else:
            _, h = layer.input_layernorm(hidden_states, residual)
        return self(h), None


def load_all(text: str, layers, skip, device, dtype) -> dict[int, DraftBridge]:
    """VLLM_UNO_DRAFT_BRIDGE's value -> {exit layer: DraftBridge}, every contract and
    file check applied."""
    spans = parse_env(text)
    check_spans(spans, skip)
    out: dict[int, DraftBridge] = {}
    for lo, hi, path in spans:
        b = DraftBridge.load(path, layers, skip, device, dtype, span=(lo, hi))
        out[b.exit] = b
    return out
