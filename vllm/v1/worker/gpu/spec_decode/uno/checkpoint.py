# SPDX-License-Identifier: Apache-2.0
"""The Uno draft checkpoint: what speculative_config["model"] names.

A Hugging Face repository id or a local folder holding uno_config.json:

    {
      "format": 1,
      "layout": "lora" | "merged-int4" | "merged-bf16",
      "adapter": "adapter.safetensors",          (lora, merged-int4) the LoRA, its scale
      in adapter.json next to it "weights": "model.safetensors.index.json",
      (merged-bf16) the merged weights of the layers the draft runs
      "settings": {...},                         the speculator settings this draft is
      served with (settings.py);
                                                 file names in them are relative to the
                                                 folder
      ...                                        anything else describes the checkpoint
      and is not read
    }

  lora         a row-gated LoRA on the target (Uno-Full): rows 2..K of a draft block run
               W + scale * B @ A.
  merged-int4  B @ A merged into 4-bit draft weights of the layers the draft runs
               (Uno-Half): the setting draft_gptq names them (draft-int4.safetensors).
               The adapter is kept: the copy read above draft_weights_max_rows rows
               (draft_large) is built from W + BA at load.
  merged-bf16  the merged bf16 weights W + scale * B @ A themselves, keyed as in the
               target's checkpoint (model.language_model.layers.{i}.{module}.weight,
               sharded with an index): the draft reads them in place of the target's for
               every adapted projection.

A bare adapter file (.pt or .safetensors with its <stem>.json, which gives the scale) is
accepted as before; its settings then come from the code defaults and the environment
only.
"""

import json
import os
import re
from pathlib import Path

import torch

CONFIG = "uno_config.json"
FORMAT = 1
LAYOUTS = ("lora", "merged-int4", "merged-bf16")

# vLLM module (inside a decoder layer) -> the target checkpoint's projections packed
# into it, in order
PACKED = {
    "linear_attn.in_proj_qkvz": ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z"),
    "linear_attn.out_proj": ("linear_attn.out_proj",),
    "self_attn.qkv_proj": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
    "self_attn.o_proj": ("self_attn.o_proj",),
    "mlp.gate_up_proj": ("mlp.gate_proj", "mlp.up_proj"),
    "mlp.down_proj": ("mlp.down_proj",),
}
# projections a merged checkpoint carries but the LoRA never adapted: they must equal
# the target's
UNADAPTED = {"linear_attn.in_proj_z"}
_WEIGHT_KEY = re.compile(r"^(?:.*\.)?layers\.(\d+)\.(.+)\.weight$")


def _local(model: str, revision: str | None) -> Path:
    path = Path(model).expanduser()
    if path.exists():
        return path.resolve()
    if model.startswith(("/", ".", "~")) or model.count("/") != 1:
        raise FileNotFoundError(
            f"Uno draft checkpoint {model!r}: no such file or folder, and not a "
            "Hugging Face "
            "repository id"
        )
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model, revision=revision))


def open_checkpoint(model: str, revision: str | None = None) -> dict:
    """The checkpoint's description: {source, path, folder, config, layout, adapter,
    weights, settings} (plain data: it travels to the engine processes in the
    speculative config)."""
    path = _local(model, revision)
    if path.is_file():
        if path.suffix not in (".pt", ".safetensors"):
            raise ValueError(
                f"Uno draft checkpoint {path}: an adapter file is .pt or .safetensors"
            )
        return dict(
            source=model,
            path=str(path),
            folder=False,
            config=None,
            layout="lora",
            adapter=str(path),
            weights=None,
            settings={},
        )
    config = path / CONFIG
    if not config.is_file():
        raise ValueError(f"Uno draft checkpoint {path}: no {CONFIG}")
    cfg = json.loads(config.read_text())
    if cfg.get("format") != FORMAT:
        raise ValueError(
            f"{config}: format {cfg.get('format')!r}, this vLLM reads format {FORMAT} "
            '("format", '
            '"layout", "settings")'
        )
    layout = cfg.get("layout")
    if layout not in LAYOUTS:
        raise ValueError(f"{config}: layout {layout!r}, one of {LAYOUTS}")
    settings = cfg.get("settings") or {}
    if not isinstance(settings, dict):
        raise ValueError(f"{config}: settings must be an object")

    def member(key: str) -> str | None:
        name = cfg.get(key)
        if name is None:
            return None
        file = path / name
        if not file.is_file():
            raise ValueError(
                f"{config}: {key} {name!r} is not a file of the checkpoint"
            )
        return str(file)

    adapter, weights = member("adapter"), member("weights")
    if layout in ("lora", "merged-int4") and adapter is None:
        raise ValueError(f'{config}: layout {layout} needs "adapter"')
    if layout == "merged-bf16" and weights is None:
        raise ValueError(
            f'{config}: layout merged-bf16 needs "weights" (the index of the merged '
            "weights)"
        )
    return dict(
        source=model,
        path=str(path),
        folder=True,
        config=str(config),
        layout=layout,
        adapter=adapter,
        weights=weights,
        settings=settings,
    )


def check_layout(ckpt: dict, values: dict) -> None:
    """The settings a layout cannot do without (after the explicit overrides)."""
    layout, where = ckpt["layout"], ckpt.get("config") or ckpt["path"]
    if layout == "merged-int4" and not (
        values["merge_lora"]
        and values["draft_weights"] == "int4"
        and values["draft_gptq"]
    ):
        raise ValueError(
            f"{where}: a merged-int4 checkpoint is served with merge_lora, "
            "draft_weights int4 and its "
            "draft_gptq weights"
        )
    if layout == "merged-bf16" and not (
        values["merge_lora"] and values["draft_weights"] == "bf16"
    ):
        raise ValueError(
            f"{where}: a merged-bf16 checkpoint is served with merge_lora and "
            "draft_weights bf16"
        )
    if values["draft_weights"] == "bf16" and layout != "merged-bf16":
        raise ValueError(
            f"{where}: draft_weights bf16 reads a merged-bf16 checkpoint's weights; "
            f"this one is {layout}"
        )


def load_draft_int4(path: str) -> dict:
    """Precomputed 4-bit draft weights -> {"{layer}.{module}": {piece: (qweight int32
    [K/8, N], scales [K/128, N])}}.

    .safetensors: keys {layer}.{module}.{piece}.{qweight|scales}. .pt: the "modules"
    entry, already in that form."""
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file

        out: dict = {}
        for key, tensor in load_file(path).items():
            module, piece, which = key.rsplit(".", 2)
            if which not in ("qweight", "scales"):
                raise ValueError(f"{path}: unexpected key {key}")
            out.setdefault(module, {}).setdefault(piece, {})[which] = tensor
        return {
            m: {p: (t["qweight"], t["scales"]) for p, t in pieces.items()}
            for m, pieces in out.items()
        }
    return torch.load(path, map_location="cpu", weights_only=True)["modules"]


def load_merged_weights(
    index_path: str, layers: set[int]
) -> dict[tuple[int, str], tuple[torch.Tensor, slice | None]]:
    """A merged-bf16 checkpoint -> {(layer, vLLM module): (packed weight, its rows the
    LoRA never adapted or None)} for the given layers: the module's projections
    concatenated in vLLM's order (PACKED), on the CPU."""
    from safetensors import safe_open

    index = json.loads(Path(index_path).read_text())["weight_map"]
    folder = Path(index_path).parent
    where: dict[tuple[int, str], tuple[str, str]] = {}
    for key, shard in index.items():
        m = _WEIGHT_KEY.match(key)
        if m is not None and int(m.group(1)) in layers:
            where[(int(m.group(1)), m.group(2))] = (key, shard)
    found_layers = {layer for layer, _ in where}
    if found_layers != set(layers):
        raise ValueError(
            f"{index_path}: the merged weights cover layers {sorted(found_layers)}, "
            "the draft runs "
            f"{sorted(layers)}"
        )
    wanted, by_shard = [], {}
    for layer in sorted(layers):
        for module, projections in PACKED.items():
            present = [(layer, p) in where for p in projections]
            if not any(present):
                continue
            if not all(present):
                raise ValueError(
                    f"{index_path}: layer {layer} {module} has only some of "
                    f"{projections}"
                )
            wanted.append((layer, module, projections))
            for p in projections:
                key, shard = where[(layer, p)]
                by_shard.setdefault(shard, []).append((layer, p, key))
    tensors: dict[tuple[int, str], torch.Tensor] = {}
    for shard, entries in by_shard.items():
        with safe_open(str(folder / shard), framework="pt", device="cpu") as f:
            for layer, p, key in entries:
                tensors[(layer, p)] = f.get_tensor(key)
    out = {}
    for layer, module, projections in wanted:
        parts = [tensors[(layer, p)] for p in projections]
        unadapted, start = None, 0
        for p, part in zip(projections, parts):
            if p in UNADAPTED:
                unadapted = slice(start, start + part.shape[0])
            start += part.shape[0]
        out[(layer, module)] = (
            torch.cat(parts, dim=0) if len(parts) > 1 else parts[0],
            unadapted,
        )
    return out


def describe(ckpt: dict) -> str:
    return (
        f"{ckpt['source']} ({ckpt['layout']}"
        + (
            f", {os.path.basename(ckpt['config'])}"
            if ckpt.get("config")
            else ", adapter file"
        )
        + ")"
    )
