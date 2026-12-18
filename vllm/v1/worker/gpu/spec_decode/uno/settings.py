# SPDX-License-Identifier: Apache-2.0
"""Settings of the Uno speculator and where each one comes from.

Each setting below has a code default. The draft checkpoint's uno_config.json may set it
(its "settings" entry, checkpoint.py), and two explicit sources override both: the
speculative config's "uno" entry and the setting's VLLM_UNO_* environment variable. When
both explicit sources set a setting they must agree. So

    --speculative-config '{"method": "uno", "model": "<repo or folder>"}'

serves the draft exactly as its checkpoint says, and an ablation changes one setting on
top of it, e.g. '{"method": "uno", "model": "...", "uno": {"spec_table":
"1-2:16/0,3-8:7/0,9-16:6/0,17-64:4/0"}}' or VLLM_UNO_SPEC_TABLE=... for the same table
without sibling leaves.

The defaults are the values every paper system was served with. Settings that differ
between the drafters (their low-bit draft weights, the skipped layers and their bridge,
the draft LM head, whether B @ A is merged, the per-shape Marlin configuration) come
from the checkpoint. The kernel libraries read their own switches themselves
(envs.KERNEL_DEFAULTS).

The frontend resolves the settings once (prepare, called by
EngineArgs.create_speculative_config) and keeps them in the speculative config, which
the engine processes receive; install() makes them this process's settings, read through
current().
"""

import json
import os
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from vllm.logger import init_logger

logger = init_logger(__name__)

SPEC_TABLE = "1-2:16/8,3-8:7/0,9-16:6/0,17-64:4/0"


@dataclass(frozen=True)
class Setting:
    env: str
    default: Any
    # bool, int, str, path (resolved against the checkpoint folder), bridge, table
    kind: str
    doc: str


SETTINGS: dict[str, Setting] = {
    "spec_table": Setting(
        "VLLM_UNO_SPEC_TABLE",
        SPEC_TABLE,
        "str",
        "the speculation shape by the number of running requests, "
        '"<n_lo>-<n_hi>:<b>/<L>,..." with b drafts per '
        "request and L sibling leaves (spec_table.py); empty: every round drafts "
        "num_speculative_tokens with "
        "tree_max_leaves leaves",
    ),
    "tree_max_leaves": Setting(
        "VLLM_UNO_TREE",
        8,
        "int",
        "the most sibling leaves a verify round appends per request, 1..8 "
        "(tree_verify.py)",
    ),
    "draft_weights": Setting(
        "VLLM_UNO_DRAFT_WEIGHTS",
        "",
        "str",
        "the copy of every adapted projection the draft reads (draft_weights.py): fp8, "
        "int4, int4g32, w8a8, or bf16 "
        "for a merged-bf16 checkpoint's own weights; empty: the target's weights",
    ),
    "draft_weights_max_rows": Setting(
        "VLLM_UNO_DRAFT_WEIGHTS_MAX_ROWS",
        32,
        "int",
        "above this many draft rows the draft reads draft_large, or the target's "
        "weights",
    ),
    "draft_large": Setting(
        "VLLM_UNO_DRAFT_LARGE",
        "",
        "str",
        "the copy read above draft_weights_max_rows rows (w8a8), built at load",
    ),
    "draft_lmhead": Setting(
        "VLLM_UNO_DRAFT_LMHEAD",
        "",
        "str",
        "a copy of the LM head for the draft rows (fp8, int4), built at load",
    ),
    "draft_skip": Setting(
        "VLLM_UNO_DRAFT_SKIP",
        "",
        "str",
        'decoder layers the draft forward skips, e.g. "4-35"',
    ),
    "draft_bridge": Setting(
        "VLLM_UNO_DRAFT_BRIDGE",
        "",
        "bridge",
        'fitted linear maps over the skipped spans, "LO-HI:<file>,..." '
        "(draft_bridge.py)",
    ),
    "draft_gptq": Setting(
        "VLLM_UNO_DRAFT_GPTQ",
        "",
        "path",
        "precomputed (GPTQ-calibrated) 4-bit draft weights: a .safetensors file of "
        "{layer}.{module}.{piece}."
        '{qweight|scales} or a .pt file with a "modules" entry',
    ),
    "merge_lora": Setting(
        "VLLM_UNO_MERGE_LORA",
        False,
        "bool",
        "the draft weights have B @ A folded in: every draft row reads W + BA and no "
        "delta is added",
    ),
    "merged_kernels": Setting(
        "VLLM_UNO_MERGED_KERNELS",
        "conv,act,norm",
        "str",
        "the LoRA-free kernels a merged draft runs: conv (uno_convm::conv_draft), act "
        "(uno_fusedm::silu_mul), norm "
        "(uno_fusedm::add_rmsnorm)",
    ),
    "fold_ba": Setting(
        "VLLM_UNO_FOLD_BA",
        False,
        "bool",
        "in_proj_ba is computed in the same draft GEMM as in_proj_qkvz",
    ),
    "marlin_small_rows": Setting(
        "VLLM_UNO_MARLIN_SMALL_ROWS",
        "",
        "table",
        'per weight shape "NxK", the uno_marlin::gemm configuration of the 4-bit draft '
        "GEMMs at 9-16 rows "
        "(draft_weights.py): in uno_config.json the shapes themselves, in the "
        "environment a JSON file whose "
        '"shapes" entry has them',
    ),
    "fuse_post": Setting(
        "VLLM_UNO_FUSE_POST",
        False,
        "bool",
        "at up to 128 draft rows a module leaves its LoRA delta to the next kernel "
        "(the fuse-post ablation rows)",
    ),
    "fuse_conv": Setting(
        "VLLM_UNO_FUSE_CONV",
        False,
        "bool",
        "with fuse_post, in_proj_qkvz's LoRA delta is added by the draft convolution "
        "(uno_conv::conv_lora)",
    ),
    "fuse_pdl": Setting(
        "VLLM_UNO_FUSE_PDL",
        1,
        "int",
        "1 launches the fused LoRA, merged and draft convolution kernels with "
        "programmatic dependent launch",
    ),
    "fuse_prefetch": Setting(
        "VLLM_UNO_FUSE_PREFETCH",
        False,
        "bool",
        "each fused LoRA kernel prefetches the next one's B into L2",
    ),
    "fuse_cluster": Setting(
        "VLLM_UNO_FUSE_CLUSTER",
        16,
        "int",
        "CTAs per cluster of uno_fused::lora_add_rmsnorm",
    ),
    "fast_meta": Setting(
        "VLLM_UNO_FAST_META",
        True,
        "bool",
        "full-graph rounds after the first of a shape refresh only the GDN builder "
        "buffers the draft reads",
    ),
    "fast_rows": Setting(
        "VLLM_UNO_FAST_ROWS",
        True,
        "bool",
        "seed positions, slot padding and noise ids in one kernel",
    ),
    "fast_tables": Setting(
        "VLLM_UNO_FAST_TABLES",
        True,
        "bool",
        "the draft state tables in one kernel per GDN group",
    ),
    "stage_batched": Setting(
        "VLLM_UNO_STAGE_BATCHED",
        True,
        "bool",
        "one kernel per GDN group stages every layer's convolution history",
    ),
}

SOURCES = (
    "default",
    "uno_config.json",
    "speculative_config",
)  # and the setting's environment variable


def _parse(name: str, value: Any, base: Path | None, where: str) -> Any:
    """A setting's value from the environment (str), uno_config.json or the speculative
    config (JSON types)."""
    s = SETTINGS[name]
    if s.kind == "bool":
        if isinstance(value, bool):
            return value
        if isinstance(value, int) and value in (0, 1):
            return bool(value)
        if isinstance(value, str) and value.strip() in ("", "0", "1"):
            return value.strip() == "1"
    elif s.kind == "int":
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        if isinstance(value, str) and value.strip().lstrip("-").isdigit():
            return int(value)
    elif s.kind in ("str", "path", "bridge"):
        if isinstance(value, str):
            value = value.strip()
            if s.kind == "path" and value:
                return _resolve_path(value, base)
            if s.kind == "bridge" and value:
                parts = []
                for part in filter(None, (p.strip() for p in value.split(","))):
                    span, sep, path = part.partition(":")
                    parts.append(f"{span}:{_resolve_path(path, base)}" if sep else part)
                return ",".join(parts)
            return value
    elif s.kind == "table":
        if isinstance(value, dict):
            return {
                "source": where,
                "shapes": {str(k): [int(x) for x in v] for k, v in value.items()},
            }
        if isinstance(value, str):
            if not value.strip():
                return ""
            path = _resolve_path(value.strip(), base)
            with open(path) as f:
                shapes = json.load(f)["shapes"]
            return {
                "source": path,
                "shapes": {str(k): [int(x) for x in v] for k, v in shapes.items()},
            }
    raise ValueError(
        f"Uno setting {name} ({s.env}) from {where}: {value!r} is not a valid {s.kind} "
        "value"
    )


def _resolve_path(path: str, base: Path | None) -> str:
    p = Path(path).expanduser()
    if not p.is_absolute():
        if base is None:
            raise ValueError(
                f"Uno: the relative path {path!r} needs a checkpoint folder to resolve "
                "against"
            )
        p = base / p
    return str(p)


def resolve(
    overrides: dict | None = None, checkpoint: dict | None = None, environ=None
) -> tuple[dict[str, Any], dict[str, str]]:
    """(values, sources): code defaults < the checkpoint's settings < the speculative
    config's "uno" entry and the environment, which must agree where both are set."""
    environ = os.environ if environ is None else environ
    values = {name: s.default for name, s in SETTINGS.items()}
    sources = {name: "default" for name in SETTINGS}
    if checkpoint is not None:
        base = Path(checkpoint["path"]) if checkpoint.get("folder") else None
        for name, value in (checkpoint.get("settings") or {}).items():
            if name not in SETTINGS:
                raise ValueError(
                    f"{checkpoint.get('config')}: unknown Uno setting {name!r} "
                    f"(known: {', '.join(SETTINGS)})"
                )
            values[name] = _parse(
                name, value, base, checkpoint.get("config") or "uno_config.json"
            )
            sources[name] = "uno_config.json"
    for name, value in (overrides or {}).items():
        if name not in SETTINGS:
            raise ValueError(
                f"speculative_config['uno']: unknown Uno setting {name!r} (known: "
                f"{', '.join(SETTINGS)})"
            )
        values[name] = _parse(name, value, None, "speculative_config")
        sources[name] = "speculative_config"
    for name, s in SETTINGS.items():
        if s.env not in environ:
            continue
        value = _parse(name, environ[s.env], None, s.env)
        if sources[name] == "speculative_config" and value != values[name]:
            raise ValueError(
                f"Uno setting {name}: speculative_config['uno'] gives {values[name]!r} "
                f"and {s.env} "
                f"{value!r}; set one of them"
            )
        values[name] = value
        sources[name] = s.env
    return values, sources


class Settings:
    """The resolved settings of one engine (attributes by setting name), where each came
    from, and its checkpoint."""

    def __init__(self, values: dict, sources: dict, checkpoint: dict | None):
        self._values = MappingProxyType(dict(values))
        self.sources = MappingProxyType(dict(sources))
        self.checkpoint = checkpoint

    def __getattr__(self, name: str) -> Any:
        try:
            return self._values[name]
        except KeyError:
            raise AttributeError(name) from None

    def source(self, name: str) -> str:
        """Where a setting came from, for log lines: the environment variable,
        uno_config.json (its path) or speculative_config."""
        src = self.sources[name]
        if (
            src == "uno_config.json"
            and self.checkpoint is not None
            and self.checkpoint.get("config")
        ):
            return self.checkpoint["config"]
        return src

    def changed(self) -> dict[str, tuple[Any, str]]:
        return {
            k: (v, self.sources[k])
            for k, v in self._values.items()
            if self.sources[k] != "default"
        }


_current: Settings | None = None


def prepare(speculative_config: dict) -> None:
    """EngineArgs.create_speculative_config, method uno (frontend): finds the draft
    checkpoint, resolves the settings and keeps both in speculative_config["uno"]; fills
    in num_speculative_tokens (the speculation table's largest block) when it is not
    given, and sets the scheduler's drafts per request from the table."""
    from vllm.v1.worker.gpu.spec_decode.uno import checkpoint, spec_table

    given = speculative_config.get("uno") or {}
    if "settings" in given and "sources" in given:
        return  # resolved already
    if speculative_config.get("model") is None:
        raise ValueError(
            "method='uno' requires `model`: the Uno draft checkpoint (a Hugging Face "
            "repository or local "
            "folder with uno_config.json, or an adapter file)"
        )
    ckpt = checkpoint.open_checkpoint(
        str(speculative_config["model"]), speculative_config.get("revision")
    )
    values, sources = resolve(given, ckpt)
    checkpoint.check_layout(ckpt, values)
    settings = Settings(values, sources, ckpt)
    speculative_config["uno"] = dict(
        checkpoint=ckpt, settings=values, sources=sources, overrides=dict(given)
    )
    spec_table.set_scheduler_draft_counts(
        speculative_config,
        values["spec_table"],
        settings.source("spec_table"),
        values["tree_max_leaves"],
    )
    for name, (value, src) in sorted(settings.changed().items()):
        logger.info("Uno setting %s = %r (%s)", name, value, src)


def install(vllm_config) -> Settings:
    """This process's settings: those the frontend resolved for a uno engine (resolved
    here if it did not), else the defaults and the environment (the state-free verify of
    the other methods reads tree_max_leaves)."""
    global _current
    sc = getattr(vllm_config, "speculative_config", None)
    if sc is not None and sc.method == "uno":
        data = sc.uno or {}
        if "settings" not in data:
            spec = dict(
                model=sc.model,
                revision=getattr(sc, "revision", None),
                uno=data,
                num_speculative_tokens=sc.num_speculative_tokens,
            )
            prepare(spec)
            data = spec["uno"]
            sc.uno = data
        settings = Settings(data["settings"], data["sources"], data["checkpoint"])
    else:
        values, sources = resolve()
        settings = Settings(values, sources, None)
    if _current is not None and _current._values != settings._values:
        raise RuntimeError("Uno: two engines with different settings in one process")
    _current = settings
    return settings


def current() -> Settings:
    """This process's settings (install), or the defaults and the environment before any
    engine installed its own."""
    if _current is not None:
        return _current
    values, sources = resolve()
    return Settings(values, sources, None)
