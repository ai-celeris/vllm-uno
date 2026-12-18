# SPDX-License-Identifier: Apache-2.0
"""Switches of the Uno speculator that kernels and modules read where they run.

The speculator's settings (settings.py) come from the code defaults, the draft
checkpoint's uno_config.json, the speculative config's "uno" entry and VLLM_UNO_*
environment variables; the functions here read this process's resolved settings. The
fuse-post ablation rows (Uno-Half gated, Uno-Half merged gated and Uno-Full int4 draft)
set fuse_post and fuse_conv. The two other serving ablations are the sibling leaves (L =
0 in the speculation table, see tree_max_leaves) and the verify's chain kernel
(VLLM_UNO_CHAIN_KERNEL=0, see KERNEL_DEFAULTS).

Kernel libraries load from the package's kernels/ folder, which
tools/build_uno_kernels.py fills, or from VLLM_UNO_KERNEL_DIR (kernel_libs.py).
"""

import os

from vllm.v1.worker.gpu.spec_decode.uno import settings


def fuse_post() -> bool:
    """fuse_post: at up to 128 draft rows, a module leaves its LoRA delta to the next
    kernel, which adds it (the MLP activation, the next RMSNorm: uno_fused for one
    16-row tile, uno_fusedn above). Default off; on in the paper's fuse-post ablation
    rows."""
    return settings.current().fuse_post


def fuse_conv() -> bool:
    """fuse_conv: with fuse_post, in_proj_qkvz's LoRA delta is added by the draft
    convolution (uno_conv::conv_lora, gdn_draft.py). Default off; on in the paper's
    fuse-post ablation rows."""
    return settings.current().fuse_conv


def fuse_pdl() -> int:
    """fuse_pdl: 1 launches the fused LoRA, merged and draft convolution kernels with
    programmatic dependent launch. Default 1."""
    return settings.current().fuse_pdl


def fuse_prefetch() -> bool:
    """fuse_prefetch: each fused LoRA kernel prefetches the next one's B into L2.
    Default off."""
    return settings.current().fuse_prefetch


def merge_lora() -> bool:
    """merge_lora: the draft checkpoint is merged (B @ A folded into its draft weights,
    no LoRA delta at run time). On in both Uno-Half checkpoints, off for Uno-Full and
    the paper's ablation rows."""
    return settings.current().merge_lora


def merged_kernel(name: str) -> bool:
    """Whether a merged draft runs this LoRA-free kernel (merged_kernels): conv (the
    convolution as uno_convm::conv_draft), act (the MLP activation as
    uno_fusedm::silu_mul), norm (the residual RMSNorms as uno_fusedm::add_rmsnorm).
    Default all three (Uno-Half int4); Uno-Half's bf16 checkpoint sets conv alone."""
    cfg = settings.current()
    kernels = {k.strip() for k in cfg.merged_kernels.split(",") if k.strip()}
    unknown = kernels - {"conv", "act", "norm"}
    if unknown:
        raise ValueError(
            f"Uno setting merged_kernels: unknown kernels {sorted(unknown)} (conv, "
            "act, norm)"
        )
    return cfg.merge_lora and name in kernels


def marlin_small_rows_table() -> dict | None:
    """marlin_small_rows: {"source": where it was read, "shapes": {"NxK": [config,
    blocks per SM, stages, PDL mode]}}, which configures uno_marlin::gemm for the 4-bit
    draft GEMMs of that weight shape at 9-16 rows (draft_weights.py). None (the
    default): vLLM's Marlin kernel at every row count. Uno-Half int4's checkpoint sets
    its table, and the paper's Uno-Full int4-draft ablation row sets its own."""
    return settings.current().marlin_small_rows or None


def tree_max_leaves() -> int:
    """tree_max_leaves: the most sibling leaves a verify round appends per request
    (1..8, tree_verify.py); the leaf buffers are sized for it. Each round's leaves come
    from the speculation table ("b/L" entries), where L = 0 verifies the chain alone:
    that is how the leaves are turned off. Default 8."""
    value = settings.current().tree_max_leaves
    if not 1 <= value <= 8:
        raise ValueError(
            f"Uno setting tree_max_leaves (VLLM_UNO_TREE) = {value}: the most sibling "
            "leaves per request, "
            "1..8 (turn leaves off with L = 0 in the speculation table)"
        )
    return value


def spec_table() -> str:
    """spec_table: the speculation shape per number of running requests,
    "<n_lo>-<n_hi>:<b>/<L>,..." with b drafts per request and L sibling leaves
    (spec_table.py). Empty: every round drafts the configured spec tokens with
    tree_max_leaves leaves. Default 1-2:16/8,3-8:7/0,9-16:6/0,17-64:4/0 (16 spec
    tokens), which every Uno checkpoint sets too."""
    return settings.current().spec_table


def state_free_verify() -> str:
    """VLLM_UNO_STATE_FREE_VERIFY: the Uno state-free GDN verify for a speculative
    method other than uno (state_free_verify.py). 0: vLLM's spec-decode GDN kernel,
    which writes a state page per verified token; 1: the target's pure spec-decode steps
    write no state and the accepted rows are replayed into the next step's page after
    sampling; check: vLLM's kernel serves and the state-free pair runs next to it and is
    compared (eager only). The paper's DFlash2-SF and MTP-SF systems set 1; every other
    system leaves it unset. Method uno verifies state-free in any case."""
    mode = os.environ.get("VLLM_UNO_STATE_FREE_VERIFY", "0")
    if mode not in ("0", "1", "check"):
        raise ValueError(f"VLLM_UNO_STATE_FREE_VERIFY={mode!r}: 0, 1 or check")
    return mode


# Switches the kernel libraries read themselves (getenv, once, at their first launch),
# with the value the paper's systems use. They are set before the libraries load unless
# the environment sets them.
KERNEL_DEFAULTS = {
    # uno_gdn_draft, uno_gdn_draft_b: launch with programmatic stream serialisation (off
    # if unset)
    "VLLM_UNO_GDN_DRAFT_PDL": "1",
    # uno_sf_verify: the verify's chain GDN kernel by request count,
    # "<n_lo>-<n_hi>:<kernel>,..." (its built-in default is "1-64:14").
    # VLLM_UNO_CHAIN_KERNEL=0 runs the original kernel at every count instead (the
    # chain-kernel ablation); unset, the rule applies.
    "VLLM_UNO_CHAIN_RULE": "1-6:42,7-9:14,10-11:42,12-13:14,14-64:42",
}


def export_kernel_defaults() -> None:
    for name, value in KERNEL_DEFAULTS.items():
        os.environ.setdefault(name, value)
