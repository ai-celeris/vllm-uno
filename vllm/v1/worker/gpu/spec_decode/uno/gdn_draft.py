# SPDX-License-Identifier: Apache-2.0
"""GDN kernels of the Uno draft forward.

The Uno draft runs the target model's own decoder layers (speculator.py), so its GDN
layers are the target's QwenGatedDeltaNetAttention modules. When the speculative method
is "uno", each of those layers holds this module as `uno_draft`
(qwen_gdn_linear_attn.py) and

- takes vLLM's fused spec-decode path up to MAX_DRAFT_TOKENS = 17 tokens per request
  (the seed token and 16 drafts) instead of 8;
- inside draft_forward(), runs the post-conv GDN step as a draft-only kernel
  (post_conv): uno_gdn_draft::gdn_draft for one request, uno_gdn_draft_b::gdn_draft_n
  for two or more. These read the recurrent state and never write it, since the draft's
  states are scratch (fp32 state, up to 16 draft tokens per request);
- inside draft_forward(), allocates the GDN output of the fused path without zero fill
  (writes_every_row), because the draft kernel writes every row and the draft forward
  has no padding rows;
- with fuse_conv (settings.py), lets the draft convolution add the in_proj_qkvz LoRA
  delta that GatedLoRA left pending (draft_conv: uno_conv::conv_lora, delta + causal
  conv update + SiLU in one kernel, no conv-state write);
- for a merged draft (merge_lora, with conv in merged_kernels), runs the draft
  convolution as uno_convm::conv_draft, the same kernel without a LoRA delta
  (draft_conv).

The target's spec-decode calls are the Uno verify's (tree_verify.py), which never reach
the post-conv kernel here; a target call of more than 8 tokens that does raises, as
vLLM's kernel takes at most 8 tokens.
"""

import contextlib
import sys

import torch

from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.v1.worker.gpu.spec_decode.uno import envs, settings
from vllm.v1.worker.gpu.spec_decode.uno.kernel_libs import kernel_path

# Tokens per request on the fused spec-decode path of a Uno GDN layer: the seed token
# and up to 16 drafts.
MAX_DRAFT_TOKENS = 17
# vLLM's fused post-conv kernel (fused_gdn_decode_post_conv_mtp) takes at most this
# many.
STOCK_MAX_TOKENS = 8
# From this many requests the draft's post-conv step runs uno_gdn_draft_b::gdn_draft_n
# (its CTA shared-memory pad: 0).
MULTI_REQUEST_MIN = 2

_in_draft = False
_ops: dict = {}
_conv_pdl = 1
_merged_pdl = 1
_conv_lora_source = (
    None  # the GatedLoRA whose pending in_proj_qkvz delta the draft convolution adds
)
_said: set = set()


def _log_once(key: str, msg: str) -> None:
    if key not in _said:
        _said.add(key)
        print(f"[uno-gdn] {msg}", file=sys.stderr, flush=True)


def in_draft() -> bool:
    """Whether the Uno draft forward is running."""
    return _in_draft


@contextlib.contextmanager
def draft_forward():
    """Marks the Uno draft forward (speculator.py): the GDN layers run their draft
    kernels inside it."""
    global _in_draft
    _in_draft = True
    try:
        yield
    finally:
        _in_draft = False


def load_kernels(vllm_config=None) -> None:
    """Loads the draft kernel libraries, once per process. Each Uno GDN layer calls it
    when it is built."""
    global _conv_pdl, _merged_pdl
    if _ops:
        return
    if vllm_config is not None:
        settings.install(vllm_config)
    envs.export_kernel_defaults()
    torch.ops.load_library(kernel_path("uno_gdn_draft"))
    _ops["gdn"] = torch.ops.uno_gdn_draft.gdn_draft
    torch.ops.load_library(kernel_path("uno_gdn_draft_b"))
    _ops["gdn_n"] = torch.ops.uno_gdn_draft_b.gdn_draft_n
    if envs.fuse_conv():
        torch.ops.load_library(kernel_path("uno_conv"))
        _ops["conv"] = torch.ops.uno_conv.conv_lora
        _conv_pdl = envs.fuse_pdl()
    if envs.merged_kernel("conv"):
        torch.ops.load_library(kernel_path("uno_convm"))
        _ops["conv_merged"] = torch.ops.uno_convm.conv_draft
        _merged_pdl = envs.fuse_pdl()
    _log_once(
        "load",
        f"Uno GDN layers: fused spec decode up to {MAX_DRAFT_TOKENS} tokens per "
        "request, draft "
        f"post-conv -> uno_gdn_draft::gdn_draft",
    )
    _log_once(
        "load_n",
        f"draft post-conv at {MULTI_REQUEST_MIN} or more requests -> "
        "uno_gdn_draft_b::gdn_draft_n",
    )


def _metadata(layer):
    md = get_forward_context().attn_metadata
    return md.get(layer.prefix) if isinstance(md, dict) else None


def writes_every_row(layer, num_tokens: int) -> bool:
    """Whether this forward of the layer is a draft forward on the fused spec-decode
    path whose metadata covers all num_tokens rows, so the draft kernel writes every row
    of the GDN output."""
    if not _in_draft:
        return False
    m = _metadata(layer)
    return (
        m is not None
        and m.num_prefills == 0
        and layer._can_use_fused_gdn_mtp_decode(m)
        and m.num_actual_tokens == num_tokens
    )


def post_conv(
    layer, mixed_qkv, b, a, output_gate, core_attn_out, attn_metadata
) -> bool:
    """The post-conv GDN step of a spec-decode call: in the draft forward (fp32 state,
    up to MAX_DRAFT_TOKENS) runs a draft kernel and returns True. Returns False for any
    other call up to vLLM's 8 tokens (vLLM's kernel runs)."""
    indices = attn_metadata.spec_state_indices_tensor
    width = indices.size(1)
    if not (
        _in_draft
        and width <= MAX_DRAFT_TOKENS
        and layer.kv_cache[1].dtype == torch.float32
    ):
        if width > STOCK_MAX_TOKENS:
            raise RuntimeError(
                f"Uno GDN: a {'draft' if _in_draft else 'target'} spec-decode call of "
                f"{width} tokens per request "
                f"(state {layer.kv_cache[1].dtype}) reached the post-conv step; vLLM's "
                "kernel takes at most "
                f"{STOCK_MAX_TOKENS} and the draft kernel only draft calls with fp32 "
                "state"
            )
        return False
    n = attn_metadata.num_spec_decodes
    args = (
        mixed_qkv,
        a,
        b,
        layer.A_log,
        layer.dt_bias,
        indices[:n],
        attn_metadata.spec_query_start_loc[: n + 1],
        attn_metadata.num_accepted_tokens[:n],
        layer.kv_cache[1],
        output_gate,
        layer.norm.weight,
        core_attn_out,
        layer.head_k_dim**-0.5,
        layer.layer_norm_epsilon,
        layer.norm.activation,
    )
    if n >= MULTI_REQUEST_MIN:
        _log_once(
            f"draft_n{n}", f"draft forward uses uno_gdn_draft_b::gdn_draft_n (n={n})"
        )
        _ops["gdn_n"](*args, 0)
    else:
        _log_once(
            "draft", f"draft forward uses uno_gdn_draft::gdn_draft (width {width})"
        )
        _ops["gdn"](*args)
    return True


# ------------------------------------- in_proj_qkvz LoRA delta in the draft convolution
def set_conv_lora_source(lora) -> None:
    """GatedLoRA (fuse_post with fuse_conv) registers itself: draft_conv adds its
    pending deltas."""
    global _conv_lora_source
    if "conv" not in _ops:
        raise ValueError(
            "Uno fuse_conv needs the Uno GDN layers (speculative method uno, a GDN "
            "model)."
        )
    _conv_lora_source = lora


def conv_fusable(layer) -> bool:
    """Whether the layer's next forward is a draft forward on the fused spec-decode
    path, where draft_conv can take the in_proj_qkvz delta."""
    if "conv" not in _ops or not _in_draft:
        return False
    m = _metadata(layer)
    return (
        m is not None
        and m.num_prefills == 0
        and layer._can_use_fused_gdn_mtp_decode(m)
        and m.spec_state_indices_tensor.size(1) <= MAX_DRAFT_TOKENS
        and layer.kv_cache[0].dtype == torch.bfloat16
        and layer.conv1d.weight.size(2) == 4
    )


def draft_conv(
    layer, mixed_qkv, b, a, output_gate, core_attn_out, attn_metadata
) -> bool:
    """QwenGatedDeltaNetAttention._forward_core_decode_spec_fused_norm: the draft's own
    convolution, then the post-conv step. Returns False when the call is not one (vLLM's
    convolution runs)."""
    if "conv_merged" in _ops:
        return _conv_merged(
            layer, mixed_qkv, b, a, output_gate, core_attn_out, attn_metadata
        )
    return _conv_lora(layer, mixed_qkv, b, a, output_gate, core_attn_out, attn_metadata)


def _conv_merged(layer, mixed_qkv, b, a, output_gate, core_attn_out, m) -> bool:
    """A merged draft on the fused spec-decode path (bf16 conv state, kernel width 4):
    causal conv update + SiLU as uno_convm::conv_draft, which does not write the draft's
    scratch conv state."""
    if not (
        _in_draft
        and m is not None
        and m.num_prefills == 0
        and layer._can_use_fused_gdn_mtp_decode(m)
        and m.spec_state_indices_tensor.size(1) <= MAX_DRAFT_TOKENS
        and layer.kv_cache[0].dtype == torch.bfloat16
        and layer.conv1d.weight.size(2) == 4
    ):
        return False
    _log_once("conv_merged", "merged draft conv -> uno_convm::conv_draft")
    n = m.num_spec_decodes
    rows = m.num_actual_tokens
    conv_state = (
        layer.kv_cache[0]
        if is_conv_state_dim_first()
        else layer.kv_cache[0].transpose(-1, -2)
    )
    weight = layer.conv1d.weight.view(
        layer.conv1d.weight.size(0), layer.conv1d.weight.size(2)
    )
    bias = layer.conv1d.bias if layer.conv1d.bias is not None else weight.new_empty(0)
    y = _ops["conv_merged"](
        mixed_qkv[:rows],
        conv_state,
        weight,
        bias,
        m.spec_state_indices_tensor[:n, 0],
        m.num_accepted_tokens[:n],
        m.spec_query_start_loc[: n + 1],
        _merged_pdl,
    )
    layer._forward_core_decode_spec_post_conv_fused_norm(
        mixed_qkv=y,
        b=b[:rows],
        a=a[:rows],
        output_gate=output_gate[:rows],
        core_attn_out=core_attn_out[:rows],
        attn_metadata=m,
    )
    return True


def _conv_lora(
    layer, mixed_qkv, b, a, output_gate, core_attn_out, attn_metadata
) -> bool:
    """The convolution of a spec-decode call whose in_proj_qkvz delta is pending: delta
    + causal conv update + SiLU in one kernel (the draft's conv state is scratch, so it
    is not written), then the post-conv step. Returns False when no delta is pending
    (vLLM's convolution runs)."""
    lora = _conv_lora_source
    pending = lora.pending if lora is not None else None
    if pending is None or pending[0] != "conv":
        return False
    lora.pending = None
    lora.fused_popped += 1
    _log_once(
        "conv", "draft conv adds the in_proj_qkvz LoRA delta (uno_conv::conv_lora)"
    )
    n = attn_metadata.num_spec_decodes
    rows = attn_metadata.num_actual_tokens
    indices = attn_metadata.spec_state_indices_tensor
    conv_state = (
        layer.kv_cache[0]
        if is_conv_state_dim_first()
        else layer.kv_cache[0].transpose(-1, -2)
    )
    weight = layer.conv1d.weight.view(
        layer.conv1d.weight.size(0), layer.conv1d.weight.size(2)
    )
    bias = layer.conv1d.bias if layer.conv1d.bias is not None else weight.new_empty(0)
    y = _ops["conv"](
        mixed_qkv[:rows],
        pending[1][:rows],
        pending[2],
        lora.row_mask,
        conv_state,
        weight,
        bias,
        indices[:n, 0],
        attn_metadata.num_accepted_tokens[:n],
        attn_metadata.spec_query_start_loc[: n + 1],
        _conv_pdl,
        lora.next_b(pending[2]),
    )
    layer._forward_core_decode_spec_post_conv_fused_norm(
        mixed_qkv=y,
        b=b[:rows],
        a=a[:rows],
        output_gate=output_gate[:rows],
        core_attn_out=core_attn_out[:rows],
        attn_metadata=attn_metadata,
    )
    return True
