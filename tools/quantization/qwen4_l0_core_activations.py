#!/usr/bin/env python3
"""Build real GDN and attention core activations for layer-0 W8A8 probes.

The generated files contain the exact BF16 inputs consumed by
``linear_attn.out_proj`` and ``self_attn.o_proj``.  They are derived from the
existing real-layer0 HC activation and the official checkpoint weights.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from safetensors import safe_open
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeTextAttention,
    Qwen4MoeTextGatedDeltaNet,
    Qwen4MoeTextRotaryEmbedding,
)
from transformers.masking_utils import create_compression_mask


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT = ROOT / "models/Qwen4-35B-A3B-FP8"
DEFAULT_INPUT = (
    ROOT
    / "plans/qwen4-hybrid/REPORTS/Q4-W8A8/raw/qwen4-real-layer0-hc-t512.npy"
)


def bf16_words(values: np.ndarray) -> torch.Tensor:
    values = np.asarray(values)
    if values.dtype != np.uint16:
        raise ValueError("expected BF16 words")
    return torch.from_numpy(values).view(torch.bfloat16)


def words(values: torch.Tensor) -> np.ndarray:
    return (
        values.contiguous()
        .to(torch.bfloat16)
        .view(torch.uint16)
        .cpu()
        .numpy()
    )


def load_config(checkpoint: Path) -> Qwen4MoeTextConfig:
    raw = json.loads((checkpoint / "config.json").read_text())["text_config"]
    return Qwen4MoeTextConfig(**raw)


def load_state(checkpoint: Path, index: dict[str, str], prefix: str) -> dict[str, torch.Tensor]:
    result = {}
    handles = {}
    for name, shard in index.items():
        if not name.startswith(prefix):
            continue
        handle = handles.get(shard)
        if handle is None:
            handle = safe_open(checkpoint / shard, framework="pt", device="cpu")
            handles[shard] = handle
        result[name.removeprefix(prefix)] = handle.get_tensor(name)
    return result


def build_gdn(config: Qwen4MoeTextConfig, state: dict[str, torch.Tensor], x: torch.Tensor):
    module = Qwen4MoeTextGatedDeltaNet(config, layer_idx=0)
    module.to(dtype=torch.bfloat16)
    missing, unexpected = module.load_state_dict(state, strict=False)
    if unexpected:
        raise RuntimeError(f"unexpected GDN state keys: {unexpected}")
    required = (
        "conv1d.weight",
        "A_log",
        "dt_bias",
        "norm.weight",
        "in_proj_qkv.weight",
        "in_proj_z.weight",
        "in_proj_b.weight",
        "in_proj_a.weight",
        "out_proj.weight",
    )
    missing_required = [name for name in required if name in missing]
    if missing_required:
        raise RuntimeError(f"missing GDN state keys: {missing_required}")
    module.eval()

    captured = {}

    def capture_core_input(_module, inputs):
        captured["core_input"] = inputs[0].detach()

    hook = module.out_proj.register_forward_pre_hook(capture_core_input)
    try:
        with torch.no_grad():
            module(x)
    finally:
        hook.remove()
    return captured["core_input"].contiguous()


def attention_inputs(x: torch.Tensor):
    tokens = x.shape[1]
    positions = torch.arange(tokens, dtype=torch.long).view(1, 1, -1).expand(3, 1, -1)
    rotary = Qwen4MoeTextAttention.__new__(Qwen4MoeTextAttention)
    del rotary
    return positions


def build_attention_core(
    config: Qwen4MoeTextConfig,
    state: dict[str, torch.Tensor],
    x: torch.Tensor,
) -> torch.Tensor:
    """Run the official QSA indexer, sparse mask, attention and output gate."""

    config._attn_implementation = "eager"
    required = (
        "q_proj.weight",
        "k_proj.weight",
        "v_proj.weight",
        "o_proj.weight",
        "q_norm.weight",
        "k_norm.weight",
        "indexer.index_qk_proj.weight",
        "indexer.q_layernorm.weight",
        "indexer.k_layernorm.weight",
    )
    missing = [name for name in required if name not in state]
    if missing:
        raise RuntimeError(f"missing attention state keys: {missing}")

    module = Qwen4MoeTextAttention(config, layer_idx=3)
    module.to(dtype=torch.bfloat16)
    missing_keys, unexpected = module.load_state_dict(state, strict=False)
    if unexpected or any(
        name in missing_keys
        for name in (
            "q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight",
            "q_norm.weight", "k_norm.weight",
            "indexer.index_qk_proj.weight", "indexer.q_layernorm.weight",
            "indexer.k_layernorm.weight",
        )
    ):
        raise RuntimeError(
            f"attention state mismatch: missing={missing_keys}, unexpected={unexpected}"
        )
    module.eval()

    # Construct the same causal compression mask and RoPE embeddings used by
    # Qwen4MoeTextModel.forward for an unpacked single prompt.
    rotary = Qwen4MoeTextRotaryEmbedding(config=config)
    positions = torch.arange(x.shape[1], dtype=torch.long).view(1, 1, -1).expand(3, 1, -1)
    position_embeddings = rotary(x, positions)
    attention_mask = create_compression_mask(
        config=config,
        inputs_embeds=x,
        attention_mask=None,
        cache=None,
    )

    captured = {}
    indexer_calls = []

    def capture_core_input(_module, inputs):
        captured["core_input"] = inputs[0].detach()

    def capture_indices(_module, _inputs, output):
        indices = output.detach()
        visible = indices >= 0
        indexer_calls.append(
            {
                "shape": list(indices.shape),
                "visible_per_query_min": int(visible.sum(dim=-1).min()),
                "visible_per_query_max": int(visible.sum(dim=-1).max()),
                "selected_unique": int(torch.unique(indices[visible]).numel()),
            }
        )

    hook = module.o_proj.register_forward_pre_hook(capture_core_input)
    indexer_hook = module.indexer.register_forward_hook(capture_indices)
    try:
        with torch.no_grad():
            module(
                hidden_states=x,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                cache=None,
            )
    finally:
        indexer_hook.remove()
        hook.remove()
    captured["core_input"] = captured["core_input"].contiguous()
    return captured["core_input"], indexer_calls


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--gdn-out", type=Path, required=True)
    parser.add_argument("--attention-out", type=Path, required=True)
    args = parser.parse_args()
    for path in (args.gdn_out, args.attention_out):
        if path.exists():
            raise SystemExit(f"output already exists: {path}")

    checkpoint = args.checkpoint.resolve()
    config = load_config(checkpoint)
    index = json.loads(
        (checkpoint / "model.safetensors.index.json").read_text()
    )["weight_map"]
    x_flat = bf16_words(np.load(args.input)).to(torch.float32)
    # The saved HC activation is [tokens, hidden].  Add the singleton batch
    # dimension expected by the upstream modules and restore BF16 rounding.
    x = x_flat.unsqueeze(0).to(torch.bfloat16)
    del x_flat

    gdn_state = load_state(
        checkpoint, index, "model.language_model.layers.0.linear_attn."
    )
    gdn_core = build_gdn(config, gdn_state, x)
    gdn_core_2d = gdn_core.reshape(x.shape[1], -1)
    if gdn_core_2d.shape != (x.shape[1], 4096):
        raise RuntimeError(f"unexpected GDN core shape: {gdn_core_2d.shape}")
    np.save(args.gdn_out, words(gdn_core_2d))

    attn_state = load_state(
        checkpoint, index, "model.language_model.layers.3.self_attn."
    )
    attn_core, indexer_calls = build_attention_core(config, attn_state, x)
    attn_core = attn_core.reshape(x.shape[1], -1)
    if attn_core.shape != (x.shape[1], 4096):
        raise RuntimeError(f"unexpected attention core shape: {attn_core.shape}")
    np.save(args.attention_out, words(attn_core))

    print(
        json.dumps(
            {
                "gdn_core": gdn_core_2d.shape,
                "attention_core": attn_core.shape,
                "tokens": x.shape[1],
                "qsa_indexer": indexer_calls,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
