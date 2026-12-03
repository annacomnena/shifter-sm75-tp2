#!/usr/bin/env python3
"""Generate a minimal Qwen3.5 artifact for the TP sharding probe.

The probe (`tp_shard_probe.cpp`) does not need a runnable model, only a correctly
shaped artifact whose parameters are bound the way the 27B checkpoint binds them
(fused q/k/v/gate parents, a two-row gate/up parent, GDN conv of width
`2*qk + v`). Keeping it to one attention layer and one GDN layer holds the file
to a few megabytes while exercising every sharding role: RowSlice, ColSlice and
GdnConv.

Run standalone to leave a file for debugging:

    python tools/gen_tp_shard_artifact.py /tmp/one_layer.cache

Dimensions come from the 27B dense config so the alignment rules the C++ path
enforces (M128 panels, K512 columns) are the same ones production hits.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from shifter.weights.adapters.native_artifact.layouts import encoded_size, pquant_geometry
from shifter.weights.adapters.native_artifact.schema import ResourceSpec, TensorSpec
from shifter.weights.adapters.native_artifact.writer import ArtifactWriter

# Scaled-down but alignment-preserving. The C++ path enforces M128 panels and
# K512 columns, so the probe needs hidden to be a multiple of 512 and every
# sharded width to be a multiple of 128. Real 27B widths (hidden 5120, inter
# 17408, 24/4 heads) would put the artifact at ~770 MB, which is too heavy for a
# routine test; these values keep the same geometry rules at 1/100th the size.
HIDDEN = 512
INTER = 1024
VOCAB = 512
ATTN_HEADS, ATTN_KV, ATTN_DIM = 8, 2, 64
GDN_KEY_HEADS, GDN_VALUE_HEADS, GDN_DIM = 8, 16, 64
CONV_KERNEL = 4

Q_WIDTH = ATTN_HEADS * ATTN_DIM          # 512
KV_WIDTH = ATTN_KV * ATTN_DIM            # 128
GDN_QK = GDN_KEY_HEADS * GDN_DIM         # 512
GDN_V = GDN_VALUE_HEADS * GDN_DIM        # 1024


def _gpt2_byte_vocab():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def tokenizer_resources():
    byte_vocab = _gpt2_byte_vocab()
    vocab = dict(byte_vocab)
    tok_json = json.dumps({
        "version": "1.0",
        "normalizer": None,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"},
                    "behavior": "Isolated",
                    "invert": False,
                },
                {"type": "ByteLevel", "add_prefix_space": False, "use_regex": False},
            ],
        },
        "decoder": {"type": "ByteLevel"},
        "post_processor": None,
        "added_tokens": [
            {"id": 256, "content": "</think>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": False},
            {"id": 257, "content": "<|endoftext|>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
        ],
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": "",
            "end_of_word_suffix": "",
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": [],
        },
    }).encode("utf-8")
    tok_cfg = json.dumps({"eos_token": "<|endoftext|>"}).encode("utf-8")
    gen_cfg = json.dumps({"eos_token_id": [257]}).encode("utf-8")
    chat_tpl = b"{% for m in messages %}{{ m['content'] }}{% endfor %}"
    return {
        "tokenizer.json": tok_json,
        "tokenizer_config.json": tok_cfg,
        "generation_config.json": gen_cfg,
        "chat_template.jinja": chat_tpl,
    }


def bf16_bytes(array: np.ndarray) -> bytes:
    u32 = np.asarray(array, dtype=np.float32).view(np.uint32)
    return ((u32 + 0x7FFF + ((u32 >> 16) & 1)) >> 16).astype(np.uint16).tobytes()


def pq8_payload(rng, n: int, k: int, scale: float = 0.02) -> bytes:
    """`pq_channel_m128_v1` payload: int8 codes then per-M128 co/ci scale panels."""
    geom = pquant_geometry("pq_int8_channel_bf16", (n, k))
    buf = bytearray(geom["payload_bytes"])
    codes = rng.integers(-40, 41, size=(n, k), dtype=np.int8)
    buf[0 : n * k] = codes.tobytes()
    co = np.full(128, scale, dtype=np.float32)
    ci = rng.uniform(0.6, 1.4, size=k).astype(np.float32)
    for panel in range(n // 128):
        off = geom["scale_offset"] + panel * geom["scale_row_bytes"]
        buf[off : off + 256] = bf16_bytes(co)
        buf[off + 256 : off + 256 + 2 * k] = bf16_bytes(ci)
    assert len(buf) == encoded_size("pq_channel_m128_v1", "pq_int8_channel_bf16", (n, k))
    return bytes(buf)


def build(path: Path, seed: int = 11) -> Path:
    rng = np.random.default_rng(seed)
    specs: list = []
    payloads: dict[str, bytes] = {}
    bindings: dict[str, dict] = {}
    uses: list[dict] = []
    resources: dict[str, str] = {}
    for name, raw in tokenizer_resources().items():
        object_id = f"res/{name}"
        specs.append(ResourceSpec(object_id, len(raw)))
        payloads[object_id] = raw
        resources[name] = object_id

    def bf16(object_id: str, role: str, shape, std: float = 0.05) -> None:
        data = rng.normal(0.0, std, size=shape).astype(np.float32)
        specs.append(TensorSpec(object_id, tuple(shape), "bf16", "contiguous_le_v1"))
        payloads[object_id] = bf16_bytes(data)
        bindings[role] = {"object": object_id}

    def f32(object_id: str, role: str, shape, value: float) -> None:
        data = np.full(shape, value, dtype=np.float32)
        specs.append(TensorSpec(object_id, tuple(shape), "fp32", "contiguous_le_v1"))
        payloads[object_id] = np.ascontiguousarray(data).tobytes()
        bindings[role] = {"object": object_id}

    def pq8(object_id: str, n: int, k: int, rows: list[tuple[str, int, int]]) -> None:
        """One encoded parent holding several row-banded roles."""
        specs.append(
            TensorSpec(object_id, (n, k), "pq_int8_channel_bf16", "pq_channel_m128_v1")
        )
        payloads[object_id] = pq8_payload(rng, n, k)
        for role, r0, r1 in rows:
            if r0 == 0 and r1 == n:
                bindings[role] = {"object": object_id}
            else:
                bindings[role] = {"parts": [{"object": object_id, "range": [r0 * k, r1 * k]}]}

    def use(parameter: str, input_name: str, policy: str = "AllowA8") -> None:
        uses.append({"parameter": parameter, "input": input_name,
                     "activation_policy": policy})

    # Embedding and output head share one parent.
    pq8("obj/embed_head", VOCAB, HIDDEN,
        [("text/token_embedding", 0, VOCAB), ("text/output_head", 0, VOCAB)])
    use("text/output_head", "text/final_hidden")

    # --- full attention layer (index 0) ---
    # Final norm sits between the last layer and the output head.
    bf16("obj/final_norm", "text/final_norm", (HIDDEN,))

    a = "text/layers/0/"
    bf16("obj/a/input_norm", a + "input_norm", (HIDDEN,))
    bf16("obj/a/post_norm", a + "post_attention_norm", (HIDDEN,))
    bf16("obj/a/q_norm", a + "attention/query_norm", (ATTN_DIM,))
    bf16("obj/a/k_norm", a + "attention/key_norm", (ATTN_DIM,))
    pq8("obj/a/attn_in", 2 * Q_WIDTH + 2 * KV_WIDTH, HIDDEN,
        [(a + "attention/query", 0, Q_WIDTH),
         (a + "attention/key", Q_WIDTH, Q_WIDTH + KV_WIDTH),
         (a + "attention/gate", Q_WIDTH + KV_WIDTH, 2 * Q_WIDTH + KV_WIDTH),
         (a + "attention/value", 2 * Q_WIDTH + KV_WIDTH, 2 * Q_WIDTH + 2 * KV_WIDTH)])
    pq8("obj/a/attn_out", HIDDEN, Q_WIDTH, [(a + "attention/output", 0, HIDDEN)])
    for band in ("query", "key", "value", "gate"):
        use(a + "attention/" + band, a + "mixer_input")
    use(a + "attention/output", a + "attention/gated_output")
    pq8("obj/a/mlp_gu", 2 * INTER, HIDDEN,
        [(a + "mlp/gate", 0, INTER), (a + "mlp/up", INTER, 2 * INTER)])
    pq8("obj/a/mlp_down", HIDDEN, INTER, [(a + "mlp/down", 0, HIDDEN)])
    use(a + "mlp/gate", a + "ffn_input"); use(a + "mlp/up", a + "ffn_input")
    use(a + "mlp/down", a + "mlp/product")

    # --- GDN layer (index 1) ---
    g = "text/layers/1/"
    bf16("obj/g/input_norm", g + "input_norm", (HIDDEN,))
    bf16("obj/g/post_norm", g + "post_attention_norm", (HIDDEN,))
    pq8("obj/g/gdn_in", 2 * GDN_QK + 2 * GDN_V, HIDDEN,
        [(g + "gdn/query", 0, GDN_QK),
         (g + "gdn/key", GDN_QK, 2 * GDN_QK),
         (g + "gdn/value", 2 * GDN_QK, 2 * GDN_QK + GDN_V),
         (g + "gdn/z", 2 * GDN_QK + GDN_V, 2 * GDN_QK + 2 * GDN_V)])
    pq8("obj/g/gdn_out", HIDDEN, GDN_V, [(g + "gdn/output", 0, HIDDEN)])
    for band in ("query", "key", "value", "z"):
        use(g + "gdn/" + band, g + "mixer_input")
    use(g + "gdn/output", g + "gdn/gated_output")
    pq8("obj/g/mlp_gu", 2 * INTER, HIDDEN,
        [(g + "mlp/gate", 0, INTER), (g + "mlp/up", INTER, 2 * INTER)])
    pq8("obj/g/mlp_down", HIDDEN, INTER, [(g + "mlp/down", 0, HIDDEN)])
    use(g + "mlp/gate", g + "ffn_input"); use(g + "mlp/up", g + "ffn_input")
    use(g + "mlp/down", g + "mlp/product")
    bf16("obj/g/a_proj", g + "gdn/a_projection", (GDN_VALUE_HEADS, HIDDEN), std=0.02)
    use(g + "gdn/a_projection", g + "mixer_input", "A16Only")
    bf16("obj/g/b_proj", g + "gdn/b_projection", (GDN_VALUE_HEADS, HIDDEN), std=0.02)
    use(g + "gdn/b_projection", g + "mixer_input", "A16Only")
    # conv is [CONV_KERNEL, 2*qk + v]; TP halves each band into the shard
    bf16("obj/g/conv", g + "gdn/convolution", (CONV_KERNEL, 2 * GDN_QK + GDN_V), std=0.05)
    bf16("obj/g/norm", g + "gdn/norm", (GDN_DIM,), std=0.02)
    f32("obj/g/a_log", g + "gdn/a_log", (GDN_VALUE_HEADS,), -1.0)
    f32("obj/g/dt_bias", g + "gdn/dt_bias", (GDN_VALUE_HEADS,), 0.0)

    config = {
        "architectures": ["Qwen3_5ForCausalLM"],
        "model_type": "qwen3_5_text",
        "hidden_size": HIDDEN,
        "vocab_size": VOCAB,
        "num_hidden_layers": 2,
        "max_position_embeddings": 8192,
        "tie_word_embeddings": True,
        "rms_norm_eps": 1e-6,
        "layer_types": ["full_attention", "linear_attention"],
        "num_attention_heads": ATTN_HEADS,
        "num_key_value_heads": ATTN_KV,
        "head_dim": ATTN_DIM,
        "rope_parameters": {
            "rope_theta": 10000000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [3, 3, 2],  # sum must equal rotary_dim/2 = (64*0.25)/2 = 8
        },
        "linear_num_key_heads": GDN_KEY_HEADS,
        "linear_key_head_dim": GDN_DIM,
        "linear_num_value_heads": GDN_VALUE_HEADS,
        "linear_value_head_dim": GDN_DIM,
        "linear_conv_kernel_dim": CONV_KERNEL,
        "intermediate_size": INTER,
    }

    with ArtifactWriter(path, specs, components={"text": {"config": config, "resources": resources}},
                        bindings=bindings, uses=uses,
                        metadata={"name": "tp-shard-probe"}) as writer:
        for object_id, raw in payloads.items():
            writer.write_object(object_id, raw)
    return path


if __name__ == "__main__":
    target = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/one_layer.cache")
    build(target)
    print(f"wrote {target} ({target.stat().st_size / 1e6:.1f} MB)")
