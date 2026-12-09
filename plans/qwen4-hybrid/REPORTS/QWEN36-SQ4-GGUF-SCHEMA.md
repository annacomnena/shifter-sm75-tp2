# Qwen3.6-35B-A3B-SQ4 GGUF Schema & Quantization Recipe Audit

Source inspected before removal: `models/Qwen3.6-35B-A3B-SQ4.gguf` (`21,906,989,344 B` / `21 GiB`, GGUF v3, `1138` tensors, `6` metadata KVs).

## 1. Metadata & Contract (`shifter.*`)

- `general.architecture`: `qwen35moe`
- `general.name`: `Qwen3.6-35B-A3B-SQ4_0`
- `shifter.schema`: `shifter-ggml-0.1`
- `shifter.profile`: `qwen35-mapped-sq`
- `shifter.required_features`: `["channel-scales-v1", "packed-projection-v1", "qwen-projection-map-v1", "row-domains-v1", "signed-hadamard-v1"]`
- `shifter.model_map` (`10,183,729` bytes JSON):
  - `name`: `Qwen3.6-35B-A3B-SQ4_0`
  - `preset`: `SQ4`
  - `version`: `1`
  - `scope`: `["text", "mtp", "optimized_proposal"]`
  - `contract`:
    - `format_version`: `ggml-qwen35-mapped-0.1`
    - `execution_profile`: `protected-a8`
    - `required_features`: `["channel-scales", "embedded-resources", "logical-slices", "protected-a8", "signed-hadamard-512", "typed-cores"]`
  - `model_components.text.config`: `qwen3_5_moe_text`, `40` layers (3:1 `linear_attention` : `full_attention`), `hidden_size=2048`, `num_experts=256`, `num_experts_per_tok=8`, `moe_intermediate_size=512`, `shared_expert_intermediate_size=512`, `vocab_size=248320`, `max_position_embeddings=262144`, `rope_parameters={rope_theta=10000000.0, partial_rotary_factor=0.25, mrope_section=[11, 11, 10]}` (no PLE, no HC, no indexer).
  - `model_components.mtp.config`: `Qwen3_5MoeMTP` (`mtp.layers.0`).

## 2. Quantization Recipe & Tensor Breakdown (`552` logical weights / `1138` GGUF tensors)

| Role | Count | Codec | GGUF Type | Rotation / Signs | Activation Policy |
|---|---:|---|---|---|---|
| Non-expert linear (`gdn/query,key,value,z`, `gdn/output`, `attention/query,key,gate,value`, `attention/output`, `moe/shared/{gate,up,down}`) across 40 text layers | `160` (`+1`? total `161` w/ `rot=None`) | `int8-channel-v1` | `2130968584` (`scale_in`/`scale_out` BF16 `type=30`) | None | `a8` |
| Small controls & norms & embeddings (`gdn/{a_projection,b_projection,convolution,norm}`, `attention/{query_norm,key_norm}`, `moe/{router,shared_score}`, layer norms, `token_embedding`) | `239` | `bf16` | `30` (`F16/BF16` slot) | None | `a16` (`input_norm` etc. non-linear) |
| GDN continuous scalars (`gdn/a_log`, `gdn/dt_bias`) | `60` | `fp32` | `0` (`F32`) | None | N/A |
| Routed expert `gate_up` (`layers 0..39`, `256` experts/layer) | `40` banks | `sq4-g8-a1s1-v1` (`bits=4, group=8, append=1, shift=1, append_then_shift, unsigned_append`) | `2130904220` | `normalized_signed_hadamard` (`block=512`, `.signs`) | `a8` |
| Routed expert `down` (`layers 0..33, 35..37`) | `37` banks | `sq5-g8-a1s1-v1` (`bits=5, group=8, append=1, shift=1`) | `2130904221` | `normalized_signed_hadamard` (`block=512`, `.signs`) | `a8` |
| Routed expert `down` sensitive late layers (**`layers 34, 38, 39`**) | `3` banks | `sq6-g8-a1s1-v1` (`bits=6, group=8, append=1, shift=1`) | `2130904222` | `normalized_signed_hadamard` (`block=512`, `.signs`) | `a8` |
| LM Head (`text.output_head`, `[248320, 2048]`) | `1` | `sq6-g8-a1s1-v1` | `2130904222` | `normalized_signed_hadamard` (`block=512`, `.signs`) | `a8` |
| MTP layer (`mtp.input_projection`, `mtp.layers.0.attention.*`, `mtp.layers.0.moe.{shared,experts}`) | `7` quantized (`+bf16` router/norms) | `int8-channel-h512-v1` | `2130968584` (with `.signs`) | `normalized_signed_hadamard` (`block=512`, `.signs`) | `a16` (`256*3 = 768` expert uses) |
| Embedded frontend resources (`tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`, `generation_config.json`) | `4` | `resource` | `24` | None | N/A |

## 3. Takeaways for Qwen4-35B-A3B SM75 Optimization (Post-Text-Bringup)

1. **Main-body non-expert linear projections**: Upstream uses **`int8-channel-v1` + `a8` WITHOUT Hadamard rotation** for all `gdn/query..z`, `gdn/output`, `attention/query..value`, `attention/output`, and `moe/shared/*`. This directly saves ~50% of linear projection bytes (for Qwen4's `3.11 GiB` non-expert layers -> ~`1.55 GiB`) without needing `H512` overhead on non-expert mixers.
2. **LM Head compression**: Upstream quantizes `text.output_head` (`[248320, 2048]`, `~970 MiB` in BF16) to **`sq6-g8-a1s1-v1` + H512 `.signs` + `a8`**, cutting head VRAM/file footprint by ~60%.
3. **Selective late-layer MoE `down` upgrade**: Layers `34, 38, 39` upgrade routed expert `down` from `sq5-g8-a1s1-v1` to **`sq6-g8-a1s1-v1`** (plus `.signs` on all routed experts `gate/up/down`).
4. **Control & tiny weights stay `bf16` / `fp32`**: `gdn/a_projection`, `gdn/b_projection`, `moe/router`, `moe/shared_score`, norms, conv1d stay `bf16`; `a_log`, `dt_bias` stay `fp32`.
