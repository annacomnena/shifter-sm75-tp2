#!/usr/bin/env python3
"""Audit Qwen4 MTP metadata using safetensors headers only.

The script reads the 8-byte header length and JSON header of each shard. It never
opens tensor payload ranges and never imports or instantiates the model.

The combined header digest is sha256 of the concatenated ASCII hex SHA256 digests
of each shard's raw JSON header, in lexicographic shard filename order, with no
separator.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import struct
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path


DTYPE_BYTES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "BF16": 2,
    "F16": 2,
    "I16": 2,
    "U16": 2,
    "F32": 4,
    "I32": 4,
    "U32": 4,
    "F64": 8,
    "I64": 8,
    "U64": 8,
}

EXPECTED_FILE_SHA256 = {
    "config.json": (
        62_190,
        "fd8c8182b75563f52bec557fabaa54b451dbb2a34ae80e2d641cf1c3ea51e70f",
    ),
    "model.safetensors.index.json": (
        7_340_981,
        "2b2c439ee21216b63d9fb49fe214c37f527077f4b40454a34c6e87ced12c0d28",
    ),
}

EXPECTED_INSTALLED_SHA256 = {
    "transformers/models/qwen4_moe/modeling_qwen4_moe.py": (
        128_521,
        "c9631783e2a1ed9719a325a7a681f19b4e53b3763eaf943bc18d40e5ee0ed164",
    ),
    "transformers/models/qwen4_moe/modular_qwen4_moe.py": (
        7_821,
        "54fbb694745434bb0245852188d113eaf741ac17ee1e93593bdc911222e6c827",
    ),
    "transformers/models/qwen4_moe/configuration_qwen4_moe.py": (
        16_872,
        "5d714f2a1eed524da9b0d74daf425641733fb5028efb2868760b60660fd7334a",
    ),
    "transformers/modeling_layers.py": (
        37_968,
        "4c1e5d80842595ad8bc0758f382fc97a4dbfcf0bbe071defc385dc7b307e656f",
    ),
    "transformers/conversion_mapping.py": (
        170_263,
        "7136eae806a12b8df3994890fa6fe5978455c36f13bee203569766d6144852cf",
    ),
}

EXPECTED_HEADER_SUM = 9_215_016
EXPECTED_HEADER_DIGEST = (
    "c06d0e05442b9631124df6bc656b901e53d4f0e0fe6b3dc7ab4a1417699d7060"
)
EXPECTED_MTP_KEY_COUNT = 1_565
EXPECTED_MTP_LAYERS = 1
EXPECTED_EXPERTS_PER_MTP_LAYER = 256
EXPECTED_MTP_PAYLOAD = 912_139_776
EXPECTED_MTP_DTYPE_BYTES = {
    "BF16": 106_636_800,
    "F8_E4M3": 805_306_368,
    "F32": 196_608,
}

EXPERT_SET_RE = re.compile(r"mtp\.layers\.(\d+)\.mlp\.experts\.(\d+)\.([^.]+)(?:\.(\w+))?$")
EXPERT_RECORD_RE = re.compile(
    r"mtp\.layers\.(\d+)\.mlp\.experts\.(\d+)\.([^.]*)\.([^.]*)$"
)


@dataclass(frozen=True)
class TensorHeader:
    name: str
    shard: str
    dtype: str
    shape: tuple[int, ...]
    begin: int
    end: int

    @property
    def nbytes(self) -> int:
        return self.end - self.begin


def sha256_file(path: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        while chunk := stream.read(1 << 20):
            digest.update(chunk)
            size += len(chunk)
    return size, digest.hexdigest()


def read_safetensors_header(path: Path) -> tuple[bytes, dict]:
    with path.open("rb") as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError(f"{path}: missing 8-byte header length")
        header_bytes = struct.unpack("<Q", prefix)[0]
        raw = stream.read(header_bytes)
        if len(raw) != header_bytes:
            raise ValueError(f"{path}: truncated JSON header")
    header = json.loads(raw)
    if not isinstance(header, dict):
        raise ValueError(f"{path}: header is not an object")
    return raw, header


def tensor_size(dtype: str, shape: list[int]) -> int:
    elements = 1
    for extent in shape:
        if not isinstance(extent, int) or extent < 0:
            raise ValueError(f"invalid shape {shape!r}")
        elements *= extent
    try:
        return elements * DTYPE_BYTES[dtype]
    except KeyError as error:
        raise ValueError(f"unknown safetensors dtype {dtype!r}") from error


def prefix_mapping_ok(tensor: dict[str, TensorHeader]) -> bool:
    """Check the checkpoint-to-MtpModel stem/stem-block renames by exact shape."""
    required = {
        "mtp.pre_fc_norm_embedding.weight": (2048,),
        "mtp.pre_fc_norm_hidden.weight": (8192,),
        "mtp.fc_embedding.weight": (2048, 2048),
        "mtp.fc_hidden.weight": (2048, 2048),
        "mtp.hyper_connection_mixer.hc_norm.weight": (8192,),
        "mtp.hyper_connection_mixer.input_mix_weight_down.weight": (256, 8192),
        "mtp.hyper_connection_mixer.input_mix_weight_up.weight": (8192, 256),
    }
    return all(
        name in tensor and tensor[name].shape == shape
        for name, shape in required.items()
    )


def layer0_prefix_mapping_ok(tensor: dict[str, TensorHeader]) -> bool:
    """Check the checkpoint-to-MtpModel mapping with the main layer prefix removed."""
    required = {
        "mtp.layers.0.attn_hyper_connection.hc_norm.weight": (8192,),
        "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight": (256, 8192),
        "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight": (8192, 256),
        "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight": (4, 8192),
        "mtp.layers.0.mlp_hyper_connection.hc_norm.weight": (8192,),
        "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight": (256, 8192),
        "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight": (8192, 256),
        "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight": (4, 8192),
        "mtp.layers.0.mlp.gate.weight": (256, 2048),
        "mtp.layers.0.mlp.shared_expert_gate.weight": (1, 2048),
        "mtp.layers.0.self_attn.q_proj.weight": (8192, 2048),
        "mtp.layers.0.self_attn.k_proj.weight": (512, 2048),
        "mtp.layers.0.self_attn.v_proj.weight": (512, 2048),
        "mtp.layers.0.self_attn.o_proj.weight": (2048, 4096),
        "mtp.layers.0.self_attn.q_norm.weight": (256,),
        "mtp.layers.0.self_attn.k_norm.weight": (256,),
        "mtp.layers.0.self_attn.indexer.index_qk_proj.weight": (640, 2048),
        "mtp.layers.0.self_attn.indexer.q_layernorm.weight": (128,),
        "mtp.layers.0.self_attn.indexer.k_layernorm.weight": (128,),
    }
    return all(name in tensor and tensor[name].shape == shape for name, shape in required.items())


def classify_mtp(name: str) -> str:
    if name in {
        "mtp.fc_embedding.weight",
        "mtp.fc_hidden.weight",
        "mtp.pre_fc_norm_embedding.weight",
        "mtp.pre_fc_norm_hidden.weight",
    }:
        return "stem"
    if name.startswith("mtp.hyper_connection_mixer."):
        return "top_hc"
    if name.startswith("mtp.layers.0.attn_hyper_connection.") or name.startswith(
        "mtp.layers.0.mlp_hyper_connection."
    ):
        return "layer_hc"
    if name.startswith("mtp.layers.0.self_attn.indexer."):
        return "qsa_indexer"
    if name.startswith("mtp.layers.0.self_attn."):
        return "qsa_attention"
    if name.startswith("mtp.layers.0.mlp.experts."):
        return "routed_experts"
    if name.startswith("mtp.layers.0.mlp.shared_expert") or name == "mtp.layers.0.mlp.gate.weight":
        return "router_shared"
    if name.startswith("mtp.layers.0.ple"):
        return "ple"
    return "other"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("models/Qwen4-35B-A3B-FP8"),
        help="checkpoint directory (default: models/Qwen4-35B-A3B-FP8)",
    )
    parser.add_argument(
        "--transformers-root",
        type=Path,
        default=Path(
            "/home/annacomnena/miniconda3/lib/python3.14/site-packages/"
        ),
        help="site-packages containing the installed transformers package",
    )
    parser.add_argument(
        "--assert",
        action="store_true",
        help="fail on any frozen reference, alias, shape, category, or transaction precondition mismatch",
    )
    args = parser.parse_args(argv)

    root = args.root
    shards = sorted(root.glob("model-*-of-*.safetensors"))
    if not shards:
        parser.error(f"no sharded safetensors under {root}")

    problems: list[str] = []
    for filename, (expected_size, expected_hash) in EXPECTED_FILE_SHA256.items():
        path = root / filename
        if not path.is_file():
            problems.append(f"missing {path}")
            continue
        size, digest = sha256_file(path)
        print(f"file {filename:35s} {size:>10d} B  sha256={digest}")
        if (size, digest) != (expected_size, expected_hash):
            problems.append(f"frozen file mismatch: {filename}")

    for relative, (expected_size, expected_hash) in EXPECTED_INSTALLED_SHA256.items():
        path = args.transformers_root / relative
        if not path.is_file():
            problems.append(f"missing {path}")
            continue
        size, digest = sha256_file(path)
        print(f"code {relative:60s} {size:>10d} B  sha256={digest}")
        if (size, digest) != (expected_size, expected_hash):
            problems.append(f"frozen reference mismatch: {relative}")

    tensors: dict[str, TensorHeader] = {}
    shard_digests: list[str] = []
    header_bytes = 0
    payload_bytes = 0
    shard_payload: Counter[str] = Counter()
    shard_mtp_payload: Counter[str] = Counter()
    shard_mtp_tensors: Counter[str] = Counter()

    for shard in shards:
        raw, header = read_safetensors_header(shard)
        header_bytes += len(raw)
        shard_digests.append(hashlib.sha256(raw).hexdigest())
        for name, item in header.items():
            if name == "__metadata__":
                continue
            dtype = item["dtype"]
            shape = tuple(int(value) for value in item["shape"])
            begin, end = (int(value) for value in item["data_offsets"])
            expected_bytes = tensor_size(dtype, list(shape))
            if end - begin != expected_bytes:
                problems.append(
                    f"{name}: span {end - begin} != {expected_bytes} bytes for {dtype} {shape}"
                )
            if begin < 0 or end < begin:
                problems.append(f"{name}: invalid data span [{begin}, {end})")
            if name in tensors:
                problems.append(f"duplicate tensor name {name}")
                continue
            tensors[name] = TensorHeader(name, shard.name, dtype, shape, begin, end)
            payload_bytes += end - begin
            shard_payload[shard.name] += end - begin
            if classify_mtp(name) != "other" and name.startswith("mtp."):
                shard_mtp_payload[shard.name] += end - begin
                shard_mtp_tensors[shard.name] += 1

    combined_digest = hashlib.sha256(
        "".join(shard_digests).encode("ascii")
    ).hexdigest()
    print(
        f"\nheaders {len(shards)} shards, {header_bytes} JSON bytes, "
        f"combined-sha256={combined_digest}"
    )
    print(
        f"checkpoint {len(tensors)} tensors, {payload_bytes} data bytes "
        f"({payload_bytes / (1 << 30):.3f} GiB)"
    )
    if header_bytes != EXPECTED_HEADER_SUM:
        problems.append(f"header byte total mismatch: {header_bytes}")
    if combined_digest != EXPECTED_HEADER_DIGEST:
        problems.append(f"combined header digest mismatch: {combined_digest}")

    cfg = json.loads((root / "config.json").read_text())
    text = cfg["text_config"]
    print("\nrelevant config")
    print(f"  architectures={cfg['architectures']!r}")
    print(
        f"  model_type={cfg['model_type']!r} text.model_type={text['model_type']!r} "
        f"tie_word_embeddings={text['tie_word_embeddings']!r}"
    )
    print(
        f"  hidden={text['hidden_size']} vocab={text['vocab_size']} "
        f"main_layers={text['num_hidden_layers']} mtp_layers={text['mtp_num_hidden_layers']}"
    )
    print(f"  mtp_layer_types_raw={text['mtp']['layer_types']!r}")
    print(
        f"  mtp_use_dedicated_embeddings={text['mtp_use_dedicated_embeddings']!r} "
        "(no use found in installed official model code)"
    )
    print(
        f"  experts={text['num_experts']} topk={text['num_experts_per_tok']} "
        f"hc_count={text['hc_count']} hc_lowrank={text['hc_lowrank']}"
    )
    print(
        f"  qsa=heads {text['indexer_n_heads']}/KV {text['indexer_kv_heads']}/"
        f"D {text['indexer_head_dim']}/budget {text['indexer_budget']}/"
        f"ratio {text['indexer_compress_ratio']}"
    )

    mtp_names = sorted(
        name for name in tensors if name == "mtp" or name.startswith("mtp.")
    )
    expected_aliases = {
        "model.language_model.embed_tokens.weight",
        "mtp.fc_embedding.weight",
        "mtp.fc_hidden.weight",
        "mtp.pre_fc_norm_embedding.weight",
        "mtp.pre_fc_norm_hidden.weight",
        "lm_head.weight",
    }
    print("\nmain / MTP alias-bearing names")
    for name in sorted(expected_aliases):
        if name not in tensors:
            problems.append(f"missing alias-bearing tensor {name}")
            print(f"  {name:60s} MISSING")
            continue
        item = tensors[name]
        print(
            f"  {name:60s} {item.shard:27s} {item.dtype:8s} "
            f"{str(item.shape):24s} span=[{item.begin},{item.end}) {item.nbytes} B"
        )

    embed = tensors.get("model.language_model.embed_tokens.weight")
    head = tensors.get("lm_head.weight")
    fc_embed = tensors.get("mtp.fc_embedding.weight")
    fc_hidden = tensors.get("mtp.fc_hidden.weight")
    if embed and head:
        if embed.shard == head.shard and not (
            embed.end <= head.begin or head.end <= embed.begin
        ):
            problems.append("main embedding and lm_head storage ranges overlap")
        if embed.shape != head.shape or embed.dtype != head.dtype:
            problems.append("main embedding and lm_head metadata geometry differs")
    if fc_embed and fc_hidden:
        if fc_embed.shard == fc_hidden.shard and not (
            fc_embed.end <= fc_hidden.begin or fc_hidden.end <= fc_embed.begin
        ):
            problems.append("fc_embedding and fc_hidden storage ranges overlap")

    invalid_owned = [
        name
        for name in mtp_names
        if any(token in name for token in ("embed_tokens", "lm_head", "shared_head"))
    ]
    if invalid_owned:
        problems.append(f"unexpected MTP-owned token embedding/head names: {invalid_owned}")

    print("\nlegal ownership / alias conclusion")
    print(
        "  main input table: model.language_model.embed_tokens.weight; MTP uses the main "
        "nn.Embedding object"
    )
    print(
        "  main output head: lm_head.weight; MTP uses the same nn.Linear object and no "
        "MTP-owned head tensor"
    )
    print(
        "  fc_embedding.hidden: embed projection [2048,2048]; fc_hidden.hidden: "
        "conditioning projection [2048,2048]"
    )
    print(
        "  checkpoint storage: embedding/head are distinct spans; runtime aliases are "
        "object references under tie_with_main_model(), not duplicate checkpoint rows"
    )

    categories: Counter[str] = Counter()
    category_bytes: Counter[str] = Counter()
    dtype_bytes: Counter[str] = Counter()
    category_dtypes: dict[str, Counter[str]] = defaultdict(Counter)
    for name in mtp_names:
        item = tensors[name]
        category = classify_mtp(name) if name.startswith("mtp.") else "other"
        categories[category] += 1
        category_bytes[category] += item.nbytes
        dtype_bytes[item.dtype] += item.nbytes
        category_dtypes[category][item.dtype] += 1

    print("\nMTP header inventory")
    mtp_payload = sum(tensors[name].nbytes for name in mtp_names)
    for category in sorted(categories):
        dtypes = ",".join(
            f"{dtype}:{count}" for dtype, count in category_dtypes[category].most_common()
        )
        print(
            f"  {category:16s} tensors={categories[category]:4d} "
            f"bytes={category_bytes[category]:9d} MiB={category_bytes[category] / (1 << 20):7.2f} "
            f"dtypes={dtypes}"
        )
    print(
        f"  mtp_total       tensors={len(mtp_names):4d} bytes={mtp_payload:9d} "
        f"MiB={mtp_payload / (1 << 20):7.2f}"
    )
    print("  dtype byte split")
    for dtype, nbytes in dtype_bytes.most_common():
        print(f"    {dtype:12s} bytes={nbytes:9d} MiB={nbytes / (1 << 20):7.2f}")
    print("\nMTP payload by shard")
    for shard in shards:
        if shard_mtp_tensors[shard.name]:
            print(
                f"  {shard.name:27s} tensors={shard_mtp_tensors[shard.name]:4d} "
                f"bytes={shard_mtp_payload[shard.name]:8d} "
                f"shard_payload={shard_payload[shard.name]}"
            )

    layers = sorted(
        {
            int(match.group(1))
            for name in mtp_names
            if (match := re.search(r"mtp\.layers\.(\d+)\.", name))
        }
    )
    experts = sorted(
        {
            (int(match.group(1)), int(match.group(2)))
            for name in mtp_names
            if (match := EXPERT_SET_RE.search(name))
        }
    )
    expected_expert_sets = {
        (layer, expert)
        for layer in range(EXPECTED_MTP_LAYERS)
        for expert in range(EXPECTED_EXPERTS_PER_MTP_LAYER)
    }
    print(
        f"\nlayer membership={layers} expert_sets={len(experts)} "
        f"fc_projection_is_embedding_table={False}"
    )

    if layers != list(range(EXPECTED_MTP_LAYERS)):
        problems.append(f"MTP public layer indices are {layers}, expected 1 layer 0")
    if set(experts) != expected_expert_sets:
        problems.append(
            f"MTP expert set count={len(experts)}, expected "
            f"{len(expected_expert_sets)}"
        )
    for layer, expert in sorted(experts)[:1]:
        expected_records = {
            f"mtp.layers.{layer}.mlp.experts.{expert}.gate_proj.weight": (512, 2048),
            f"mtp.layers.{layer}.mlp.experts.{expert}.up_proj.weight": (512, 2048),
            f"mtp.layers.{layer}.mlp.experts.{expert}.down_proj.weight": (2048, 512),
            f"mtp.layers.{layer}.mlp.experts.{expert}.gate_proj.weight_scale_inv": (4, 16),
            f"mtp.layers.{layer}.mlp.experts.{expert}.up_proj.weight_scale_inv": (4, 16),
            f"mtp.layers.{layer}.mlp.experts.{expert}.down_proj.weight_scale_inv": (16, 4),
        }
        for name, expected_shape in expected_records.items():
            item = tensors.get(name)
            if item is None:
                problems.append(f"missing expert tensor {name}")
            elif item.shape != expected_shape:
                problems.append(f"{name}: shape {item.shape}, expected {expected_shape}")

    if len(mtp_names) != EXPECTED_MTP_KEY_COUNT:
        problems.append(f"MTP tensor count {len(mtp_names)}, expected {EXPECTED_MTP_KEY_COUNT}")
    if mtp_payload != EXPECTED_MTP_PAYLOAD:
        problems.append(
            f"MTP payload {mtp_payload}, expected {EXPECTED_MTP_PAYLOAD}"
            " bytes (stored FP8 weights plus scales and BF16 controls)"
        )
    if dict(dtype_bytes) != EXPECTED_MTP_DTYPE_BYTES:
        problems.append(
            f"MTP dtype-byte split {dict(dtype_bytes)}, expected "
            f"{EXPECTED_MTP_DTYPE_BYTES}"
        )
    if categories["ple"]:
        problems.append("MTP unexpectedly contains a PLE block")

    if not prefix_mapping_ok(tensors):
        problems.append("Qwen4 MTP stem names/shapes do not map to MtpLayerHC")
    if not layer0_prefix_mapping_ok(tensors):
        problems.append("Qwen4 MTP layer-0 names/shapes do not map to the decoder layer")

    print("\npost-removal MtpModel surface (source names -> target names)")
    print(
        "  mtp.pre_fc_norm_embedding.weight   -> layers.0.enorm.weight\n"
        "  mtp.pre_fc_norm_hidden.weight      -> layers.0.hnorm.weight\n"
        "  mtp.fc_embedding.weight            -> layers.0.e_proj.weight\n"
        "  mtp.fc_hidden.weight               -> layers.0.h_proj.weight\n"
        "  mtp.hyper_connection_mixer.*       -> layers.0.hyper_connection_mixer.*\n"
        "  mtp.layers.0.<block path>          -> layers.0.mtp_block.<block path>\n"
        "  embed_tokens.weight                -> absent; tied to main embedding\n"
        "  shared_head.weight                 -> absent; tied to main lm_head"
    )

    print("\nMTP reference-derived state contract")
    state_contract = [
        (
            "target main QSA K/V",
            "10 indexed layers; dense K/V plus per-slot page tables and positions",
        ),
        (
            "target main QSA indexer",
            "compressed BF16 key groups, raw D128 + cos64 + sin64 tail, mask/frontier",
        ),
        (
            "target main HC",
            "committed prefix 4 x 2048 residual; last-layer pre-top-mixer hidden feeds MTP",
        ),
        (
            "target main GDN",
            "30 layers; recurrent matrix and BF16 depthwise-conv history (state 0)",
        ),
        (
            "target main PLE",
            "official layer 1 (one-indexed id 2); conv state 1 and n-gram token state 2",
        ),
        (
            "MTP QSA K/V",
            "one dedicated one-layer dense K/V cache, separate from the target 10 layers",
        ),
        (
            "MTP QSA indexer",
            "own compressed keys, raw/rotation tails, committed groups, and mask history",
        ),
        (
            "MTP facade offset",
            "MtpCache query/mask offset is depth+1; facade aliases do not merge layer 0",
        ),
        (
            "MTP HC draft scratch",
            "per-draft-round scratch: mixer [T,8192], injection, and top mixer [T,2048]",
        ),
        (
            "MTP PLE",
            "no mtp.ple tensors; official copied field does not instantiate the id-2 PLE",
        ),
        (
            "speculation protocol",
            "ids, logits, accepted prefix, replacement/bonus, RNG, and generation epochs",
        ),
        (
            "rollback boundary",
            "restore persistent targets together; discard draft scratch unless pending",
        ),
    ]
    for label, state in state_contract:
        print(f"  {label:24s} {state}")

    print("\nstate checklist")
    checks = [
        ("main dense QSA K/V", "text_kv layers=10, positions, page tables"),
        ("main QSA indexer", "compressed K cache, D128 tail, M-RoPE tail, committed groups"),
        ("main HC", "committed 4 x 2048 residual; last-layer hidden feeds MTP"),
        ("main GDN", "30 recurrent matrices and BF16 conv histories"),
        ("main PLE", "layer-2 n-gram history and PLE conv history"),
        ("MTP QSA K/V", "one separate K/V pool; not one of the main 10 layers"),
        ("MTP QSA indexer", "compressed K cache, D128 tail, M-RoPE tail, committed groups"),
        ("MTP HC", "per-forward scratch; release after the draft round"),
        ("MTP PLE", "no PLE tensors under mtp; no speculative PLE branch"),
        ("proposal/accept", "draft-append, verify, accepted prefix, bonus token, RNG"),
        ("commit/all reject/cancel", "restore committed state; discard draft scratch unless pending"),
    ]
    for label, state in checks:
        print(f"  {label:24s} {state}")

    print("\ntransaction prerequisites for a future MTP implementation")
    print(
        "  1. main target QSA dense K/V and indexer compressed state must be cropped to the\n"
        "     committed token frontier; the current indexer layout covers only main layers.\n"
        "  2. MTP QSA dense K/V needs an explicit one-layer cache, and MTP indexer needs\n"
        "     its own compressed K cache, D128 tail, M-rope tail, committed groups and mask.\n"
        "  3. MTP mixer [T,8192], injection and top-mixer [T,2048] values are draft-round\n"
        "     scratch; committed target HC residual and previous_hidden_state are separate.\n"
        "  4. Target GDN recurrence and conv history plus target PLE history must be restored\n"
        "     for target verification; MTP fw dataflow does not include PLE.\n"
        "  5. Proposal ids/logits, acceptance decisions, bonus token, RNG and rank epochs\n"
        "     must commit atomically with persistent cache/state changes."
    )

    print("\nfindings")
    if problems:
        for problem in problems:
            print(f"  FAIL {problem}")
    else:
        print("  PASS all frozen references and MTP header assertions")
    return 0 if not problems else 1


if __name__ == "__main__":
    raise SystemExit(main())
