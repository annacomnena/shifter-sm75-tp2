#!/usr/bin/env python3
"""Validate a full Qwen4 dense-W8 artifact against its source artifact."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys


REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO / "components/shifter-runtime/src"))

from shifter.weights.adapters.native_artifact.reader import Artifact  # noqa: E402
from shifter.weights.adapters.native_artifact.schema import (  # noqa: E402
    ResourceObject,
    TensorObject,
)


FORMAT = "pq_int8_channel_bf16"
LAYOUT = "pq_channel_m128_h512_v1"
GDN_ROLES = ("query", "key", "value", "z")
ATTENTION_ROLES = ("query", "key", "gate", "value")


def payload_sha256(artifact: Artifact, object_id: str, chunk_bytes: int) -> str:
    digest = hashlib.sha256()
    for chunk in artifact.iter_object(object_id, chunk_bytes=chunk_bytes):
        digest.update(chunk)
    return digest.hexdigest()


def expected_targets(config: dict) -> dict[str, tuple[int, ...]]:
    layer_types = config.get("layer_types")
    layers = config.get("num_hidden_layers")
    if not isinstance(layer_types, list) or type(layers) is not int:
        raise ValueError("text config lacks layer_types or num_hidden_layers")
    if len(layer_types) != layers:
        raise ValueError("layer_types does not match num_hidden_layers")

    hidden = config.get("hidden_size")
    qkv_rows = 2 * config["linear_num_key_heads"] * config["linear_key_head_dim"]
    qkv_rows += 2 * config["linear_num_value_heads"] * config["linear_value_head_dim"]
    attention_heads = config.get("num_attention_heads")
    attention_key_value_heads = config.get("num_key_value_heads")
    head_dim = config.get("head_dim")
    targets = {}
    for layer, layer_type in enumerate(layer_types):
        if layer_type == "linear_attention":
            physical = "gdn"
            qkv_shape = (qkv_rows, hidden)
            output_shape = (hidden, config.get("linear_num_value_heads") * config.get(
                "linear_value_head_dim"
            ))
        elif layer_type == "full_attention":
            physical = "attn"
            qkv_shape = (2 * attention_key_value_heads * head_dim
                         + 2 * attention_heads * head_dim, hidden)
            output_shape = (hidden, attention_heads * head_dim)
        else:
            raise ValueError(f"unsupported layer type {layer_type!r}")
        targets[f"text.layers.{layer}.{physical}.qkv"] = qkv_shape
        targets[f"text.layers.{layer}.{physical}.output"] = output_shape
    return targets


def expected_dense_uses(config: dict) -> set[str]:
    expected = set()
    for layer, layer_type in enumerate(config["layer_types"]):
        if layer_type == "linear_attention":
            logical = "gdn"
            roles = GDN_ROLES
        elif layer_type == "full_attention":
            logical = "attention"
            roles = ATTENTION_ROLES
        else:
            raise ValueError(f"unsupported layer type {layer_type!r}")
        for role in (*roles, "output"):
            expected.add(f"text/layers/{layer}/{logical}/{role}")
    return expected


def compare_uses(source: Artifact, candidate: Artifact, targets: set[str]) -> dict:
    source_uses = {
        (use["parameter"], use["input"]): use
        for use in source.directory.uses
    }
    candidate_uses = {
        (use["parameter"], use["input"]): use
        for use in candidate.directory.uses
    }
    if source_uses.keys() != candidate_uses.keys():
        raise ValueError("source and candidate use keys differ")

    changed = []
    for key, source_use in source_uses.items():
        candidate_use = candidate_uses[key]
        if key[0] in targets:
            expected = dict(source_use)
            expected["activation_policy"] = "AllowA8"
            if candidate_use != expected:
                raise ValueError(f"{key}: dense use differs from expected AllowA8 edit")
            if source_use["activation_policy"] != "A16Only":
                raise ValueError(
                    f"{key}: source activation is {source_use['activation_policy']!r}"
                )
            changed.append(key[0])
        elif candidate_use != source_use:
            raise ValueError(f"{key}: non-target use changed")
    if set(changed) != targets:
        raise ValueError(
            f"changed uses {len(changed)} != expected {len(targets)}"
        )
    return {
        "use_records": len(candidate.directory.uses),
        "changed_to_allow_a8": len(changed),
        "all_non_target_uses_identical": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--chunk-bytes", default=32 * 1024 * 1024, type=int)
    args = parser.parse_args()

    with Artifact.open(args.source) as source, Artifact.open(args.candidate) as candidate:
        source_ids = set(source.by_id)
        candidate_ids = set(candidate.by_id)
        if source_ids != candidate_ids:
            raise ValueError(
                f"object ids differ: source-only={sorted(source_ids - candidate_ids)[:5]}, "
                f"candidate-only={sorted(candidate_ids - source_ids)[:5]}"
            )
        if len(source.directory.objects) != 842:
            raise ValueError(f"source object count is {len(source.directory.objects)}, expected 842")
        if len(candidate.directory.objects) != 842:
            raise ValueError(
                f"candidate object count is {len(candidate.directory.objects)}, expected 842"
            )
        if source.directory.components != candidate.directory.components:
            raise ValueError("components differ")
        if source.directory.bindings != candidate.directory.bindings:
            raise ValueError("bindings differ")
        if source.directory.metadata != candidate.directory.metadata:
            raise ValueError("metadata differ")
        if source.directory.provenance != candidate.directory.provenance:
            raise ValueError("provenance differ")

        config = source.directory.components["text"]["config"]
        targets = expected_targets(config)
        target_ids = set(targets)
        dense_uses = expected_dense_uses(config)
        if len(targets) != 80:
            raise ValueError(f"expected 80 physical targets, derived {len(targets)}")
        if len(dense_uses) != 200:
            raise ValueError(f"expected 200 dense uses, derived {len(dense_uses)}")

        unchanged = 0
        for source_obj in source.directory.objects:
            candidate_obj = candidate.by_id[source_obj.id]
            if source_obj.id in target_ids:
                if not isinstance(source_obj, TensorObject) or not isinstance(
                    candidate_obj, TensorObject
                ):
                    raise ValueError(f"{source_obj.id}: target is not a tensor")
                if source_obj.shape != targets[source_obj.id]:
                    raise ValueError(
                        f"{source_obj.id}: source shape {source_obj.shape} != "
                        f"expected {targets[source_obj.id]}"
                    )
                if candidate_obj.shape != source_obj.shape:
                    raise ValueError(f"{source_obj.id}: candidate shape changed")
                if source_obj.format != "bf16" or source_obj.layout != "contiguous_le_v1":
                    raise ValueError(
                        f"{source_obj.id}: source encoding is "
                        f"{source_obj.format}/{source_obj.layout}"
                    )
                if candidate_obj.format != FORMAT or candidate_obj.layout != LAYOUT:
                    raise ValueError(
                        f"{source_obj.id}: candidate encoding is "
                        f"{candidate_obj.format}/{candidate_obj.layout}"
                    )
                continue

            if isinstance(source_obj, ResourceObject):
                if not isinstance(candidate_obj, ResourceObject):
                    raise ValueError(f"{source_obj.id}: object kind changed")
                if source_obj.encoding != candidate_obj.encoding:
                    raise ValueError(f"{source_obj.id}: resource encoding changed")
            elif isinstance(source_obj, TensorObject):
                if not isinstance(candidate_obj, TensorObject):
                    raise ValueError(f"{source_obj.id}: object kind changed")
                if source_obj.shape != candidate_obj.shape:
                    raise ValueError(f"{source_obj.id}: shape changed")
                if source_obj.format != candidate_obj.format:
                    raise ValueError(f"{source_obj.id}: format changed")
                if source_obj.layout != candidate_obj.layout:
                    raise ValueError(f"{source_obj.id}: layout changed")
            else:
                raise TypeError(source_obj)
            source_hash = payload_sha256(source, source_obj.id, args.chunk_bytes)
            candidate_hash = payload_sha256(
                candidate, candidate_obj.id, args.chunk_bytes
            )
            if source_hash != candidate_hash:
                raise ValueError(f"{source_obj.id}: unchanged payload differs")
            unchanged += 1

        if unchanged != 762:
            raise ValueError(f"verified {unchanged} unchanged objects, expected 762")
        use_summary = compare_uses(source, candidate, dense_uses)

        print(
            json.dumps(
                {
                    "source": str(args.source),
                    "candidate": str(args.candidate),
                    "source_artifact_id": source.artifact_id.hex(),
                    "candidate_artifact_id": candidate.artifact_id.hex(),
                    "object_count": len(candidate.directory.objects),
                    "physical_dense_targets": len(targets),
                    "unchanged_payloads_sha256_identical": unchanged,
                    "components_bindings_metadata_provenance_identical": True,
                    "candidate_files": len(candidate.directory.files),
                    "candidate_declared_file_bytes": candidate.file_bytes,
                    "layers": len(config["layer_types"]),
                    **use_summary,
                },
                indent=2,
                sort_keys=True,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
