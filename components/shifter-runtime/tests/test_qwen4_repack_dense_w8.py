"""CPU-only regression coverage for replacing Qwen4 dense parents with W8A8."""

from __future__ import annotations

import hashlib
from pathlib import Path
import sys

import numpy as np
import pytest


REPO = Path(__file__).resolve().parents[3]
for path in (
    REPO / "components/shifter-runtime/src",
    REPO / "components/shifter-quant/python",
    REPO / "tools/quantization",
):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def _sha256(artifact, object_id: str) -> str:
    digest = hashlib.sha256()
    for chunk in artifact.iter_object(object_id, chunk_bytes=32 * 1024):
        digest.update(chunk)
    return digest.hexdigest()


def _write_source(path: Path) -> None:
    from shifter.weights.adapters.native_artifact.schema import (
        ResourceSpec,
        TensorSpec,
    )
    from shifter.weights.adapters.native_artifact.writer import ArtifactWriter

    rng = np.random.default_rng(11)
    hidden = 512
    parents = {
        "text.layers.0.gdn.qkv": (10240, hidden),
        "text.layers.0.gdn.output": (hidden, 4096),
        "text.layers.1.attn.qkv": (10240, hidden),
        "text.layers.1.attn.output": (hidden, 4096),
    }
    bindings = {}
    uses = []
    for layer, group, roles in (
        (0, "gdn", ("query", "key", "value", "z")),
        (1, "attention", ("query", "key", "gate", "value")),
    ):
        physical = "gdn" if group == "gdn" else "attn"
        begin = 0
        for role, rows in zip(
            roles,
            (2048, 2048, 2048, 2048) if group == "gdn" else (4096, 256, 4096, 256),
        ):
            end = begin + rows * hidden
            bindings[f"text/layers/{layer}/{group}/{role}"] = {
                "parts": [
                    {
                        "object": f"text.layers.{layer}.{physical}.qkv",
                        "range": [begin, end],
                    }
                ]
            }
            uses.append(
                {
                    "parameter": f"text/layers/{layer}/{group}/{role}",
                    "input": f"text/layers/{layer}/mixer_input",
                    "activation_policy": "A16Only",
                    "auxiliaries": {},
                }
            )
            begin = end
        bindings[f"text/layers/{layer}/{group}/output"] = {
            "object": f"text.layers.{layer}.{physical}.output"
        }
        uses.append(
            {
                "parameter": f"text/layers/{layer}/{group}/output",
                "input": f"text/layers/{layer}/{group}/gated_output",
                "activation_policy": "A16Only",
                "auxiliaries": {},
            }
        )

    config = {
        "hidden_size": hidden,
        "num_hidden_layers": 2,
        "layer_types": ["linear_attention", "full_attention"],
    }
    resources = bytes(range(128))
    untouched = bytes(128 * 512)
    specs = [
        ResourceSpec("text.resource.tokenizer", len(resources)),
        TensorSpec(
            "text.layers.0.moe.experts.gate_up",
            (128, 512),
            "pq_int8_channel_bf16",
            "pq_channel_m128_v1",
        ),
    ]
    specs.extend(
        TensorSpec(object_id, shape, "bf16", "contiguous_le_v1")
        for object_id, shape in parents.items()
    )
    with ArtifactWriter(
        path,
        specs,
        components={
            "text": {
                "config": config,
                "resources": {"tokenizer": "text.resource.tokenizer"},
            }
        },
        bindings=bindings,
        uses=uses,
        metadata={"purpose": "dense-w8-repack-test"},
    ) as writer:
        writer.write_object("text.resource.tokenizer", resources)
        for object_id, shape in parents.items():
            values = rng.normal(size=shape).astype(np.float32)
            words = (values.view(np.uint32) >> 16).astype("<u2")
            writer.write_object(object_id, words.tobytes())
        writer.write_object(
            "text.layers.0.moe.experts.gate_up",
            bytes(writer.by_id["text.layers.0.moe.experts.gate_up"].bytes),
        )


def test_repack_replaces_dense_parents_and_grants_a8(tmp_path: Path):
    import qwen4_repack_dense_w8 as convert
    from shifter.weights.adapters.native_artifact.reader import Artifact

    source_path = tmp_path / "bf16.shiftr"
    output_path = tmp_path / "w8a8.shiftr"
    _write_source(source_path)
    convert.repack(source_path, output_path, iterations=1, device="cpu")

    with Artifact.open(source_path) as source, Artifact.open(output_path) as output:
        assert source.directory.bindings == output.directory.bindings
        assert source.directory.components == output.directory.components
        assert source.directory.metadata == output.directory.metadata
        for layer, group in ((0, "gdn"), (1, "attention")):
            physical = "gdn" if group == "gdn" else "attn"
            for object_id in (
                f"text.layers.{layer}.{physical}.qkv",
                f"text.layers.{layer}.{physical}.output",
            ):
                obj = output.by_id[object_id]
                assert obj.format == convert.FORMAT
                assert obj.layout == convert.LAYOUT
        assert _sha256(
            source, "text.layers.0.moe.experts.gate_up"
        ) == _sha256(output, "text.layers.0.moe.experts.gate_up")
        dense_uses = {
            use["parameter"]: use["activation_policy"]
            for use in output.directory.uses
            if any(
                marker in use["parameter"]
                for marker in (
                    "/gdn/query",
                    "/gdn/key",
                    "/gdn/value",
                    "/gdn/z",
                    "/gdn/output",
                    "/attention/query",
                    "/attention/key",
                    "/attention/gate",
                    "/attention/value",
                    "/attention/output",
                )
            )
        }
        assert len(dense_uses) == 10
        assert set(dense_uses.values()) == {"AllowA8"}


def test_repack_refuses_existing_output(tmp_path: Path):
    import qwen4_repack_dense_w8 as convert

    source = tmp_path / "bf16.shiftr"
    output = tmp_path / "existing.shiftr"
    _write_source(source)
    output.write_bytes(b"do not replace")
    with pytest.raises(FileExistsError):
        convert.repack(source, output, iterations=1, device="cpu")
    assert output.read_bytes() == b"do not replace"
