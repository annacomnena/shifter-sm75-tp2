"""CPU-only regression coverage for offline Qwen4 projection-parent repacking."""

from __future__ import annotations

import hashlib
from pathlib import Path
import sys

import pytest


_REPO = Path(__file__).resolve().parents[3]
_RUNTIME_SRC = _REPO / "components" / "shifter-runtime" / "src"
_TOOLS = _REPO / "tools" / "quantization"
for _path in (_RUNTIME_SRC, _TOOLS):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))


def _payload_sha256(artifact, object_id: str) -> tuple[int, str]:
    digest = hashlib.sha256()
    total = 0
    for chunk in artifact.iter_object(object_id, chunk_bytes=64 * 1024):
        digest.update(chunk)
        total += len(chunk)
    return total, digest.hexdigest()


def _write_legacy_artifact(path: Path) -> None:
    from shifter.weights.adapters.native_artifact.schema import (
        ResourceSpec,
        TensorSpec,
    )
    from shifter.weights.adapters.native_artifact.writer import ArtifactWriter

    members = {
        "text.layers.0.attn.query": (3, 6, bytes(range(36))),
        "text.layers.0.attn.key": (2, 6, bytes(range(36, 60))),
        "text.layers.0.attn.gate": (3, 6, bytes(range(60, 96))),
        "text.layers.0.attn.value": (2, 6, bytes(range(96, 120))),
        "text.layers.1.gdn.query": (3, 6, bytes(range(120, 156))),
        "text.layers.1.gdn.key": (3, 6, bytes(range(156, 192))),
        "text.layers.1.gdn.value": (2, 6, bytes(range(192, 216))),
        "text.layers.1.gdn.z": (2, 6, bytes(range(216, 240))),
    }
    bindings = {}
    uses = []
    text_config = {
        "hidden_size": 6,
        "num_hidden_layers": 2,
        "layer_types": ["full_attention", "linear_attention"],
    }
    for layer, entries in (
        (
            0,
            (
                ("query", 3),
                ("key", 2),
                ("gate", 3),
                ("value", 2),
            ),
        ),
        (
            1,
            (
                ("query", 3),
                ("key", 3),
                ("value", 2),
                ("z", 2),
            ),
        ),
    ):
        group = "attention" if layer == 0 else "gdn"
        for role, _rows in entries:
            parameter = f"text/layers/{layer}/{group}/{role}"
            physical_group = "attn" if group == "attention" else group
            bindings[parameter] = {
                "object": f"text.layers.{layer}.{physical_group}.{role}"
            }
            uses.append(
                {
                    "parameter": parameter,
                    "input": f"text/layers/{layer}/mixer_input",
                    "activation_policy": "A16Only",
                    "auxiliaries": {},
                }
            )

    # Add unaffected control projections and two large streamed objects.
    members["text.layers.1.gdn.a_projection"] = (
        2,
        6,
        bytes((index * 3) & 0xFF for index in range(24)),
    )
    members["text.layers.1.gdn.b_projection"] = (
        2,
        6,
        bytes((index * 5 + 1) & 0xFF for index in range(24)),
    )
    bindings["text/layers/1/gdn/a_projection"] = {
        "object": "text.layers.1.gdn.a_projection"
    }
    bindings["text/layers/1/gdn/b_projection"] = {
        "object": "text.layers.1.gdn.b_projection"
    }
    uses.extend(
        {
            "parameter": f"text/layers/1/gdn/{role}",
            "input": "text/layers/1/mixer_input",
            "activation_policy": "A16Only",
            "auxiliaries": {},
        }
        for role in ("a_projection", "b_projection")
    )
    resources = {
        "tokenizer": bytes(range(128)),
        "expert": bytes((index * 7) & 0xFF for index in range(256 * 1024)),
    }
    specs = [
        ResourceSpec("text.resource.tokenizer", len(resources["tokenizer"]))
    ]
    specs.extend(
        TensorSpec(object_id, shape[:2], "bf16", "contiguous_le_v1")
        for object_id, shape in members.items()
    )
    specs.append(ResourceSpec("text.layers.0.moe.experts.gate_up", 512 * 1024))

    components = {
        "text": {
            "config": text_config,
            "resources": {"tokenizer": "text.resource.tokenizer"},
        }
    }
    metadata = {
        "artifact_format": "shifter",
        "test_marker": "projection-repack",
    }
    provenance = {"generator": "synthetic-legacy-artifact"}
    with ArtifactWriter(
        path,
        specs,
        components=components,
        bindings=bindings,
        uses=uses,
        metadata=metadata,
        provenance=provenance,
        max_file_bytes=1024 * 1024,
    ) as writer:
        writer.write_object("text.resource.tokenizer", resources["tokenizer"])
        for object_id, (rows, columns, payload) in members.items():
            assert len(payload) == rows * columns * 2
            writer.write_object(object_id, payload)
        writer.write_region(
            "text.layers.0.moe.experts.gate_up",
            0,
            resources["expert"],
        )
        writer.write_region(
            "text.layers.0.moe.experts.gate_up",
            len(resources["expert"]),
            resources["expert"],
        )


@pytest.mark.parametrize(
    ("layer_type", "physical_group", "logical_group", "roles"),
    (
        (
            "full_attention",
            "attn",
            "attention",
            ("query", "key", "gate", "value"),
        ),
        (
            "linear_attention",
            "gdn",
            "gdn",
            ("query", "key", "value", "z"),
        ),
    ),
)
def test_projection_parent_order_and_ranges(
    layer_type,
    physical_group,
    logical_group,
    roles,
):
    from qwen4_repack_projections import projection_parents
    from shifter.weights.adapters.native_artifact.schema import TensorObject

    class Directory:
        components = {
            "text": {
                "config": {
                    "num_hidden_layers": 1,
                    "layer_types": [layer_type],
                }
            }
        }
        bindings = {
            f"text/layers/0/{logical_group}/{role}": {
                "object": f"text.layers.0.{physical_group}.{role}"
            }
            for role in roles
        }
        objects = tuple(
            TensorObject(
                id=f"text.layers.0.{physical_group}.{role}",
                shape=(3 if role == "query" else 2, 6),
                format="bf16",
                layout="contiguous_le_v1",
                offset=0,
                bytes=(3 if role == "query" else 2) * 12,
            )
            for role in roles
        )
        if physical_group == "gdn":
            objects += tuple(
                TensorObject(
                    id=f"text.layers.0.gdn.{role}",
                    shape=(2, 6),
                    format="bf16",
                    layout="contiguous_le_v1",
                    offset=0,
                    bytes=24,
                )
                for role in ("a_projection", "b_projection")
            )
            bindings = {
                **bindings,
                **{
                    f"text/layers/0/gdn/{role}": {
                        "object": f"text.layers.0.gdn.{role}"
                    }
                    for role in ("a_projection", "b_projection")
                },
            }

    parents = projection_parents(Directory())
    parent = parents[0]
    assert parent.roles == roles
    assert parent.member_objects(0) == tuple(
        f"text.layers.0.{physical_group}.{role}" for role in roles
    )
    assert parent.ranges == ((0, 18), (18, 30), (30, 42), (42, 54))
    if physical_group == "gdn":
        control = parents[1]
        assert control.object_id == "text.layers.0.gdn.ab_control"
        assert control.roles == ("a_projection", "b_projection")
        assert control.shape == (4, 6)
        assert control.ranges == ((0, 12), (12, 24))


def test_repack_preserves_metadata_uses_and_expert_bytes(tmp_path: Path):
    from qwen4_repack_projections import repack
    from shifter.weights.adapters.native_artifact.reader import Artifact

    source_path = tmp_path / "legacy.shiftr"
    output_path = tmp_path / "repacked.shiftr"
    _write_legacy_artifact(source_path)
    repack(source_path, output_path, chunk_bytes=32 * 1024, max_file_bytes=1024 * 1024)

    with Artifact.open(source_path) as source, Artifact.open(output_path) as output:
        assert source.directory.components == output.directory.components
        assert source.directory.uses == output.directory.uses
        assert source.directory.metadata == output.directory.metadata
        assert source.directory.provenance == output.directory.provenance

        parents = {}
        for parent in (
            output.directory.bindings[parameter]
            for parameter in (
                "text/layers/0/attention/query",
                "text/layers/1/gdn/query",
            )
        ):
            object_id = parent["parts"][0]["object"]
            parents[object_id] = parent

        expected_gdn = b"".join(
            source.read_object(f"text.layers.1.gdn.{role}")
            for role in ("query", "key", "value", "z")
        )
        expected_attn = b"".join(
            source.read_object(f"text.layers.0.attn.{role}")
            for role in ("query", "key", "gate", "value")
        )
        assert output.read_object("text.layers.0.attn.qkv") == expected_attn
        assert output.read_object("text.layers.1.gdn.qkv") == expected_gdn
        expected_control = b"".join(
            source.read_object(f"text.layers.1.gdn.{role}")
            for role in ("a_projection", "b_projection")
        )
        assert output.read_object("text.layers.1.gdn.ab_control") == expected_control

        expected_gdn_ranges = {
            "query": [0, 18],
            "key": [18, 36],
            "value": [36, 48],
            "z": [48, 60],
        }
        for role, expected_range in expected_gdn_ranges.items():
            assert output.directory.bindings[f"text/layers/1/gdn/{role}"] == {
                "parts": [
                    {"object": "text.layers.1.gdn.qkv", "range": expected_range}
                ]
            }
        for role, expected_range in {
            "a_projection": [0, 12],
            "b_projection": [12, 24],
        }.items():
            assert output.directory.bindings[f"text/layers/1/gdn/{role}"] == {
                "parts": [
                    {
                        "object": "text.layers.1.gdn.ab_control",
                        "range": expected_range,
                    }
                ]
            }

        assert (
            _payload_sha256(
                source, "text.layers.0.moe.experts.gate_up"
            )
            == _payload_sha256(
                output, "text.layers.0.moe.experts.gate_up"
            )
        )
        assert (
            output.directory.metadata["test_marker"]
            == source.directory.metadata["test_marker"]
        )


def test_repack_refuses_existing_output(tmp_path: Path):
    from qwen4_repack_projections import repack

    source = tmp_path / "legacy.shiftr"
    output = tmp_path / "existing.shiftr"
    _write_legacy_artifact(source)
    output.write_bytes(b"do not replace")
    with pytest.raises(FileExistsError):
        repack(source, output)
    assert output.read_bytes() == b"do not replace"
