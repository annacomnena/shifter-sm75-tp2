#!/usr/bin/env python3
"""Repack a Qwen4 .shiftr artifact into contiguous projection parents.

Attention and GDN mixer QKV projections are grouped with one parent per layer.
GDN A/B control projections have a second mixed parent per layer. All unchanged
objects, including expert banks, are copied through bounded streaming reads.
"""

from __future__ import annotations

import argparse
from math import prod
from pathlib import Path
import sys
from typing import Iterator, Mapping, Sequence

_REPO = Path(__file__).resolve().parents[2]
_RUNTIME_SRC = _REPO / "components" / "shifter-runtime" / "src"
if str(_RUNTIME_SRC) not in sys.path:
    sys.path.insert(0, str(_RUNTIME_SRC))

from shifter.weights.adapters.native_artifact.reader import Artifact  # noqa: E402
from shifter.weights.adapters.native_artifact.schema import (  # noqa: E402
    ArtifactError,
    ResourceObject,
    ResourceSpec,
    TensorObject,
    TensorSpec,
)
from shifter.weights.adapters.native_artifact.writer import ArtifactWriter  # noqa: E402

from qwen4_projection_layout import (  # noqa: E402
    BF16_FORMAT,
    GROUPED_LAYOUT,
    ProjectionParent,
    parent_for_rows,
)


def _objects_by_id(directory) -> dict:
    return {obj.id: obj for obj in directory.objects}


def _whole_object(binding: dict) -> str | None:
    if set(binding) == {"object"} and isinstance(binding["object"], str):
        return binding["object"]
    return None


def _member_parent(
    directory,
    layer: int,
    group: str,
    roles: Sequence[str],
    *,
    object_suffix: str = "qkv",
) -> ProjectionParent:
    object_prefix = f"text.layers.{layer}.{group}."
    logical_group = "attention" if group == "attn" else group
    parameter_prefix = f"text/layers/{layer}/{logical_group}/"
    objects = _objects_by_id(directory)
    member_ids = tuple(object_prefix + role for role in roles)
    members = []
    offset = 0
    ranges = []
    for role, member_id in zip(roles, member_ids):
        parameter = parameter_prefix + role
        try:
            binding = directory.bindings[parameter]
        except KeyError as error:
            raise ArtifactError(
                f"missing {parameter!r}; source is already repacked or incompatible"
            ) from error
        if _whole_object(binding) != member_id:
            raise ArtifactError(
                f"{parameter}: expected a whole-object binding to {member_id!r}, "
                f"got {binding!r}"
            )
        try:
            obj = objects[member_id]
        except KeyError as error:
            raise ArtifactError(f"missing projection object {member_id!r}") from error
        if not isinstance(obj, TensorObject):
            raise ArtifactError(f"{member_id!r} is not a tensor")
        if (
            len(obj.shape) != 2
            or obj.format != BF16_FORMAT
            or obj.layout != GROUPED_LAYOUT
        ):
            raise ArtifactError(
                f"{member_id}: expected a two-dimensional contiguous BF16 tensor"
            )
        if obj.bytes != prod(obj.shape) * 2:
            raise ArtifactError(f"{member_id}: payload extent does not match BF16 shape")
        members.append(obj)
        elements = prod(obj.shape)
        ranges.append((offset, offset + elements))
        offset += elements

    hidden = members[0].shape[1]
    if any(obj.shape[1] != hidden for obj in members):
        raise ArtifactError(f"layer {layer} {group}: projection widths differ")
    parent_id = f"text.layers.{layer}.{group}.{object_suffix}"
    if parent_id in objects:
        raise ArtifactError(
            f"{parent_id!r} already exists; source is already repacked or incompatible"
        )
    parent = parent_for_rows(
        layer,
        group,
        {role: obj.shape[0] for role, obj in zip(roles, members)},
        hidden,
        object_suffix=object_suffix,
    )
    if parent.object_id != parent_id or parent.ranges != tuple(ranges):
        raise ArtifactError("shared projection layout disagrees with artifact members")
    return parent


def projection_parents(directory) -> tuple[ProjectionParent, ...]:
    config = directory.components["text"]["config"]
    layer_types = config.get("layer_types")
    layers = config.get("num_hidden_layers")
    if not isinstance(layer_types, list) or not isinstance(layers, int):
        raise ArtifactError("text config lacks layer_types or num_hidden_layers")
    if len(layer_types) != layers:
        raise ArtifactError("layer_types length does not match num_hidden_layers")

    result = []
    for layer, layer_type in enumerate(layer_types):
        if layer_type == "full_attention":
            result.append(
                _member_parent(
                    directory,
                    layer,
                    "attn",
                    ("query", "key", "gate", "value"),
                )
            )
        elif layer_type == "linear_attention":
            result.append(
                _member_parent(
                    directory,
                    layer,
                    "gdn",
                    ("query", "key", "value", "z"),
                )
            )
            result.append(
                _member_parent(
                    directory,
                    layer,
                    "gdn",
                    ("a_projection", "b_projection"),
                    object_suffix="ab_control",
                )
            )
        else:
            raise ArtifactError(f"layer {layer}: unsupported type {layer_type!r}")
    return tuple(result)


def _rewrite_bindings(
    bindings: Mapping[str, dict],
    parents: Sequence[ProjectionParent],
) -> dict:
    result = dict(bindings)
    for parent in parents:
        group = parent.logical_group
        layer = int(parent.object_id.split(".")[2])
        for role in parent.roles:
            result[f"text/layers/{layer}/{group}/{role}"] = parent.sliced_binding(role)
    return result


def _check_uses(uses: Sequence[dict], parents: Sequence[ProjectionParent]) -> None:
    moved = {
        member
        for parent in parents
        for member in parent.member_objects(int(parent.object_id.split(".")[2]))
    }
    for use in uses:
        for role, binding in use.get("auxiliaries", {}).items():
            referenced = _binding_objects(binding)
            if moved.intersection(referenced):
                raise ArtifactError(
                    f"{use['parameter']}@{use['input']}/{role}: auxiliary refers to a "
                    "replaced projection object and cannot be preserved losslessly"
                )


def _binding_objects(binding: object) -> tuple[str, ...]:
    if not isinstance(binding, dict):
        return ()
    if isinstance(binding.get("object"), str):
        return (binding["object"],)
    parts = binding.get("parts")
    if not isinstance(parts, list):
        return ()
    return tuple(
        part["object"]
        for part in parts
        if isinstance(part, dict) and isinstance(part.get("object"), str)
    )


def _output_specs(
    directory,
    parents: Sequence[ProjectionParent],
) -> tuple[list[TensorSpec | ResourceSpec], set[str]]:
    moved = {
        member
        for parent in parents
        for member in parent.member_objects(int(parent.object_id.split(".")[2]))
    }
    specs: list[TensorSpec | ResourceSpec] = []
    for obj in directory.objects:
        if obj.id in moved:
            continue
        if isinstance(obj, TensorObject):
            specs.append(
                TensorSpec(
                    id=obj.id,
                    shape=tuple(obj.shape),
                    format=obj.format,
                    layout=obj.layout,
                    encoded_bytes=obj.bytes,
                )
            )
        elif isinstance(obj, ResourceObject):
            specs.append(ResourceSpec(obj.id, obj.bytes, obj.encoding))
        else:
            raise TypeError(f"unsupported artifact object {type(obj).__name__}")
    specs.extend(
        TensorSpec(
            id=parent.object_id,
            shape=parent.shape,
            format=BF16_FORMAT,
            layout=GROUPED_LAYOUT,
        )
        for parent in parents
    )
    return specs, moved


def _parent_payload(
    artifact: Artifact,
    parent: ProjectionParent,
    *,
    chunk_bytes: int,
) -> Iterator[bytes]:
    layer = int(parent.object_id.split(".")[2])
    for member_id in parent.member_objects(layer):
        yield from artifact.iter_object(member_id, chunk_bytes=chunk_bytes)


def repack(
    source_path: str | Path,
    output_path: str | Path,
    *,
    chunk_bytes: int = 1024 * 1024,
    max_file_bytes: int | None = None,
) -> Path:
    source_path = Path(source_path)
    output_path = Path(output_path)
    if source_path.resolve() == output_path.resolve():
        raise ValueError("source and output must be different paths")
    if output_path.exists():
        raise FileExistsError(output_path)

    with Artifact.open(source_path) as source:
        directory = source.directory
        parents = projection_parents(directory)
        _check_uses(directory.uses, parents)
        specs, moved = _output_specs(directory, parents)
        options = {} if max_file_bytes is None else {"max_file_bytes": max_file_bytes}
        writer = ArtifactWriter(
            output_path,
            specs,
            components=dict(directory.components),
            bindings=_rewrite_bindings(directory.bindings, parents),
            uses=directory.uses,
            metadata=dict(directory.metadata),
            provenance=dict(directory.provenance),
            **options,
        )
        try:
            for obj in directory.objects:
                if obj.id not in moved:
                    writer.write_object(
                        obj.id,
                        source.iter_object(obj.id, chunk_bytes=chunk_bytes),
                    )
            for parent in parents:
                writer.write_object(
                    parent.object_id,
                    _parent_payload(source, parent, chunk_bytes=chunk_bytes),
                )
            writer.finish()
        except BaseException:
            writer.abort()
            raise
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--chunk-bytes", type=int, default=1024 * 1024)
    parser.add_argument("--max-file-bytes", type=int, default=None)
    args = parser.parse_args()
    try:
        output = repack(
            args.source,
            args.output,
            chunk_bytes=args.chunk_bytes,
            max_file_bytes=args.max_file_bytes,
        )
    except (ArtifactError, FileExistsError, ValueError) as error:
        parser.error(str(error))
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
