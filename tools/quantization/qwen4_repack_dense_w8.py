#!/usr/bin/env python3
"""Repack Qwen4 dense mixer projections as W8A8 with signed H512 rotation.

The source artifact is expected to contain BF16 projection parents produced by
``qwen4_repack_projections.py``. Four parents per layer are replaced:

* GDN QKV+Z
* GDN output
* Attention Q/K/gate/V
* Attention output

All other objects are stream-copied without re-encoding. The corresponding
projection uses are changed from A16Only to AllowA8.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence

import numpy as np


REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "components/shifter-runtime/src"))
sys.path.insert(0, str(REPO / "components/shifter-quant/python"))
sys.path.insert(0, str(REPO / "tools/quantization"))

from shifter.weights.adapters.native_artifact.layouts import encoded_size  # noqa: E402
from shifter.weights.adapters.native_artifact.reader import Artifact  # noqa: E402
from shifter.weights.adapters.native_artifact.schema import (  # noqa: E402
    ResourceObject,
    ResourceSpec,
    TensorObject,
    TensorSpec,
)
from shifter.weights.adapters.native_artifact.writer import ArtifactWriter  # noqa: E402
from shifter.weights.adapters.sq.prepare import reconstruct  # noqa: E402
from shifter_quant import quantize, _binding  # noqa: E402


FORMAT = "pq_int8_channel_bf16"
LAYOUT = "pq_channel_m128_h512_v1"
GDN_ROLES = ("query", "key", "value", "z")
ATTENTION_ROLES = ("query", "key", "gate", "value")
REPLACED_SUFFIXES = ("qkv", "output")


class Planes(dict):
    def read(self, name: str) -> bytes:
        return self[name]


def _h512_signs(q) -> bytes:
    if q.signs is None:
        raise ValueError("H512 quantization did not produce signs")
    words = _binding.bf16_words(np.asarray(q.signs, dtype=np.int8))
    return np.frombuffer(words.tobytes(), dtype="<u2").tobytes()


def native_payload(q, spec: TensorSpec, *, rotated: bool) -> bytes:
    planes = Planes(
        core=q.data.tobytes(),
        output_scale=q.scale_out.astype("<u2").tobytes(),
        input_scale=q.scale_in.astype("<u2").tobytes(),
        signs=_h512_signs(q) if rotated else b"",
    )
    record = {
        "codec": "int8-channel-h512-v1" if rotated else "int8-channel-v1",
        "shape": q.shape,
        "core": "core",
        "output_scale": "output_scale",
        "input_scale": "input_scale",
        "signs": "signs",
        "input_scale_segments": [
            {"begin": begin, "end": end, "scale_index": index}
            for begin, end, index in q.segments
        ],
    }
    return reconstruct(Planes(planes), record, spec)


def _dense_object_ids(directory) -> tuple[TensorObject, ...]:
    config = directory.components["text"]["config"]
    layer_types = config.get("layer_types")
    layers = config.get("num_hidden_layers")
    if not isinstance(layer_types, list) or not isinstance(layers, int):
        raise ValueError("text config lacks layer_types or num_hidden_layers")
    if len(layer_types) != layers:
        raise ValueError("layer_types length does not match num_hidden_layers")

    objects = {obj.id: obj for obj in directory.objects}
    result = []
    for layer, layer_type in enumerate(layer_types):
        if layer_type == "full_attention":
            qkv_id = f"text.layers.{layer}.attn.qkv"
            rows = (4096, 256, 4096, 256)
        elif layer_type == "linear_attention":
            qkv_id = f"text.layers.{layer}.gdn.qkv"
            rows = (8192, 4096)
        else:
            raise ValueError(f"layer {layer}: unsupported type {layer_type!r}")
        output_id = f"{qkv_id.rsplit('qkv', 1)[0]}output"
        for object_id in (qkv_id, output_id):
            obj = objects.get(object_id)
            if not isinstance(obj, TensorObject):
                raise ValueError(f"missing tensor parent {object_id!r}")
            if obj.format != "bf16" or obj.layout != "contiguous_le_v1":
                raise ValueError(
                    f"{object_id}: expected BF16 contiguous parent, got "
                    f"{obj.format}/{obj.layout}"
                )
            result.append(obj)
    return tuple(result)


def _load_parent(source: Artifact, obj: TensorObject, chunk_bytes: int) -> np.ndarray:
    shape = tuple(int(value) for value in obj.shape)
    elements = shape[0] * shape[1]
    chunks = []
    seen = 0
    for chunk in source.iter_object(obj.id, chunk_bytes=chunk_bytes):
        chunks.append(chunk)
        seen += len(chunk)
    if seen != elements * 2:
        raise ValueError(
            f"{obj.id}: BF16 payload extent {seen:,} != {elements * 2:,}"
        )
    words = np.frombuffer(b"".join(chunks), dtype="<u2").reshape(shape)
    return words


def _quantized_payload(
    words: np.ndarray,
    *,
    seed: int,
    iterations: int,
    device: str,
) -> tuple[TensorSpec, bytes]:
    shape = words.shape
    matrix = np.ascontiguousarray(
        np.asarray(words, dtype=np.uint32) << np.uint32(16)
    ).view(np.float32)
    if not np.isfinite(matrix).all():
        raise ValueError(f"{shape}: BF16 parent contains nonfinite values")
    spec = TensorSpec(
        id="",
        shape=shape,
        format=FORMAT,
        layout=LAYOUT,
    )
    q = quantize(
        matrix,
        codec="int8-channel-v1",
        rotation=True,
        seed=seed,
        iterations=iterations,
        device=device,
    )
    raw = native_payload(q, spec, rotated=True)
    expected = encoded_size(spec.layout, spec.format, spec.shape)
    if len(raw) != expected:
        raise ValueError(
            f"payload extent {len(raw):,} != expected {expected:,}"
        )
    return spec, raw


def _uses_for_allow(source: Artifact, dense: Sequence[TensorObject]) -> list[dict]:
    allowed = set()
    for obj in dense:
        layer, group = obj.id.split(".")[2:4]
        if group == "gdn":
            logical = "gdn"
        else:
            logical = "attention"
        allowed.add(f"text/layers/{layer}/{logical}/output")
        roles = GDN_ROLES if group == "gdn" else ATTENTION_ROLES
        for role in roles:
            allowed.add(f"text/layers/{layer}/{logical}/{role}")
    uses = []
    seen = set()
    for source_use in source.directory.uses:
        parameter = source_use["parameter"]
        if parameter in allowed:
            source_use = dict(source_use)
            source_use["activation_policy"] = "AllowA8"
            seen.add(parameter)
        uses.append(source_use)
    missing = allowed - seen
    if missing:
        raise ValueError(f"missing dense uses: {sorted(missing)[:8]}")
    return uses


def _output_specs(source: Artifact, dense: Sequence[TensorObject]):
    dense_ids = {obj.id for obj in dense}
    specs = []
    for obj in source.directory.objects:
        if obj.id in dense_ids:
            if isinstance(obj, TensorObject):
                specs.append(
                    TensorSpec(
                        id=obj.id,
                        shape=tuple(obj.shape),
                        format=FORMAT,
                        layout=LAYOUT,
                    )
                )
            else:
                raise TypeError(obj)
        elif isinstance(obj, TensorObject):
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
    return specs


def repack(
    source_path: Path,
    output_path: Path,
    *,
    seed: int = 75,
    iterations: int = 4,
    device: str = "cuda",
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
        dense = _dense_object_ids(source.directory)
        specs = _output_specs(source, dense)
        writer_options = (
            {} if max_file_bytes is None else {"max_file_bytes": max_file_bytes}
        )
        with ArtifactWriter(
            output_path,
            specs,
            components=dict(source.directory.components),
            bindings=dict(source.directory.bindings),
            uses=_uses_for_allow(source, dense),
            metadata=dict(source.directory.metadata),
            provenance=dict(source.directory.provenance),
            **writer_options,
        ) as writer:
            for obj in source.directory.objects:
                if obj.id in {entry.id for entry in dense}:
                    continue
                writer.write_object(
                    obj.id,
                    source.iter_object(obj.id, chunk_bytes=chunk_bytes),
                )
            for obj in dense:
                words = _load_parent(source, obj, chunk_bytes)
                _, raw = _quantized_payload(
                    words,
                    seed=seed,
                    iterations=iterations,
                    device=device,
                )
                writer.write_object(obj.id, raw)
            writer.finish()
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=75)
    parser.add_argument("--iterations", type=int, default=4)
    parser.add_argument(
        "--device",
        default="cuda",
        choices=("cpu", "cuda", "cuda:0", "cuda:1"),
        help="quantization device (cuda uses ordinal 0)",
    )
    parser.add_argument("--chunk-bytes", type=int, default=1024 * 1024)
    parser.add_argument("--max-file-bytes", type=int)
    args = parser.parse_args()
    out = repack(
        args.source,
        args.output,
        seed=args.seed,
        iterations=args.iterations,
        device=args.device,
        chunk_bytes=args.chunk_bytes,
        max_file_bytes=args.max_file_bytes,
    )
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
