#!/usr/bin/env python3
"""Add exact BF16 dense projections to the existing W8 verification artifact."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from safetensors import safe_open


REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "components/shifter-runtime/src"))
sys.path.insert(0, str(REPO / "tools/quantization"))

from shifter.weights.adapters.native_artifact.reader import Artifact  # noqa: E402
from shifter.weights.adapters.native_artifact.schema import (  # noqa: E402
    ResourceObject,
    TensorObject,
    TensorSpec,
)
from shifter.weights.adapters.native_artifact.writer import ArtifactWriter  # noqa: E402
import qwen4_l0_calibration_study as calibration  # noqa: E402


def payload(matrix: np.ndarray) -> bytes:
    words = (
        torch.from_numpy(matrix)
        .to(torch.bfloat16)
        .contiguous()
        .view(torch.uint16)
        .numpy()
    )
    return words.tobytes()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plain", type=Path, required=True)
    parser.add_argument("--h512", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"output already exists: {args.output}")

    dense = calibration.original_matrices()
    specs = []
    for name in dense:
        specs.append(
            TensorSpec(
                id=f"{name.removesuffix('.w8')}.bf16",
                shape=dense[name].shape,
                format="bf16",
                layout="contiguous_le_v1",
            )
        )
    with Artifact(args.plain) as plain, Artifact(args.h512) as h512:
        for variant, artifact in (("plain", plain), ("h512", h512)):
            for obj in artifact.directory.objects:
                if not isinstance(obj, TensorObject):
                    raise TypeError(f"unsupported source object: {type(obj).__name__}")
                object_id = obj.id if variant == "plain" else obj.id.replace(".w8", ".h512.w8")
                specs.append(
                    TensorSpec(
                        id=object_id,
                        shape=tuple(obj.shape),
                        format=obj.format,
                        layout=obj.layout,
                        encoded_bytes=obj.bytes,
                    )
                )
        writer = ArtifactWriter(
            args.output,
            specs,
            components={"text": {"config": {}}},
            bindings={},
            metadata={"purpose": "Qwen4 layer0 strict K=4096 W8A8 verification"},
        )
        try:
            for name, matrix in dense.items():
                writer.write_object(
                    f"{name.removesuffix('.w8')}.bf16",
                    payload(matrix),
                )
            for variant, artifact in (("plain", plain), ("h512", h512)):
                for obj in artifact.directory.objects:
                    object_id = obj.id if variant == "plain" else obj.id.replace(".w8", ".h512.w8")
                    writer.write_object(object_id, artifact.read_object(obj.id))
            writer.finish()
        except BaseException:
            writer.abort()
            raise
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
