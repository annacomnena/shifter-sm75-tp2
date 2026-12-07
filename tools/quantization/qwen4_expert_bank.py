#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build a two-expert W8 affine bank from two Qwen4 audit artifacts."""

import argparse
from pathlib import Path

import numpy as np

from qwen4_expert_artifact import (
    CODECS, LAYOUT, ArtifactWriter, QuantizedTensor, TensorSpec, decode_native,
    encoded_size, native_payload, read_back, read_manifest, verify_manifest,
)

CODEC = "int8-channel-v1"
FORMAT = CODECS[CODEC]
PROJECTIONS = (("gate_proj", (512, 2048)), ("up_proj", (512, 2048)),
               ("down_proj", (2048, 512)))


def read_expert(path):
    return tuple(
        decode_native(read_back(path, spec.id), spec, CODEC)
        for name, shape in PROJECTIONS
        for spec in (TensorSpec(f"{name}.{CODEC}", shape, FORMAT, LAYOUT),)
    )


def join(projections):
    columns = projections[0].shape[1]
    rows = sum(q.shape[0] for q in projections)
    return QuantizedTensor(
        CODEC, (rows, columns), b"".join(q.data.tobytes() for q in projections),
        scale_words=True, scale_out=np.concatenate([q.scale_out for q in projections]),
        scale_in=np.concatenate([q.scale_in for q in projections]),
        segments=[(row, row + 128, row // 128) for row in range(0, rows, 128)],
    )


def build(first, second, output):
    experts = (read_expert(first), read_expert(second))
    groups = {"gate_up": tuple(q for expert in experts for q in expert[:2]),
              "down": tuple(expert[2] for expert in experts)}
    objects = []
    for name, projections in groups.items():
        bank = join(projections)
        spec = TensorSpec(name, bank.shape, FORMAT, LAYOUT)
        raw = native_payload(bank, spec)
        if len(raw) != encoded_size(spec.layout, spec.format, spec.shape):
            raise ValueError(f"{name}: wrong bank byte extent")
        objects.append((spec, raw, projections))

    with ArtifactWriter(output, [spec for spec, _, _ in objects],
                        components={"text": {"config": {}}}, bindings={}) as writer:
        for spec, raw, _ in objects:
            writer.write_object(spec.id, raw)
        writer.finish()

    problems = verify_manifest(read_manifest(output), output)
    if problems:
        raise ValueError(problems)
    for spec, raw, projections in objects:
        stored = read_back(output, spec.id)
        if stored != raw:
            raise ValueError(f"{spec.id}: bank bytes changed after writing")
        weights = decode_native(stored, spec, CODEC).dequantize()
        start = 0
        for q in projections:
            end = start + q.shape[0]
            np.testing.assert_array_equal(weights[start:end], q.dequantize())
            start = end
        print(f"{spec.id}: {spec.shape}, {len(raw):,} bytes, {len(projections)} exact row slices")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path, help="audit artifact for global expert 0")
    parser.add_argument("second", type=Path, help="audit artifact for global expert 1")
    parser.add_argument("output", type=Path, help="new bank audit artifact")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    build(args.first, args.second, args.output)


if __name__ == "__main__":
    main()
