#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build a two-expert affine bank (W8 or W4/W5) from two Qwen4 audit artifacts."""

import argparse
from pathlib import Path

import numpy as np

from qwen4_expert_artifact import (
    CODECS, LAYOUT, ArtifactWriter, QuantizedTensor, TensorSpec, decode_native,
    encoded_size, native_payload, read_back, read_manifest, verify_manifest,
)

PROFILES = {
    "w8": {"gate_proj": "int8-channel-v1", "up_proj": "int8-channel-v1",
           "down_proj": "int8-channel-v1"},
    "w4w5": {"gate_proj": "sq4-g8-a1s1-v1", "up_proj": "sq4-g8-a1s1-v1",
             "down_proj": "sq5-g8-a1s1-v1"},
}
PROJECTIONS = (("gate_proj", (512, 2048)), ("up_proj", (512, 2048)),
               ("down_proj", (2048, 512)))


def read_expert(path, profile):
    codecs = PROFILES[profile]
    return tuple(
        (codecs[name],
         decode_native(read_back(path, spec.id), spec, codecs[name]))
        for name, shape in PROJECTIONS
        for spec in (TensorSpec(f"{name}.{codecs[name]}", shape, CODECS[codecs[name]], LAYOUT),)
    )


def join(codec, projections):
    columns = projections[0].shape[1]
    rows = sum(q.shape[0] for q in projections)
    return QuantizedTensor(
        codec, (rows, columns), b"".join(q.data.tobytes() for q in projections),
        scale_words=True, scale_out=np.concatenate([q.scale_out for q in projections]),
        scale_in=np.concatenate([q.scale_in for q in projections]),
        segments=[(row, row + 128, row // 128) for row in range(0, rows, 128)],
    )


def build(first, second, output, profile="w8"):
    experts = (read_expert(first, profile), read_expert(second, profile))
    gu_codec = experts[0][0][0]
    dn_codec = experts[0][2][0]
    groups = {
        "gate_up": (gu_codec, tuple(q for expert in experts for _, q in expert[:2])),
        "down": (dn_codec, tuple(expert[2][1] for expert in experts)),
    }
    objects = []
    for name, (codec, projections) in groups.items():
        bank = join(codec, projections)
        spec = TensorSpec(name, bank.shape, CODECS[codec], LAYOUT)
        raw = native_payload(bank, spec)
        if len(raw) != encoded_size(spec.layout, spec.format, spec.shape):
            raise ValueError(f"{name}: wrong bank byte extent")
        objects.append((spec, raw, codec, projections))

    with ArtifactWriter(output, [spec for spec, _, _, _ in objects],
                        components={"text": {"config": {}}}, bindings={}) as writer:
        for spec, raw, _, _ in objects:
            writer.write_object(spec.id, raw)
        writer.finish()

    problems = verify_manifest(read_manifest(output), output)
    if problems:
        raise ValueError(problems)
    for spec, raw, codec, projections in objects:
        stored = read_back(output, spec.id)
        if stored != raw:
            raise ValueError(f"{spec.id}: bank bytes changed after writing")
        weights = decode_native(stored, spec, codec).dequantize()
        start = 0
        for q in projections:
            end = start + q.shape[0]
            np.testing.assert_array_equal(weights[start:end], q.dequantize())
            start = end
        print(f"{spec.id}: {spec.shape} ({codec}), {len(raw):,} bytes, {len(projections)} exact row slices")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path, help="audit artifact for global expert 0")
    parser.add_argument("second", type=Path, help="audit artifact for global expert 1")
    parser.add_argument("output", type=Path, help="new bank audit artifact")
    parser.add_argument("--profile", choices=tuple(PROFILES), default="w8")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    build(args.first, args.second, args.output, args.profile)


if __name__ == "__main__":
    main()
