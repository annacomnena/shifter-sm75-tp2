#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Convert three projections of one official Qwen4 expert into a CPU audit artifact."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from safetensors import safe_open
import torch

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "components/shifter-runtime/src"))

from shifter.weights.adapters.native_artifact.layouts import encoded_size, pquant_geometry
from shifter.weights.adapters.native_artifact.schema import TensorSpec
from shifter.weights.adapters.native_artifact.writer import ArtifactWriter
from shifter.weights.adapters.sq.codecs import pack_sq
from shifter.weights.adapters.sq.prepare import reconstruct

sys.path.insert(0, str(_REPO / "components/shifter-quant/python"))
from shifter_quant import QuantizedTensor, quantize

from artifact_resume import read_back, read_manifest, verify_manifest

CODECS = {
    "int8-channel-v1": "pq_int8_channel_bf16",
    "sq4-g8-a1s1-v1": "pq_int4_g8_a1s1_bf16",
    "sq5-g8-a1s1-v1": "pq_int5_g8_a1s1_bf16",
}
CODEC_BITS = {
    "int8-channel-v1": 8,
    "sq4-g8-a1s1-v1": 4,
    "sq5-g8-a1s1-v1": 5,
}
LAYOUT = "pq_channel_m128_v1"


def decode_block_fp8(weight, scales, block):
    if weight.ndim != 2 or weight.dtype != torch.float8_e4m3fn:
        raise ValueError("expected an E4M3FN weight matrix")
    rows, columns = weight.shape
    br, bc = block
    expected = ((rows + br - 1) // br, (columns + bc - 1) // bc)
    if scales.dtype != torch.float32 or tuple(scales.shape) != expected:
        raise ValueError(f"expected FP32 weight_scale_inv with shape {expected}")
    if not torch.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError("weight_scale_inv must be finite and positive")
    # Transformers multiplies the FP8 values by weight_scale_inv.
    expanded = scales.repeat_interleave(br, 0).repeat_interleave(bc, 1)
    values = weight.float() * expanded[:rows, :columns]
    if not torch.isfinite(values).all():
        raise ValueError("decoded FP8 weights must be finite")
    return values.numpy()


class CodecPlanes(dict):
    def read(self, plane):
        return self[plane]


def native_payload(q, spec):
    return reconstruct(
        CodecPlanes(core=q.data.tobytes(), output_scale=q.scale_out.astype("<u2").tobytes(),
                    input_scale=q.scale_in.astype("<u2").tobytes(), signs=b""),
        {"codec": q.codec, "shape": q.shape, "core": "core", "output_scale": "output_scale",
         "input_scale": "input_scale", "signs": "signs",
         "input_scale_segments": [dict(begin=a, end=b, scale_index=i) for a, b, i in q.segments]},
        spec,
    )


def decode_native(raw, spec, codec):
    rows, columns = spec.shape
    geometry = pquant_geometry(spec.format, spec.shape)
    core = raw[:geometry["code_bytes"]]
    if geometry["high_bytes"]:
        start = geometry["high_offset"]
        core = pack_sq(core, raw[start:start + geometry["high_bytes"]], CODEC_BITS[codec])
    scales = np.frombuffer(raw, dtype="<u2", offset=geometry["scale_offset"]).reshape(-1, 128 + columns)
    return QuantizedTensor(codec, spec.shape, core, scale_words=True,
                           scale_out=scales[:, :128].reshape(-1), scale_in=scales[:, 128:],
                           segments=[(a, a + 128, a // 128) for a in range(0, rows, 128)])


def convert(checkpoint, output, layer, expert):
    config = json.loads((checkpoint / "config.json").read_text())
    quant_config = config["quantization_config"]
    block = tuple(quant_config["weight_block_size"])
    if quant_config["quant_method"] != "fp8" or len(block) != 2 or min(block) < 1:
        raise ValueError("expected blockwise FP8 checkpoint config")
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]

    def tensor(key):
        with safe_open(checkpoint / index[key], framework="pt", device="cpu") as shard:
            return shard.get_tensor(key)

    objects = {}
    prefix = f"model.language_model.layers.{layer}.mlp.experts.{expert}"
    for projection in ("gate_proj", "up_proj", "down_proj"):
        name = f"{prefix}.{projection}"
        weights = decode_block_fp8(tensor(name + ".weight"), tensor(name + ".weight_scale_inv"), block)
        for codec, fmt in CODECS.items():
            spec = TensorSpec(f"{projection}.{codec}", weights.shape, fmt, LAYOUT)
            q = quantize(weights, codec=codec, rotation=False, iterations=3, device="cpu")
            objects[spec.id] = (spec, weights, q, native_payload(q, spec))

    with ArtifactWriter(output, [entry[0] for entry in objects.values()],
                        components={"text": {"config": {}}}, bindings={}) as writer:
        for spec, _, _, raw in objects.values():
            if len(raw) != encoded_size(spec.layout, spec.format, spec.shape):
                raise ValueError(f"{spec.id}: payload extent differs from native schema")
            writer.write_object(spec.id, raw)
        writer.finish()

    problems = verify_manifest(read_manifest(output), output)
    if problems:
        raise ValueError(problems)
    for spec, weights, q, raw in objects.values():
        stored = read_back(output, spec.id)
        if stored != raw:
            raise ValueError(f"{spec.id}: payload changed in artifact round-trip")
        reread = decode_native(stored, spec, q.codec)
        reconstructed = reread.dequantize()
        np.testing.assert_array_equal(reconstructed, q.dequantize())
        operands = reread.decode_operands()
        error = reconstructed - weights
        bpw = 8 * len(stored) / weights.size
        print(f"{spec.id:33s} {str(spec.shape):13s} {len(stored):>9,d} B  {bpw:.4f} bpw  "
              f"rel L2 {np.linalg.norm(error) / np.linalg.norm(weights):.6f}  "
              f"max {np.abs(error).max():.6f}  operands [{operands.min()}, {operands.max()}]")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path, help="new audit artifact path")
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--expert", type=int, default=0)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    convert(args.checkpoint, args.output, args.layer, args.expert)


if __name__ == "__main__":
    main()
