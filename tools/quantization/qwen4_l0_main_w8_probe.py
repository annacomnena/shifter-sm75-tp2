#!/usr/bin/env python3
"""Build layer-0 W8 probes for Qwen4 main projections.

Writes unrotated and H512-rotated INT8 channel variants for GDN QKV+Z,
GDN output, attention Q/K/gate/V, and attention output.
"""

from pathlib import Path
import json
import sys

import numpy as np
from safetensors import safe_open
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools/quantization"))
sys.path.insert(0, str(REPO / "components/shifter-runtime/src"))
sys.path.insert(0, str(REPO / "components/shifter-quant/python"))

import qwen4_expert_artifact as expert
import qwen4_convert as converter
from shifter.weights.adapters.native_artifact.layouts import encoded_size, pquant_geometry
from shifter.weights.adapters.native_artifact.schema import TensorSpec
from shifter.weights.adapters.native_artifact.writer import ArtifactWriter
from shifter.weights.adapters.sq.prepare import reconstruct, H512_INT8_CODEC
from shifter_quant import hadamard, quantize


class Planes(dict):
    def read(self, plane):
        return self[plane]


def signs_words(signs, columns):
    if signs is None:
        return b""
    values = np.asarray(signs)
    if values.shape != (columns,) or not np.isin(values, (-1, 1)).all():
        raise ValueError("unexpected H512 signs")
    from shifter_quant import _binding as binding
    words = binding.bf16_words(values)
    return np.frombuffer(words.tobytes(), dtype="<u2").tobytes()


def native_payload(q, spec):
    return reconstruct(
        Planes(
            core=q.data.tobytes(),
            output_scale=q.scale_out.astype("<u2").tobytes(),
            input_scale=q.scale_in.astype("<u2").tobytes(),
            signs=signs_words(q.signs, spec.shape[1]),
        ),
        {
            "codec": H512_INT8_CODEC if q.signs is not None else q.codec,
            "shape": q.shape,
            "core": "core",
            "output_scale": "output_scale",
            "input_scale": "input_scale",
            "signs": "signs",
            "input_scale_segments": [
                {"begin": begin, "end": end, "scale_index": index}
                for begin, end, index in q.segments
            ],
        },
        spec,
    )


def main(checkpoint, unrotated_output, rotated_output, verification_output=None,
         seed=75, variants=("plain", "h512")):
    checkpoint = Path(checkpoint)
    unrotated_output = Path(unrotated_output)
    rotated_output = Path(rotated_output)
    for path in (unrotated_output, rotated_output):
        if path.exists():
            raise SystemExit(f"output already exists: {path}")
    index = json.loads(
        (checkpoint / "model.safetensors.index.json").read_text()
    )["weight_map"]

    def tensor(name):
        with safe_open(
            checkpoint / index[name], framework="pt", device="cpu"
        ) as shard:
            return shard.get_tensor(name)

    prefix = "model.language_model.layers.0."
    qkv, z = (
        tensor(prefix + "linear_attn.in_proj_qkv.weight"),
        tensor(prefix + "linear_attn.in_proj_z.weight"),
    )
    gdn_out = tensor(prefix + "linear_attn.out_proj.weight")
    attention_prefix = "model.language_model.layers.3."
    q_proj = tensor(attention_prefix + "self_attn.q_proj.weight")
    k_proj = tensor(attention_prefix + "self_attn.k_proj.weight")
    v_proj = tensor(attention_prefix + "self_attn.v_proj.weight")
    attn_out = tensor(attention_prefix + "self_attn.o_proj.weight")

    row_order = np.arange(2 * 4096).reshape(-1, 2, 256)
    q_rows = row_order[:, 0, :].ravel()
    gate_rows = row_order[:, 1, :].ravel()
    attn_qkv = torch.cat(
        (q_proj[q_rows], k_proj, q_proj[gate_rows], v_proj), dim=0
    )
    matrices = {
        "gdn.qkvz": torch.cat((qkv, z), dim=0).float().numpy(),
        "gdn.out": gdn_out.float().numpy(),
        "attn.qkv": attn_qkv.float().numpy(),
        "attn.out": attn_out.float().numpy(),
    }
    expected_shapes = {
        "gdn.qkvz": (12288, 2048),
        "gdn.out": (2048, 4096),
        "attn.qkv": (9216, 2048),
        "attn.out": (2048, 4096),
    }
    for name, matrix in matrices.items():
        if matrix.shape != expected_shapes[name]:
            raise RuntimeError(f"{name}: {matrix.shape} != {expected_shapes[name]}")
        if not np.isfinite(matrix).all():
            raise RuntimeError(f"{name}: nonfinite weights")

    objects = {}
    dense_objects = {}
    summary = []
    selected = {
        "plain": (False, "pq_channel_m128_v1", unrotated_output),
        "h512": (True, "pq_channel_m128_h512_v1", rotated_output),
    }
    for variant in variants:
        rotation, layout, output = selected[variant]
        for name, matrix in matrices.items():
            dense_spec = TensorSpec(
                id=f"{name}.bf16",
                shape=matrix.shape,
                format="bf16",
                layout="contiguous_le_v1",
            )
            dense_objects[dense_spec.id] = (
                dense_spec,
                np.ascontiguousarray(
                    torch.from_numpy(matrix).to(torch.bfloat16).view(torch.uint16).numpy()
                ).tobytes(),
            )
            spec = TensorSpec(
                id=f"{name}.w8",
                shape=matrix.shape,
                format="pq_int8_channel_bf16",
                layout=layout,
            )
            q = quantize(
                matrix,
                codec="int8-channel-v1",
                rotation=rotation,
                seed=seed,
                iterations=4,
                device="cpu",
            )
            raw = native_payload(q, spec)
            expected = encoded_size(spec.layout, spec.format, spec.shape)
            if len(raw) != expected:
                raise RuntimeError(
                    f"{spec.id}: payload extent {len(raw):,} != {expected:,}"
                )
            # Multidimensional dequantization returns the original basis
            # (for H512 it applies the inverse signed transform internally).
            reconstruction_error = q.dequantize() - matrix
            summary.append(
                {
                    "variant": "h512" if rotation else "plain",
                    "object": spec.id,
                    "shape": matrix.shape,
                    "payload_bytes": len(raw),
                    "relL2": float(
                        np.linalg.norm(reconstruction_error) / np.linalg.norm(matrix)
                    ),
                    "max_abs": float(np.abs(reconstruction_error).max()),
                }
            )
            objects[(rotation, spec.id)] = (spec, raw)
        specs = [object_spec for key, (object_spec, _) in objects.items()
                 if key[0] == rotation]
        with ArtifactWriter(
            output,
            specs,
            components={"text": {"config": {}}},
            bindings={},
        ) as writer:
            for (object_rotation, _), (object_spec, raw) in objects.items():
                if object_rotation == rotation:
                    writer.write_object(object_spec.id, raw)
            writer.finish()

    if verification_output is not None:
        verification_output = Path(verification_output)
        if verification_output.exists():
            raise SystemExit(f"output already exists: {verification_output}")
        specs = [spec for spec, _ in dense_objects.values()]
        specs.extend(spec for _, (spec, _) in objects.items())
        with ArtifactWriter(
            verification_output,
            specs,
            components={"text": {"config": {}}},
            bindings={},
            metadata={"purpose": "qwen4 layer0 W8/BF16 numerical verification"},
        ) as writer:
            for _, (spec, raw) in dense_objects.items():
                writer.write_object(spec.id, raw)
            for _, (spec, raw) in objects.items():
                writer.write_object(spec.id, raw)
            writer.finish()

    summary_path = rotated_output.with_suffix(".json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    if len(sys.argv) not in (4, 5):
        raise SystemExit(
            "usage: qwen4_l0_main_w8_probe.py CHECKPOINT PLAIN.shiftr H512.shiftr "
            "[VERIFY.shiftr]"
        )
    main(*sys.argv[1:])
