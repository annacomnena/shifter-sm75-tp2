#!/usr/bin/env python3
"""Measure held-out output-bias calibration for the Qwen4 W8 probes."""

import json
from pathlib import Path
import sys

import numpy as np
from safetensors import safe_open
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "components/shifter-runtime/src"))
sys.path.insert(0, str(REPO / "components/shifter-quant/python"))

from shifter_quant import QuantizedTensor, hadamard
from shifter.weights.adapters.native_artifact.layouts import pquant_geometry
from shifter.weights.adapters.native_artifact.reader import Artifact


ROOT = REPO / "plans/qwen4-hybrid/REPORTS/Q4-W8A8"
INPUT = ROOT / "raw/qwen4-real-layer0-hc-t512.npy"
CHECKPOINT = REPO / "models/Qwen4-35B-A3B-FP8"


def words_to_float32(words):
    bits = np.asarray(words, dtype=np.uint16).astype(np.uint32) << 16
    return bits.view(np.float32)


def float32_to_words(values):
    values = np.asarray(values, dtype=np.float32)
    bits = values.view(np.uint32)
    rounded = (bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) >> 16
    return rounded.astype(np.uint16)


def quantized_object(artifact, object_id):
    spec = artifact.object(object_id)
    raw = artifact.read_object(object_id)
    geometry = pquant_geometry(spec.format, spec.shape)
    scales = np.frombuffer(
        raw,
        dtype="<u2",
        count=geometry["scale_bytes"] // 2,
        offset=geometry["scale_offset"],
    ).reshape(-1, 128 + spec.shape[1])
    signs = None
    if spec.layout.endswith("_h512_v1"):
        signs = np.frombuffer(
            raw,
            dtype="<u2",
            count=spec.shape[1],
            offset=geometry["sign_offset"],
        )
        signs = words_to_float32(signs)
    q = QuantizedTensor(
        "int8-channel-v1",
        spec.shape,
        raw[: geometry["code_bytes"]],
        scale_words=True,
        scale_out=scales[:, :128].reshape(-1),
        scale_in=scales[:, 128:],
        segments=[
            (begin, begin + 128, begin // 128)
            for begin in range(0, spec.shape[0], 128)
        ],
        signs=signs,
    )
    return q


def checkpoint_tensor(index, name):
    with safe_open(CHECKPOINT / index[name], framework="pt", device="cpu") as shard:
        return shard.get_tensor(name)


def original_matrices(include_out=True):
    index = json.loads(
        (CHECKPOINT / "model.safetensors.index.json").read_text()
    )["weight_map"]
    layer0 = "model.language_model.layers.0."
    layer3 = "model.language_model.layers.3."
    order = np.arange(8192).reshape(-1, 2, 256)
    q_projection = checkpoint_tensor(index, layer3 + "self_attn.q_proj.weight")
    k_projection = checkpoint_tensor(index, layer3 + "self_attn.k_proj.weight")
    v_projection = checkpoint_tensor(index, layer3 + "self_attn.v_proj.weight")
    result = {
        "gdn.qkvz.w8": torch.cat(
            (
                checkpoint_tensor(index, layer0 + "linear_attn.in_proj_qkv.weight"),
                checkpoint_tensor(index, layer0 + "linear_attn.in_proj_z.weight"),
            ),
            dim=0,
        ).float().numpy(),
        "attn.qkv.w8": torch.cat(
            (
                q_projection[order[:, 0, :].ravel()],
                k_projection,
                q_projection[order[:, 1, :].ravel()],
                v_projection,
            ),
            dim=0,
        ).float().numpy(),
        "gdn.out.w8": checkpoint_tensor(
            index, layer0 + "linear_attn.out_proj.weight"
        ).float().numpy(),
        "attn.out.w8": checkpoint_tensor(
            index, layer3 + "self_attn.o_proj.weight"
        ).float().numpy(),
    }
    if not include_out:
        result.pop("gdn.out.w8")
        result.pop("attn.out.w8")
    return result


def w8a8_output(x, q, tokens_per_block=64):
    codes = q.decode_operands()
    output_scale = words_to_float32(q.scale_out)
    input_scale = words_to_float32(q.scale_in[0])
    rotated = x if q.signs is None else hadamard(x, q.signs)
    scaled = rotated * input_scale[None, :]
    token_scale = np.maximum(
        np.abs(scaled).max(axis=1) / np.float32(127.0),
        np.float32(1e-30),
    )
    output = np.empty((len(x), len(codes)), dtype=np.float32)
    for begin in range(0, len(x), tokens_per_block):
        end = min(begin + tokens_per_block, len(x))
        activation_codes = np.rint(
            scaled[begin:end] / token_scale[begin:end, None]
        ).clip(-127, 127).astype(np.int8)
        output[begin:end] = (
            activation_codes.astype(np.float32) @ codes.astype(np.float32).T
            * token_scale[begin:end, None]
            * output_scale[None, :]
        )
    return output


def metrics(reference, candidate):
    delta = candidate.astype(np.float64) - reference.astype(np.float64)
    return {
        "relL2": float(np.linalg.norm(delta) / np.linalg.norm(reference)),
        "max_abs": float(np.abs(delta).max()),
        "finite": int(np.isfinite(candidate).sum()),
    }


def evaluate_artifact(inputs, root):
    matrices = original_matrices()
    result = {}
    for variant in ("plain", "h512"):
        artifact_path = ROOT / f"qwen4-l0-main-w8-{variant}.shiftr"
        with Artifact(artifact_path) as artifact:
            for name, x in inputs.items():
                if name not in matrices:
                    continue
                q = quantized_object(artifact, name)
                reference = x @ matrices[name].T
                candidate_float = w8a8_output(x, q)
                reference_words = float32_to_words(reference)
                candidate_words = float32_to_words(candidate_float)
                bias = np.mean(
                    words_to_float32(reference_words[:256])
                    - words_to_float32(candidate_words[:256]),
                    axis=0,
                ).astype(np.float32)
                calibrated_float = candidate_float[256:] + bias[None, :]
                calibrated_words = float32_to_words(calibrated_float)
                heldout_reference = words_to_float32(reference_words[256:])
                result[f"{variant}/{name}"] = {
                    "shape": list(q.shape),
                    "calibration_tokens": 256,
                    "heldout_tokens": 256,
                    "before": metrics(
                        heldout_reference,
                        words_to_float32(candidate_words[256:]),
                    ),
                    "after_bias": metrics(
                        heldout_reference,
                        words_to_float32(calibrated_words),
                    ),
                    "bias_abs_mean": float(np.abs(bias).mean()),
                    "bias_abs_max": float(np.abs(bias).max()),
                }
                print(variant, name, result[f"{variant}/{name}"], flush=True)
    return result


def main(output, gdn_core_input=None, attention_core_input=None):
    x = words_to_float32(np.load(INPUT))
    inputs = {"gdn.qkvz.w8": x, "attn.qkv.w8": x}
    if gdn_core_input is not None:
        inputs["gdn.out.w8"] = words_to_float32(np.load(gdn_core_input))
    if attention_core_input is not None:
        inputs["attn.out.w8"] = words_to_float32(np.load(attention_core_input))
    result = {
        "input": str(INPUT),
        "method": (
            "mean per-output-channel residual on first 256 tokens; "
            "BF16 output rounding; second 256 tokens held out"
        ),
        "variants": evaluate_artifact(inputs, ROOT),
    }
    output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--gdn-core-input", type=Path)
    parser.add_argument("--attention-core-input", type=Path)
    args = parser.parse_args()
    main(args.output, args.gdn_core_input, args.attention_core_input)
