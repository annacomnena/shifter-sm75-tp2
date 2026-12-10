#!/usr/bin/env python3
"""Compare activation-scale granularity for Qwen4 layer-0 W8A8 projections."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "plans/qwen4-hybrid/REPORTS/Q4-W8A8"
sys.path.insert(0, str(REPO / "components/shifter-runtime/src"))
sys.path.insert(0, str(REPO / "components/shifter-quant/python"))

from qwen4_l0_calibration_study import (  # noqa: E402
    ROOT as CALIBRATION_ROOT,
    float32_to_words,
    original_matrices,
    quantized_object,
    words_to_float32,
)
from shifter.weights.adapters.native_artifact.reader import Artifact  # noqa: E402
from shifter_quant import hadamard  # noqa: E402


bf16_words = lambda values: float32_to_words(values).astype(np.uint16)


def word_float(values: np.ndarray) -> np.ndarray:
    return words_to_float32(values)


def partition_scale(
    rotated: np.ndarray,
    input_scale: np.ndarray,
    group_columns: int,
    clipping: float = 1.0,
    scale_rows: bool = False,
):
    tokens, columns = rotated.shape
    if columns % group_columns:
        raise ValueError("activation group must divide K")
    scaled = rotated * input_scale[None, :]
    if scale_rows:
        scales = np.maximum(
            np.abs(scaled).max(axis=1, keepdims=True) * (clipping / np.float32(127.0)),
            np.float32(1e-30),
        )
        quantized = np.rint(scaled / scales).clip(-127, 127).astype(np.int8)
    else:
        groups = scaled.reshape(tokens, columns // group_columns, group_columns)
        scales = np.maximum(
            np.abs(groups).max(axis=2) * (clipping / np.float32(127.0)),
            np.float32(1e-30),
        )
        quantized = np.rint(groups / scales[:, :, None]).clip(-127, 127).astype(np.int8)
    return quantized.reshape(tokens, columns), scales


def reconstruct(
    scaled: np.ndarray,
    scales: np.ndarray,
    activation_codes: np.ndarray,
    weights: np.ndarray,
    output_scale: np.ndarray,
    group_columns: int,
    scale_rows: bool = False,
) -> np.ndarray:
    tokens, columns = scaled.shape
    result = np.zeros((tokens, weights.shape[0]), dtype=np.float32)
    for group in range(columns // group_columns):
        start = group * group_columns
        end = start + group_columns
        partial = (
            activation_codes[:, start:end].astype(np.float32)
            @ weights[:, start:end].astype(np.float32).T
        )
        if np.allclose(scales[:, group], scales[:, 0]):
            result += partial * scales[:, 0, None]
        else:
            result += partial * scales[:, group, None]
    return result * output_scale[None, :]


def reference(x: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return bf16_words((x @ weights.T).astype(np.float32))


def metrics(candidate: np.ndarray, reference_words: np.ndarray) -> dict:
    reference = word_float(reference_words)
    candidate = word_float(candidate)
    delta = candidate.astype(np.float64) - reference.astype(np.float64)
    return {
        "relL2": float(np.linalg.norm(delta) / np.linalg.norm(reference)),
        "max_abs": float(np.abs(delta).max()),
        "finite": int(np.isfinite(candidate).sum()),
    }


def evaluate(
    x: np.ndarray,
    q,
    matrix: np.ndarray,
    activation_group: int,
    clipping: float = 1.0,
    pre_rotation_scale: bool = False,
) -> dict:
    codes = q.decode_operands()
    output_scale = words_to_float32(q.scale_out)
    input_scale = words_to_float32(q.scale_in[0])
    if pre_rotation_scale:
        rotation_input = x * input_scale[None, :]
        if q.signs is not None:
            rotated = hadamard(rotation_input, q.signs)
        else:
            rotated = rotation_input
        applied_input_scale = np.ones_like(input_scale)
    else:
        rotated = x if q.signs is None else hadamard(x, q.signs)
        applied_input_scale = input_scale
    activation_codes, scales = partition_scale(
        rotated,
        applied_input_scale,
        activation_group,
        clipping=clipping,
        scale_rows=pre_rotation_scale,
    )
    candidate = reconstruct(
        rotated,
        scales,
        activation_codes,
        codes,
        output_scale,
        activation_group,
        scale_rows=pre_rotation_scale,
    )
    expected = reference(x, matrix)
    return {"candidate_words": bf16_words(candidate), "metrics": metrics(bf16_words(candidate), expected)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=CALIBRATION_ROOT / "raw/qwen4-real-layer0-hc-t512.npy")
    parser.add_argument("--gdn-core-input", type=Path)
    parser.add_argument("--attention-core-input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"output already exists: {args.output}")

    x_all = word_float(np.load(args.input))
    matrices = original_matrices()
    core_inputs = {
        "gdn.qkvz.w8": x_all,
        "attn.qkv.w8": x_all,
        "gdn.out.w8": (
            word_float(np.load(args.gdn_core_input))
            if args.gdn_core_input is not None
            else None
        ),
        "attn.out.w8": (
            word_float(np.load(args.attention_core_input))
            if args.attention_core_input is not None
            else None
        ),
    }
    groups = (2048, 512, 128)
    results = {}
    for variant in ("plain", "h512"):
        artifact_path = ROOT / f"qwen4-l0-main-w8-{variant}.shiftr"
        with Artifact(artifact_path) as artifact:
            for object_id, projection_x in core_inputs.items():
                if projection_x is None:
                    continue
                matrix = matrices[object_id]
                q = quantized_object(artifact, object_id)
                available = groups if matrix.shape[1] == 2048 else (4096, 512, 128)
                for group in available:
                    for clipping in (1.0,):
                        label = f"{variant}/{object_id}/k{group}"
                        print("EVALUATE", label, flush=True)
                        results[label] = evaluate(
                            projection_x, q, matrix, group, clipping=clipping
                        )["metrics"]
                # A calibrated pre-rotation diagonal scale permits one K-wide
                # per-token activation scale even on the H512 artifact.
                if variant == "h512":
                    for group in (2048 if matrix.shape[1] == 2048 else 4096,):
                        label = f"{variant}/{object_id}/pre-rotation-token"
                        print("EVALUATE", label, flush=True)
                        results[label] = evaluate(
                            projection_x,
                            q,
                            matrix,
                            group,
                            pre_rotation_scale=True,
                        )["metrics"]
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
