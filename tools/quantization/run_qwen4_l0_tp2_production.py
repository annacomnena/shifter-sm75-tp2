#!/usr/bin/env python3
"""Audit Qwen4 layer-0 TP2 production paths on two GPUs."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "components/shifter-runtime/src"))
sys.path.insert(0, str(REPO / "tools/quantization"))
sys.path.insert(0, str(REPO / "components/shifter-quant/python"))

from qwen4_expert_artifact import decode_native  # noqa: E402
from shifter_quant import hadamard  # noqa: E402
from shifter.weights.adapters.native_artifact.layouts import (  # noqa: E402
    encoded_size,
    pquant_geometry,
)
from shifter.weights.adapters.native_artifact.reader import Artifact  # noqa: E402


ROOT = REPO / "plans/qwen4-hybrid/REPORTS/Q4-W8A8"
DEFAULT_ARTIFACT = ROOT / "qwen4-l0-w8a8-verification.shiftr"
DEFAULT_INPUT = ROOT / "raw/qwen4-real-layer0-hc-t512.npy"
DEFAULT_GDN_INPUT = ROOT / "raw/qwen4-layer0-gdn-core-qsa-t512.npy"
DEFAULT_ATTN_INPUT = ROOT / "raw/qwen4-layer3-attn-core-qsa-t512.npy"


def load_probe(path: Path):
    spec = importlib.util.spec_from_file_location("_qwen4_tp2_production", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def words(payload: bytes, shape: tuple[int, int]) -> np.ndarray:
    return np.frombuffer(payload, dtype="<u2").reshape(shape)


def values(word_array: np.ndarray) -> np.ndarray:
    bits = np.asarray(word_array, dtype="<u2").astype(np.uint32) << 16
    return bits.view(np.float32)

def values_payload(matrix: np.ndarray) -> bytes:
    values_f32 = np.ascontiguousarray(matrix, dtype=np.float32)
    bits = values_f32.view(np.uint32)
    rounded = (bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) >> 16
    return rounded.astype("<u2").tobytes()

def bf16_round(matrix: np.ndarray) -> np.ndarray:
    return values(to_bf16_words(matrix))

def to_bf16_words(matrix: np.ndarray) -> np.ndarray:
    values_f32 = np.ascontiguousarray(matrix, dtype=np.float32)
    bits = values_f32.view(np.uint32)
    rounded = (bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) >> 16
    return rounded.astype("<u2")


def role_mapping(parent: str, rows: int) -> list[int]:
    maps = {
        "gdn.qkvz": {12288: [2048, 2048, 4096, 4096], 6144: [4096, 2048]},
        "attn.qkv": {9216: [4096, 512, 4096, 512], 4608: [2048, 256, 2048, 256]},
    }
    try:
        return maps[parent][rows]
    except KeyError as error:
        raise ValueError(f"no TP2 role map for {parent} {rows} rows") from error


def production_rows(parent: str, rows: int) -> tuple[list[int], list[int]]:
    """Return native output groups and the logical role order they contain."""
    if parent == "gdn.qkvz":
        return [4096, 2048], [2048, 2048, 4096, 4096]
    if parent == "attn.qkv":
        return [2048, 256, 2048, 256], [4096, 512, 4096, 512]
    raise ValueError(f"not a split projection: {parent}")


def row_slice(
    parent: str, raw: bytes, shape: tuple[int, int], layout: str, rank: int
) -> bytes:
    rows, columns = shape
    roles = role_mapping(parent, rows)
    if sum(roles) != rows:
        raise ValueError("role widths do not cover parent")
    source = pquant_geometry("pq_int8_channel_bf16", shape)
    destination_shape = (sum(width // 2 for width in roles), columns)
    destination = pquant_geometry("pq_int8_channel_bf16", destination_shape)
    result = bytearray(
        encoded_size(layout, "pq_int8_channel_bf16", destination_shape)
    )
    source_row = 0
    destination_row = 0
    for width in roles:
        half = width // 2
        role_start = source_row + rank * half
        for row in range(half):
            source_byte = (role_start + row) * columns
            destination_byte = (destination_row + row) * columns
            result[destination_byte : destination_byte + columns] = raw[
                source_byte : source_byte + columns
            ]
        for panel in range(half // 128):
            source_panel = source["scale_offset"] + (
                role_start // 128 + panel
            ) * source["scale_row_bytes"]
            destination_panel = destination["scale_offset"] + (
                destination_row // 128 + panel
            ) * destination["scale_row_bytes"]
            result[
                destination_panel : destination_panel + source["scale_row_bytes"]
            ] = raw[source_panel : source_panel + source["scale_row_bytes"]]
        source_row += width
        destination_row += half
    if layout == "pq_channel_m128_h512_v1":
        source_signs = source["scale_offset"] + source["scale_bytes"]
        destination_signs = destination["scale_offset"] + destination["scale_bytes"]
        result[destination_signs : destination_signs + columns * 2] = raw[
            source_signs : source_signs + columns * 2
        ]
    return bytes(result)


def dense_row_slice(dense: np.ndarray, roles: list[int], rank: int) -> np.ndarray:
    return np.ascontiguousarray(local_reference(dense, roles, rank))


def column_slice(
    raw: bytes, shape: tuple[int, int], layout: str, rank: int
) -> bytes:
    rows, columns = shape
    half = columns // 2
    begin = rank * half
    source = pquant_geometry("pq_int8_channel_bf16", shape)
    destination_shape = (rows, half)
    destination = pquant_geometry("pq_int8_channel_bf16", destination_shape)
    result = bytearray(
        encoded_size(layout, "pq_int8_channel_bf16", destination_shape)
    )
    for row in range(rows):
        source_byte = row * columns + begin
        destination_byte = row * half
        result[destination_byte : destination_byte + half] = raw[
            source_byte : source_byte + half
        ]
    for panel in range(rows // 128):
        source_panel = source["scale_offset"] + panel * source["scale_row_bytes"]
        destination_panel = destination["scale_offset"] + (
            panel * destination["scale_row_bytes"]
        )
        result[destination_panel : destination_panel + 256] = raw[
            source_panel : source_panel + 256
        ]
        result[destination_panel + 256 : destination_panel + 256 + half * 2] = raw[
            source_panel + 256 + begin * 2 : source_panel + 256 + (begin + half) * 2
        ]
    if layout == "pq_channel_m128_h512_v1":
        source_signs = source["scale_offset"] + source["scale_bytes"]
        destination_signs = destination["scale_offset"] + destination["scale_bytes"]
        result[destination_signs : destination_signs + half * 2] = raw[
            source_signs + begin * 2 : source_signs + (begin + half) * 2
        ]
    return bytes(result)


def dense_column_slice(dense: np.ndarray, rank: int) -> np.ndarray:
    half = dense.shape[1] // 2
    return np.ascontiguousarray(dense[:, rank * half : (rank + 1) * half])


def role_parts(dense: np.ndarray, roles: list[int], rank: int) -> list[np.ndarray]:
    parts = []
    start = 0
    for width in roles:
        half = width // 2
        parts.append(dense[start + rank * half : start + (rank + 1) * half])
        start += width
    return parts


def local_reference(dense: np.ndarray, roles: list[int], rank: int) -> np.ndarray:
    return np.concatenate(role_parts(dense, roles, rank), axis=0)


def split_local_roles(
    local: np.ndarray, roles: list[int]
) -> list[np.ndarray]:
    starts = np.cumsum([0] + [width // 2 for width in roles])
    return [
        local[:, int(starts[index]):int(starts[index + 1])]
        for index in range(len(roles))
    ]


def merge_local_roles(
    rank0: list[np.ndarray], rank1: list[np.ndarray]
) -> np.ndarray:
    return np.concatenate(
        [x for pair in zip(rank0, rank1) for x in pair],
        axis=1,
    )


def decoded_payload(
    raw: bytes, shape: tuple[int, int], layout: str
) -> tuple:
    spec = type("Spec", (), {
        "shape": shape,
        "format": "pq_int8_channel_bf16",
        "layout": layout,
    })()
    geometry = pquant_geometry("pq_int8_channel_bf16", shape)
    body = geometry["payload_bytes"]
    q = decode_native(raw[:body], spec, "int8-channel-v1")
    if layout == "pq_channel_m128_h512_v1":
        signs = np.frombuffer(
            raw,
            dtype="<u2",
            count=shape[1],
            offset=geometry["sign_offset"],
        )
        signs = values(signs)
        q = type(q)(
            q.codec,
            q.shape,
            q.data,
            scale_out=q.scale_out,
            scale_in=q.scale_in,
            segments=q.segments,
            signs=signs,
            scale_words=True,
        )
    input_scale = values(np.asarray(q.scale_in)[0])
    return q, input_scale


def activation_a8_reference(
    input_values: np.ndarray, quantized, input_scale: np.ndarray
) -> tuple[np.ndarray, dict]:
    """Replay production W8A8 arithmetic including six-RMS protection."""
    values_bf16 = bf16_round(input_values)
    if quantized.signs is not None:
        rotated = bf16_round(hadamard(values_bf16, quantized.signs))
    else:
        rotated = values_bf16
    scaled = rotated * input_scale[None, :]
    energy = np.sum(
        scaled * scaled, axis=1, dtype=np.float32
    )
    threshold = (
        np.float32(6.0)
        * np.sqrt(energy / np.float32(scaled.shape[1]))
    ).astype(np.float32)
    outliers = np.abs(scaled) > threshold[:, None]
    counts = outliers.sum(axis=1)
    for _ in range(32):
        if int(counts.max(initial=0)) <= 32:
            break
        threshold *= np.float32(2.0)
        outliers = np.abs(scaled) > threshold[:, None]
        counts = outliers.sum(axis=1)
    protected_peak = np.where(
        outliers, np.float32(0.0), np.abs(scaled)
    ).max(axis=1)
    token_scale = np.maximum(
        protected_peak / np.float32(127.0),
        np.float32(1e-30),
    ).astype(np.float32)
    activation_codes = np.rint(
        scaled / token_scale[:, None]
    ).clip(-127, 127).astype(np.int32)
    activation_codes[outliers] = 0
    output_scale = values(quantized.scale_out).astype(np.float32)
    weight_codes = quantized.decode_operands().astype(np.int32)
    dot = activation_codes @ weight_codes.T
    candidate = (
        dot.astype(np.float32) * token_scale[:, None]
    )
    correction = (
        np.where(outliers, scaled, np.float32(0.0))
        .astype(np.float32)
        @ weight_codes.T.astype(np.float32)
    )
    candidate = (candidate + correction) * output_scale[None, :]
    result = bf16_round(candidate)
    return result, {
        "activation_scale_min": float(token_scale.min()),
        "activation_scale_max": float(token_scale.max()),
        "activation_zero_fraction": float(np.mean(activation_codes == 0)),
        "activation_positive_fraction": float(np.mean(activation_codes > 0)),
        "activation_negative_fraction": float(np.mean(activation_codes < 0)),
        "protected_threshold_min": float(threshold.min()),
        "protected_threshold_max": float(threshold.max()),
        "protected_outlier_tokens": int(np.any(outliers, axis=1).sum()),
        "protected_outlier_count": int(counts.sum()),
        "protected_outlier_max_per_token": int(counts.max(initial=0)),
    }


def w8_local_reference(
    input_values: np.ndarray,
    decoded: np.ndarray,
    signs: np.ndarray | None,
    input_scale: np.ndarray,
) -> np.ndarray:
    # decode_native().dequantize() already applies the inverse signed H512
    # transform, so decoded is in the original linear basis.
    return np.matmul(
        bf16_round(input_values),
        (decoded * input_scale[None, :]).T,
    )


def diff(actual: np.ndarray, reference: np.ndarray) -> dict:
    a = actual.astype(np.float64)
    b = reference.astype(np.float64)
    delta = a - b
    return {
        "relL2": float(np.sqrt(np.sum(delta * delta) / max(np.sum(b * b), 1.0))),
        "max_abs": float(np.abs(delta).max()),
        "finite": int(np.isfinite(a).sum()),
        "elements": int(a.size),
    }

def close_final(actual: np.ndarray, reference: np.ndarray) -> dict:
    rounded = bf16_round(reference)
    result = diff(actual, rounded)
    return result

def json_ready(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {key: json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def convert_result(entry: dict) -> dict:
    if "ranks" not in entry:
        return entry
    for rank in ("0", "1"):
        rank_entry = dict(entry["ranks"][rank])
        for key in ("dense_outputs", "w8_outputs"):
            if key in rank_entry:
                rank_entry[key] = [
                    values(np.asarray(x)) for x in rank_entry[key]
                ]
        for key in ("dense_output", "w8_output",
                    "dense_local_output", "w8_local_output"):
            if key in rank_entry:
                rank_entry[key] = values(np.asarray(rank_entry[key]))
        entry["ranks"][rank] = rank_entry
    return entry


def compact_measured(measured: dict) -> dict:
    return {
        key: value
        for key, value in measured.items()
        if key != "ranks"
    } | {
        "ranks": {
            rank: {
                key: value
                for key, value in rank_entry.items()
                if key not in (
                    "dense_outputs", "w8_outputs", "dense_output", "w8_output",
                    "dense_local_output", "w8_local_output",
                )
            }
            for rank, rank_entry in measured["ranks"].items()
        }
    }


def diff_summary(check: dict) -> dict:
    fields = (
        "relL2", "max_abs", "max_ulps", "finite", "elements",
    )
    return {
        key: check[key]
        for key in fields
        if key in check
    }


def audit_split(
    measured: dict,
    dense: np.ndarray,
    group_rows: list[int],
    logical_roles: list[int],
    packed: list[bytes],
    local_shape: tuple[int, int],
    full_w8_quantized,
    layout: str,
    input_values: np.ndarray,
    bf16_tolerance: float,
) -> dict:
    converted = convert_result(measured)
    checks = {}
    raw_dense_groups = [
        [np.asarray(x, dtype=np.float32) for x in converted["ranks"][str(rank)]["dense_outputs"]]
        for rank in (0, 1)
    ]
    raw_w8_groups = [
        [np.asarray(x, dtype=np.float32) for x in converted["ranks"][str(rank)]["w8_outputs"]]
        for rank in (0, 1)
    ]
    raw_dense = [np.concatenate(x, axis=1) for x in raw_dense_groups]
    raw_w8 = [np.concatenate(x, axis=1) for x in raw_w8_groups]
    merged_w8_roles: list[list[np.ndarray]] = [[], []]
    merged_dense_roles: list[list[np.ndarray]] = [[], []]
    for rank in (0, 1):
        logical_reference = local_reference(dense, logical_roles, rank)
        reference = np.matmul(input_values, logical_reference.T)
        quantized, input_scale = decoded_payload(
            packed[rank], local_shape, layout
        )
        effective = quantized.dequantize()
        signs = quantized.signs
        w8_reference = w8_local_reference(
            input_values, effective, signs, input_scale
        )
        a8_reference, activation_stats = activation_a8_reference(
            input_values, quantized, input_scale
        )
        full_logical_reference = local_reference(
            full_w8_quantized.dequantize(), logical_roles, rank
        )
        weight_delta = effective - full_logical_reference
        checks[f"rank{rank}_local_weight_vs_full"] = {
            "relL2": float(
                np.linalg.norm(weight_delta) /
                max(np.linalg.norm(full_logical_reference), 1.0)
            ),
            "max_abs": float(np.abs(weight_delta).max()),
            "finite": int(np.isfinite(effective).sum()),
            "elements": int(effective.size),
        }
        if checks[f"rank{rank}_local_weight_vs_full"]["relL2"] > bf16_tolerance:
            raise ValueError(
                f"rank{rank} local W8 parent differs from the full W8 parent"
            )
        if signs is not None:
            np.testing.assert_array_equal(
                signs,
                full_w8_quantized.signs,
            )
        checks[f"rank{rank}_dense_vs_bf16"] = diff(
            raw_dense[rank], reference
        )
        checks[f"rank{rank}_w8_vs_bf16"] = diff(
            raw_w8[rank], reference
        )
        checks[f"rank{rank}_w8_vs_dequant"] = diff(
            raw_w8[rank], bf16_round(w8_reference)
        )
        checks[f"rank{rank}_w8_vs_int8_replay"] = close_final(
            raw_w8[rank], a8_reference
        )
        checks[f"rank{rank}_int8_replay_vs_bf16"] = diff(
            a8_reference, reference
        )
        checks[f"rank{rank}_activation_a8_stats"] = activation_stats
        group_starts = np.cumsum([0] + group_rows)
        checks[f"rank{rank}_native_groups_vs_bf16"] = {
            str(index): diff(group, np.matmul(
                input_values,
                logical_reference[
                    group_starts[index]:group_starts[index + 1]
                ].T,
            ))
            for index, group in enumerate(raw_w8_groups[rank])
        }
        role_w8 = split_local_roles(raw_w8[rank], logical_roles)
        role_dense = split_local_roles(raw_dense[rank], logical_roles)
        role_refs = split_local_roles(reference, logical_roles)
        merged_w8_roles[rank] = role_w8
        merged_dense_roles[rank] = role_dense
        for index in range(len(logical_roles)):
            checks[f"rank{rank}_role{index}_w8_vs_bf16"] = diff(
                role_w8[index], role_refs[index]
            )
            checks[f"rank{rank}_role{index}_dense_vs_bf16"] = diff(
                role_dense[index], role_refs[index]
            )
        if len(group_rows) == 2:
            qkv = np.concatenate(role_w8[:3], axis=1)
            qkv_refs = np.concatenate(role_refs[:3], axis=1)
            checks[f"rank{rank}_gdn_qkv_all_vs_bf16"] = diff(qkv, qkv_refs)
    merged_dense = merge_local_roles(merged_dense_roles[0], merged_dense_roles[1])
    merged_w8 = merge_local_roles(merged_w8_roles[0], merged_w8_roles[1])
    full_reference = np.matmul(input_values, dense.T)
    full_input_scale = values(np.asarray(full_w8_quantized.scale_in)[0])
    full_a8_reference, full_activation_stats = activation_a8_reference(
        input_values, full_w8_quantized, full_input_scale
    )
    checks["full_activation_a8_stats"] = full_activation_stats
    checks["merged_dense_vs_bf16"] = diff(merged_dense, full_reference)
    checks["merged_w8_vs_bf16"] = diff(merged_w8, full_reference)
    checks["merged_w8_vs_int8_replay"] = diff_summary(
        close_final(merged_w8, full_a8_reference)
    )
    return checks


def audit_out(
    measured: dict, dense: np.ndarray, full_input: np.ndarray, packed: list[bytes],
    local_shape: tuple[int, int], full_w8_quantized,
    layout: str,
) -> dict:
    converted = convert_result(measured)
    checks = {}
    contributions = {
        rank: np.matmul(
            full_input[:, rank * local_shape[1]:(rank + 1) * local_shape[1]],
            dense[:, rank * local_shape[1]:(rank + 1) * local_shape[1]].T,
        )
        for rank in (0, 1)
    }
    dense_peer_values = bf16_round(contributions[0] + contributions[1])
    reference = dense_peer_values
    contributions_w8 = {}
    runtime_local_w8 = {}
    for rank in (0, 1):
        quantized, input_scale = decoded_payload(
            packed[rank], local_shape, layout
        )
        dequant = quantized.dequantize()
        signs = quantized.signs
        np.testing.assert_array_equal(
            dequant,
            dense_column_slice(full_w8_quantized.dequantize(), rank),
        )
        if signs is not None:
            half = local_shape[1]
            np.testing.assert_array_equal(
                signs,
                full_w8_quantized.signs[rank * half:(rank + 1) * half],
            )
        a = np.asarray(converted["ranks"][str(rank)]["dense_output"], dtype=np.float32)
        w = np.asarray(converted["ranks"][str(rank)]["w8_output"], dtype=np.float32)
        dense_local = np.asarray(
            converted["ranks"][str(rank)]["dense_local_output"],
            dtype=np.float32,
        )
        w8_local = np.asarray(
            converted["ranks"][str(rank)]["w8_local_output"],
            dtype=np.float32,
        )
        runtime_local_w8[rank] = w8_local
        local_input = full_input[:, rank * local_shape[1] : (rank + 1) * local_shape[1]]
        local_w8_ref = w8_local_reference(
            local_input, dequant, signs, input_scale
        )
        local_a8_ref, activation_stats = activation_a8_reference(
            local_input, quantized, input_scale
        )
        contributions_w8[rank] = local_w8_ref
        checks[f"rank{rank}_activation_a8_stats"] = activation_stats
        checks[f"rank{rank}_merged_dense_vs_bf16"] = close_final(
            a, reference
        )
        checks[f"rank{rank}_merged_w8_vs_bf16"] = close_final(
            w, reference
        )
        local_dense_ref = np.matmul(
            local_input,
            dense[:, rank * local_shape[1]:(rank + 1) * local_shape[1]].T,
        )
        checks[f"rank{rank}_local_gemm_dense_vs_local"] = diff(
            dense_local, local_dense_ref
        )
        checks[f"rank{rank}_local_gemm_w8_vs_local"] = close_final(
            w8_local, local_w8_ref
        )
        checks[f"rank{rank}_local_gemm_w8_vs_int8_replay"] = close_final(
            w8_local, local_a8_ref
        )
        checks[f"rank{rank}_local_gemm_dense_vs_full_rank"] = diff(
            dense_local, contributions[rank]
        )
        checks[f"rank{rank}_local_gemm_w8_vs_full_rank"] = diff(
            w8_local, contributions[rank]
        )
    w8_peer_values = bf16_round(contributions_w8[0] + contributions_w8[1])
    checks["merged_w8_vs_bf16"] = close_final(
        w8_peer_values, reference
    )
    checks["merged_dense_vs_bf16"] = close_final(
        dense_peer_values, reference
    )
    checks["peer_sum_rounding_vs_bf16"] = close_final(
        w8_peer_values, dense_peer_values
    )
    runtime_peer_values = bf16_round(
        runtime_local_w8[0] + runtime_local_w8[1]
    )
    checks["runtime_w8_peer_sum_vs_local_bf16_sum"] = diff_summary(
        close_final(w8_peer_values, runtime_peer_values)
    )
    return checks


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, default=DEFAULT_ARTIFACT)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--gdn-input", type=Path, default=DEFAULT_GDN_INPUT)
    parser.add_argument("--attention-input", type=Path, default=DEFAULT_ATTN_INPUT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--variants", nargs="+", default=["plain", "h512"])
    parser.add_argument("--bf16-tolerance", type=float, default=1e-4)
    parser.add_argument("--rel-l2-limit", type=float, default=0.05)
    parser.add_argument("--bf16-rounding-limit", type=float, default=0.02)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"output already exists: {args.output}")
    if args.warmups < 0 or args.repeats < 1:
        raise ValueError("warmups must be nonnegative and repeats must be positive")
    probe = load_probe(args.probe)
    inputs = {
        "qkv": np.load(args.input),
        "gdn.out": np.load(args.gdn_input),
        "attn.out": np.load(args.attention_input),
    }
    for name, matrix in inputs.items():
        if matrix.dtype != np.uint16 or matrix.shape[0] != 512:
            raise ValueError(f"unexpected {name} input {matrix.shape} {matrix.dtype}")
        if not np.isfinite(values(matrix)).all():
            raise ValueError(f"nonfinite {name} input")
    projections = {
        "gdn.qkvz": ("qkv", None, "split"),
        "attn.qkv": ("qkv", None, "split"),
        "gdn.out": ("gdn.out", None, "out"),
        "attn.out": ("attn.out", None, "out"),
    }
    result = {
        "artifact": str(args.artifact),
        "timestamp": time.time(),
        "warmups": args.warmups,
        "repeats": args.repeats,
        "projections": {},
        "failures": [],
    }
    with Artifact(args.artifact) as artifact:
        for variant in args.variants:
            suffix = ".w8" if variant == "plain" else ".h512.w8"
            layout = (
                "pq_channel_m128_v1"
                if variant == "plain"
                else "pq_channel_m128_h512_v1"
            )
            for name, (input_key, _roles, kind) in projections.items():
                dense_id = f"{name}.bf16"
                w8_id = f"{name}{suffix}"
                dense_object = artifact.object(dense_id)
                w8_object = artifact.object(w8_id)
                dense = values(words(
                    artifact.read_object(dense_id), tuple(dense_object.shape)
                ))
                raw_w8 = artifact.read_object(w8_id)
                shape = tuple(w8_object.shape)
                packed = [
                    row_slice(name, raw_w8, shape, layout, rank)
                    if kind == "split"
                    else column_slice(raw_w8, shape, layout, rank)
                    for rank in (0, 1)
                ]
                if kind == "split":
                    group_rows, logical_roles = production_rows(name, int(shape[0]))
                    physical_roles = role_mapping(name, int(shape[0]))
                    local_rows = sum(width // 2 for width in physical_roles)
                    local_shape = (local_rows, shape[1])
                    measured = probe.split_case(
                        inputs[input_key], group_rows, group_rows,
                        values_payload(dense_row_slice(dense, physical_roles, 0)),
                        values_payload(dense_row_slice(dense, physical_roles, 1)),
                        packed[0], packed[1],
                        "pq_int8_channel_bf16", layout,
                        args.warmups, args.repeats,
                    )
                    full_w8, _ = decoded_payload(raw_w8, shape, layout)
                    checks = audit_split(
                        measured, dense, group_rows, logical_roles, packed,
                        local_shape, full_w8, layout,
                        values(inputs[input_key]),
                        args.bf16_tolerance,
                    )
                else:
                    measured = probe.output_case(
                        inputs[input_key],
                        values_payload(dense_column_slice(dense, 0)),
                        values_payload(dense_column_slice(dense, 1)),
                        packed[0], packed[1],
                        "pq_int8_channel_bf16", layout, int(shape[0]),
                        args.warmups, args.repeats,
                    )
                    full_w8, _ = decoded_payload(raw_w8, shape, layout)
                    checks = audit_out(
                        measured, dense, values(inputs[input_key]), packed,
                        (int(shape[0]), shape[1] // 2), full_w8, layout,
                    )
                entry = compact_measured(dict(measured))
                entry["shape"] = [int(shape[0]), int(shape[1]), 512]
                entry["checks"] = checks
                entry["dense_speedup_wall"] = (
                    measured["dense_wall_median_ms"]
                    / measured["w8_wall_median_ms"]
                )
                if "p2p_wall_median_ms" in measured:
                    entry["gemm_only_w8_wall_median_ms"] = (
                        measured["w8_wall_median_ms"]
                        - measured["p2p_wall_median_ms"]
                    )
                failed = []
                for check_name, check in checks.items():
                    if check_name.endswith("activation_a8_stats"):
                        continue
                    if "relL2" in check:
                        entries = {check_name: check}
                    elif "native_groups_vs_bf16" in check_name:
                        entries = {
                            f"{check_name}/{group}": value
                            for group, value in check.items()
                        }
                    elif any(
                        isinstance(value, dict) and "relL2" in value
                        for value in check.values()
                    ):
                        entries = {
                            f"{check_name}/{key}": value
                            for key, value in check.items()
                            if isinstance(value, dict) and "relL2" in value
                        }
                    else:
                        entries = {}
                    for label, measured_diff in entries.items():
                        if measured_diff["finite"] != measured_diff["elements"]:
                            failed.append(f"{name}: {label} nonfinite")
                        if (
                            label != "runtime_w8_peer_sum_vs_local_bf16_sum"
                            and label.endswith("_w8_vs_int8_replay")
                            and measured_diff["relL2"] > 1e-3
                        ):
                            failed.append(
                                f"{name}: {label} replay mismatch "
                                f"relL2={measured_diff['relL2']:.6f}"
                            )
                        limit = (
                            args.bf16_rounding_limit
                            if label == (
                                "runtime_w8_peer_sum_vs_local_bf16_sum"
                            )
                            else args.rel_l2_limit
                        )
                        if measured_diff["relL2"] > limit:
                            failed.append(
                                f"{name}: {label} "
                                f"relL2={measured_diff['relL2']:.6f}"
                            )
                if failed:
                    result["failures"].extend(failed)
                result["projections"][f"{variant}/{name}"] = entry
                print(
                    variant, name,
                    "bf16", measured["dense_wall_median_ms"],
                    "w8", measured["w8_wall_median_ms"],
                    "speedup", entry["dense_speedup_wall"],
                    flush=True,
                )
    if result["failures"]:
        args.output.write_text(
            json.dumps(json_ready(result), indent=2, sort_keys=True) + "\n"
        )
        raise RuntimeError("TP2 audit failures: " + "; ".join(result["failures"]))
    args.output.write_text(
        json.dumps(json_ready(result), indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps({"projections": list(result["projections"]),
                      "failures": result["failures"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
