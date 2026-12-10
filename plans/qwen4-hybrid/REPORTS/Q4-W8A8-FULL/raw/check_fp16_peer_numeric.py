#!/usr/bin/env python3
"""Compare FP16 and BF16 TP2 peer reductions on the real GDN/Attention out case."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO / "components/shifter-runtime/src"))
sys.path.insert(0, str(REPO / "components/shifter-quant/python"))
sys.path.insert(0, str(REPO / "tools/quantization"))
sys.path.insert(0, str(Path(__file__).resolve().parent / "build"))

from _qwen4_fp32_finish_probe import project_payload  # noqa: E402
from _qwen4_tp2_production import output_case  # noqa: E402
from shifter.weights.adapters.native_artifact.reader import Artifact  # noqa: E402

import run_qwen4_l0_tp2_production as reference  # noqa: E402


def fp16_round(values: np.ndarray) -> np.ndarray:
    return np.asarray(values, dtype=np.float32).astype(np.float16).astype(np.float32)


def diff(actual: np.ndarray, expected: np.ndarray) -> dict:
    delta = actual.astype(np.float64) - expected.astype(np.float64)
    actual_fp16 = actual.astype(np.float16)
    expected_fp16 = expected.astype(np.float16)
    fp16_ulp_distance = np.abs(
        actual_fp16.view(np.uint16).astype(np.int64)
        - expected_fp16.view(np.uint16).astype(np.int64)
    )
    return {
        "relL2": float(np.sqrt(np.sum(delta * delta) / max(np.sum(expected * expected), 1.0))),
        "max_abs": float(np.max(np.abs(delta))),
        "max_ulp_fp16": int(fp16_ulp_distance.max()),
        "p50_ulp_fp16": float(np.percentile(fp16_ulp_distance, 50)),
        "p99_ulp_fp16": float(np.percentile(fp16_ulp_distance, 99)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--projection", choices=("gdn.out", "attn.out"), required=True)
    parser.add_argument("--variant", choices=("plain", "h512"), default="h512")
    args = parser.parse_args()

    input_name = (
        "qwen4-layer0-gdn-core-qsa-t512.npy"
        if args.projection == "gdn.out"
        else "qwen4-layer3-attn-core-qsa-t512.npy"
    )
    full_input = np.ascontiguousarray(np.load(args.raw / input_name))
    if full_input.dtype != np.uint16 or full_input.shape != (512, 4096):
        raise ValueError(f"unexpected input {full_input.shape} {full_input.dtype}")
    input_parts = [
        np.ascontiguousarray(full_input[:, rank * 2048 : (rank + 1) * 2048])
        for rank in (0, 1)
    ]
    suffix = ".w8" if args.variant == "plain" else ".h512.w8"
    layout = "pq_channel_m128_v1" if args.variant == "plain" else "pq_channel_m128_h512_v1"
    with Artifact.open(args.artifact) as artifact:
        dense = reference.values(
            reference.words(artifact.read_object(f"{args.projection}.bf16"), (2048, 4096))
        )
        dense_parts = [reference.dense_column_slice(dense, rank) for rank in (0, 1)]
        dense_payloads = [reference.values_payload(part) for part in dense_parts]
        raw_w8 = artifact.read_object(f"{args.projection}{suffix}")
        quant_parts = [
            reference.column_slice(raw_w8, (2048, 4096), layout, rank)
            for rank in (0, 1)
        ]
        measured = output_case(
            full_input,
            dense_payloads[0],
            dense_payloads[1],
            quant_parts[0],
            quant_parts[1],
            "pq_int8_channel_bf16",
            layout,
            2048,
            1,
            1,
        )
        runtime_local = [
            reference.values(measured["ranks"][str(rank)]["w8_local_output"])
            for rank in (0, 1)
        ]
        runtime_final = [
            reference.values(measured["ranks"][str(rank)]["w8_output"])
            for rank in (0, 1)
        ]
        fp32_local = [
            project_payload(
                rank,
                2048,
                2048,
                quant_parts[rank],
                input_parts[rank],
                args.variant == "h512",
            )
            for rank in (0, 1)
        ]

    if args.variant == "plain":
        # The plain-payload diagnostic still binds the H512 weight geometry.
        raise RuntimeError("numeric reduction comparison requires H512 geometry")
    fp32_sum = fp32_local[0] + fp32_local[1]
    bf16_inputs = reference.bf16_round(fp32_local[0]), reference.bf16_round(fp32_local[1])
    bf16_sum = reference.bf16_round(bf16_inputs[0] + bf16_inputs[1])
    fp16_inputs = fp16_round(fp32_local[0]), fp16_round(fp32_local[1])
    fp16_sum = fp16_round(fp16_inputs[0] + fp16_inputs[1])
    result = {
        "projection": args.projection,
        "input": input_name,
        "fp32_direct_sum": {
            "max_abs": float(np.max(np.abs(fp32_sum))),
            "count_abs_gt_65504": int(np.count_nonzero(np.abs(fp32_sum) > 65504.0)),
        },
        "fp16_local_conversion": {
            "rank0_count_abs_gt_65504": int(np.count_nonzero(np.abs(fp32_local[0]) > 65504.0)),
            "rank1_count_abs_gt_65504": int(np.count_nonzero(np.abs(fp32_local[1]) > 65504.0)),
            "rank0_max_abs": float(np.max(np.abs(fp32_local[0]))),
            "rank1_max_abs": float(np.max(np.abs(fp32_local[1]))),
        },
        "fp16_sum_vs_fp32_sum": diff(fp16_sum, fp32_sum),
        "bf16_sum_vs_fp32_sum": diff(bf16_sum, fp32_sum),
        "fp16_sum_vs_bf16_sum": diff(fp16_sum, bf16_sum),
        "runtime_bf16_final_vs_fp32_direct_sum_rank0": diff(runtime_final[0], fp32_sum),
        "runtime_bf16_final_vs_bf16_fp32_input_sum_rank0": diff(runtime_final[0], bf16_sum),
        "runtime_local_vs_fp32_local": {
            "rank0": diff(runtime_local[0], fp32_local[0]),
            "rank1": diff(runtime_local[1], fp32_local[1]),
        },
    }
    print(json.dumps(result, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
