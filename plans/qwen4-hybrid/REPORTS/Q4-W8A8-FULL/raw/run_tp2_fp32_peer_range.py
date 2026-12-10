#!/usr/bin/env python3
"""Measure TP2 peer-sum FP32 range with the existing production TP2 probe."""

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

from _qwen4_tp2_production import output_case  # noqa: E402
from shifter.weights.adapters.native_artifact.reader import Artifact  # noqa: E402

import run_qwen4_l0_tp2_production as reference  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--projection", choices=("gdn.out", "attn.out"), required=True)
    parser.add_argument("--variant", choices=("plain", "h512"), required=True)
    args = parser.parse_args()

    input_name = (
        "qwen4-layer0-gdn-core-qsa-t512.npy"
        if args.projection == "gdn.out"
        else "qwen4-layer3-attn-core-qsa-t512.npy"
    )
    values = np.ascontiguousarray(np.load(args.raw / input_name))
    if values.dtype != np.uint16 or values.shape != (512, 4096):
        raise ValueError(f"unexpected input {values.shape} {values.dtype}")
    suffix = ".w8" if args.variant == "plain" else ".h512.w8"
    layout = (
        "pq_channel_m128_v1"
        if args.variant == "plain"
        else "pq_channel_m128_h512_v1"
    )
    with Artifact.open(args.artifact) as artifact:
        dense = reference.values(
            reference.words(
                artifact.read_object(f"{args.projection}.bf16"),
                (2048, 4096),
            )
        )
        dense_parts = [reference.dense_column_slice(dense, rank) for rank in (0, 1)]
        dense_payloads = [
            reference.values_payload(part) for part in dense_parts
        ]
        raw_w8 = artifact.read_object(f"{args.projection}{suffix}")
        quant_parts = [
            reference.column_slice(raw_w8, (2048, 4096), layout, rank)
            for rank in (0, 1)
        ]
        result = output_case(
            values,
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

    local = [
        reference.values(result["ranks"][str(rank)]["w8_local_output"])
        for rank in (0, 1)
    ]
    peer_sum = local[0] + local[1]
    bf16_sum = reference.bf16_round(peer_sum)
    result["peer_range"] = {
        "projection": args.projection,
        "variant": args.variant,
        "input": input_name,
        "elements": int(peer_sum.size),
        "rank0_max_abs": float(np.max(np.abs(local[0]))),
        "rank1_max_abs": float(np.max(np.abs(local[1]))),
        "peer_sum_max_abs_fp32": float(np.max(np.abs(peer_sum))),
        "peer_sum_count_nonfinite_fp32": int(np.count_nonzero(~np.isfinite(peer_sum))),
        "peer_sum_count_abs_gt_65504": int(np.count_nonzero(np.abs(peer_sum) > 65504.0)),
        "peer_sum_max_abs_after_bf16_rounding": float(np.max(np.abs(bf16_sum))),
    }
    print(json.dumps(result["peer_range"], sort_keys=True), flush=True)
    return 0 if (
        result["peer_range"]["peer_sum_count_nonfinite_fp32"] == 0
        and result["peer_range"]["peer_sum_count_abs_gt_65504"] == 0
    ) else 1


if __name__ == "__main__":
    raise SystemExit(main())
