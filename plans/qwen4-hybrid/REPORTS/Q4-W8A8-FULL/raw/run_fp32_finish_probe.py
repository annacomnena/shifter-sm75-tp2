#!/usr/bin/env python3
"""Run the temporary W8A8 FP32-finish range probe on four layer-0 projections."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO / "components/shifter-runtime/src"))
sys.path.insert(0, str(Path(__file__).resolve().parent / "build"))

from _qwen4_fp32_finish_probe import project  # noqa: E402
from shifter.weights.adapters.native_artifact.reader import Artifact  # noqa: E402


def bf16_words(path: Path) -> np.ndarray:
    words = np.load(path)
    if words.dtype != np.uint16:
        raise ValueError(f"{path}: expected uint16 BF16 words, got {words.dtype}")
    return np.ascontiguousarray(words)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--ordinal", type=int, default=0)
    parser.add_argument("--rotate", action="store_true")
    args = parser.parse_args()

    cases = (
        (
            "gdn.qkvz",
            "gdn.qkvz.bf16",
            "gdn.qkvz.w8",
            "gdn.qkvz.h512.w8",
            "qwen4-real-layer0-hc-t512.npy",
        ),
        (
            "gdn.out",
            "gdn.out.bf16",
            "gdn.out.w8",
            "gdn.out.h512.w8",
            "qwen4-layer0-gdn-core-t512.npy",
        ),
        (
            "attn.qkv",
            "attn.qkv.bf16",
            "attn.qkv.w8",
            "attn.qkv.h512.w8",
            "qwen4-real-layer0-hc-t512.npy",
        ),
        (
            "attn.out",
            "attn.out.bf16",
            "attn.out.w8",
            "attn.out.h512.w8",
            "qwen4-layer3-attn-core-t512.npy",
        ),
    )

    results = []
    with Artifact.open(args.artifact) as artifact:
        for name, dense_id, plain_id, rotated_id, input_name in cases:
            words = bf16_words(args.raw / input_name)
            weight_id = rotated_id if args.rotate else plain_id
            result = project(
                args.ordinal, artifact, dense_id, weight_id, words, args.rotate
            )
            result["case"] = name
            result["input"] = input_name
            result["rotated"] = args.rotate
            results.append(result)
            print(json.dumps(result, sort_keys=True), flush=True)

    all_finite = all(r["nonfinite_fp32"] == 0 for r in results)
    fits_fp16 = all(r["whole_local_output_fits_fp16"] for r in results)
    summary = {
        "ordinal": args.ordinal,
        "rotated": args.rotate,
        "all_local_fp32_finite": all_finite,
        "all_local_outputs_fit_fp16": fits_fp16,
        "max_abs_fp32": max(r["max_abs_fp32"] for r in results),
    }
    print("SUMMARY " + json.dumps(summary, sort_keys=True), flush=True)
    return 0 if all_finite else 1


if __name__ == "__main__":
    raise SystemExit(main())
