#!/usr/bin/env python3
"""Run the complete BF16/W8A16/W8A8 probe on four Qwen4 main projections."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np


REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "plans/qwen4-hybrid/REPORTS/Q4-W8A8"


def load_probe(path: Path):
    spec = importlib.util.spec_from_file_location("_qwen4_w8a8_complete", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--gdn-core-input", type=Path, required=True)
    parser.add_argument("--attention-core-input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"output already exists: {args.output}")

    sys.path.insert(0, str(REPO / "components/shifter-runtime/src"))
    from shifter.weights.adapters.native_artifact.reader import Artifact

    probe = load_probe(args.probe)
    input = np.load(args.input)
    gdn_core = np.load(args.gdn_core_input)
    attention_core = np.load(args.attention_core_input)
    if input.shape != (512, 2048) or gdn_core.shape != (512, 4096) or attention_core.shape != (512, 4096):
        raise ValueError("unexpected probe input geometry")

    cases = {
        "gdn.qkvz": (input, "gdn.qkvz.bf16", "gdn.qkvz"),
        "gdn.out": (gdn_core, "gdn.out.bf16", "gdn.out"),
        "attn.qkv": (input, "attn.qkv.bf16", "attn.qkv"),
        "attn.out": (attention_core, "attn.out.bf16", "attn.out"),
    }
    result = {"artifact": str(args.artifact), "inputs": {}, "projections": {}}
    with Artifact(args.artifact) as artifact:
        for name, (values, dense_id, weight_prefix) in cases.items():
            result["inputs"][name] = {
                "shape": list(values.shape),
                "dtype": str(values.dtype),
            }
            for variant, weight_id in (
                ("plain", weight_prefix + ".w8"),
                ("h512", weight_prefix + ".h512.w8"),
            ):
                if artifact.object(weight_id) is None:
                    raise RuntimeError(f"missing artifact object: {weight_id}")
                print("CASE", variant, name, values.shape, flush=True)
                measured = probe.projection(
                    args.device,
                    artifact,
                    dense_id,
                    weight_id,
                    values,
                    512,
                    args.warmups,
                    args.repeats,
                )
                if measured.get("reference_available") is not False:
                    measured.pop("samples", None)
                result["projections"][f"{variant}/{name}"] = measured
                print(json.dumps(measured, sort_keys=True), flush=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
