#!/usr/bin/env python3
"""Emit one isolated W8A8 native-op call per projection for nsys."""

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
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"output already exists: {args.output}")

    sys.path.insert(0, str(REPO / "components/shifter-runtime/src"))
    from shifter.weights.adapters.native_artifact.reader import Artifact

    probe = load_probe(args.probe)
    x = np.load(args.input)
    cases = (
        ("gdn.qkvz", x, "gdn.qkvz.bf16", "gdn.qkvz.w8"),
        ("gdn.out", np.load(args.gdn_core_input), "gdn.out.bf16", "gdn.out.w8"),
        ("attn.qkv", x, "attn.qkv.bf16", "attn.qkv.w8"),
        ("attn.out", np.load(args.attention_core_input), "attn.out.bf16", "attn.out.w8"),
    )
    result = {}
    with Artifact(args.artifact) as artifact:
        for name, values, dense_id, weight_id in cases:
            print("PROFILE", name, flush=True)
            result[name] = probe.profile_w8a8(
                args.device, artifact, dense_id, weight_id, values
            )
            print(json.dumps(result[name], sort_keys=True), flush=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
