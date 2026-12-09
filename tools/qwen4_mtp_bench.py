#!/usr/bin/env python3
"""Measure Qwen4 MTP decode throughput through the public serving path.

One process runs a single speculative depth so the measured config is explicit.
The profile uses TP2, context 256, a single sequence and prefill chunk 128; each
prompt asks for a fixed number of tokens with ``ignore_eos`` so the decode rate
is over a stable interval. ``decode_tokens_per_second`` comes from the serving
timings (first token excluded) and ``speculative`` reports acceptance counts.

GPU work must run through tools/safe_run.sh.
"""

from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BUILD_DIR = Path(os.environ.get("SHIFTER_CUDA_BUILD", REPO / "build-sm75"))
for prefix in (BUILD_DIR, REPO / "components/shifter-runtime/src",
               REPO / "components/shifter-quant/python"):
    sys.path.insert(0, str(prefix))

import shifter  # noqa: E402

if not hasattr(shifter, "_cuda"):
    candidates = sorted(glob.glob(str(BUILD_DIR / "_cuda*.so")))
    if not candidates:
        raise SystemExit(f"no _cuda extension under {BUILD_DIR}")
    spec = importlib.util.spec_from_file_location("shifter._cuda", candidates[0])
    cuda = importlib.util.module_from_spec(spec)
    sys.modules["shifter._cuda"] = cuda
    spec.loader.exec_module(cuda)
    shifter._cuda = cuda

from shifter.configuration import Profile  # noqa: E402
from shifter.server.launch import prepare_profiles  # noqa: E402

PROMPTS = (
    "Count from one to ten in English:",
    "Explain why the sky appears blue in one paragraph.",
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/dev/shm/qwen4-mtp-real-40l.shiftr")
    parser.add_argument("--depth", type=int, default=0, help="MTP draft depth; 0 disables MTP")
    parser.add_argument("--tokens", type=int, default=24)
    parser.add_argument("--devices", default="0,1", help="comma-separated CUDA devices")
    parser.add_argument("--context", type=int, default=256)
    parser.add_argument("--prefill-chunk", type=int, default=128)
    parser.add_argument("--no-graphs", action="store_true")
    args = parser.parse_args()

    devices = [int(part) for part in args.devices.split(",") if part.strip()]
    if not devices:
        raise SystemExit("--devices must name at least one device")
    if args.tokens < 2:
        raise SystemExit("--tokens must be at least 2 to measure decode")
    profile = Profile(
        model=args.model, served_model_name="qwen4",
        tensor_parallel=len(devices), device=devices[0], devices=devices,
        context_size=args.context, cuda_graphs=not args.no_graphs,
        scheduling={"max_sequences": 1, "prefill_chunk_size": args.prefill_chunk},
        speculative=({"method": "mtp", "max_tokens": args.depth}
                     if args.depth else {"method": "none"}),
    )
    service = prepare_profiles([profile])
    try:
        for prompt in PROMPTS:
            result = service.complete(
                "qwen4", prompt,
                {"temperature": 0, "max_tokens": args.tokens, "ignore_eos": True},
            )
            print(json.dumps({
                "model": args.model, "depth": args.depth, "graphs": not args.no_graphs,
                "devices": devices, "tokens": args.tokens, "prompt": prompt,
                "text": result.text, "token_ids": result.tokens,
                "performance": result.performance,
            }), flush=True)
    finally:
        service.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
