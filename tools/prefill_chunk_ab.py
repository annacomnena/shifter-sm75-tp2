#!/usr/bin/env python3
"""A/B prefill chunk size on the real SHI4 checkpoint with TP=1 or TP=2.

This script is GPU work. Run it ONLY through tools/safe_run.sh, e.g.:

  tools/safe_run.sh --timeout 1800 "SHI4 3P chunk A/B" \
    python tools/prefill_chunk_ab.py models/Qwen3.8-27B-SHI4.gguf \
    /tmp/shi4-cache --tp 2 --devices 0 1 --chunks 512 1024 2048

It prepares one program per chunk size (RecipeOptions::chunk is sealed at
prepare time), but reuses the already prepared native weights.cache across
chunks. Each repetition reserves and releases a fresh state slot, matching
examples/benchmark.py's fresh-state timing scope.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "components/shifter-runtime/build-sm75"))
sys.path.insert(0, str(REPO / "components/shifter-runtime/src"))
sys.path.insert(0, str(REPO / "components/shifter-quant/python"))

import _cuda  # noqa: E402

import shifter  # noqa: E402

shifter._cuda = _cuda
sys.modules["shifter._cuda"] = _cuda

from shifter.weights.adapters.ggml_shi4 import Reader  # noqa: E402


def options(tp: int, devices: list[int], *, context: int, chunk: int,
            clips: list[list[float]]) -> "_cuda.RecipeOptions":
    opt = _cuda.RecipeOptions()
    opt.architecture = "qwen3_5"
    opt.device = devices[0]
    opt.tensor_parallel = tp
    opt.devices = devices if tp == 2 else []
    opt.context = context
    opt.chunk = chunk
    opt.capacity = 1
    opt.output_capacity = 8
    opt.mtp_depth = 0
    opt.graphs = True
    opt.protected_a8 = True
    opt.optimized_proposal = False
    opt.int8_hadamard_kv = True
    opt.protect_int8_query = False
    opt.shi_execution = "three-product-dynamic"
    opt.three_product_clipping = [list(layer) for layer in clips]
    return opt


def read_clips(gguf: Path) -> list[list[float]]:
    reader = Reader(gguf)
    try:
        return reader.three_product_clipping
    finally:
        reader.close()


def measure(program, tokens: int, repeats: int, warmups: int) -> dict:
    wall, native = [], []
    bank = [(7 + i * 31) % 1000 for i in range(tokens)]
    positions = list(range(tokens))
    for repetition in range(warmups + repeats):
        slot = program.reserve()
        try:
            started = time.perf_counter()
            logits, seconds = program.execute(bank, positions, slot, [tokens - 1])
            elapsed = time.perf_counter() - started
            if not np.all(np.isfinite(np.asarray(logits, dtype=np.float32))):
                raise RuntimeError("non-finite logits; aborting A/B run")
        finally:
            program.release([slot])
        if repetition >= warmups:
            wall.append(elapsed)
            native.append(seconds)
    return {
        "wall_tokens_per_second": tokens / statistics.median(wall),
        "native_tokens_per_second": tokens / statistics.median(native),
        "native_ms": statistics.median(native) * 1000.0,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("gguf", type=Path)
    ap.add_argument("cache", type=Path, help="directory holding the prepared cache")
    ap.add_argument("--tp", type=int, choices=(1, 2), default=1)
    ap.add_argument("--devices", type=int, nargs="+", default=[0])
    ap.add_argument("--chunks", type=int, nargs="+", default=[512, 1024, 2048])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warmups", type=int, default=1)
    args = ap.parse_args()
    if (args.tp == 2 and len(args.devices) != 2) or (args.tp == 1 and len(args.devices) != 1):
        ap.error("TP=2 needs two devices, TP=1 needs one")
    if any(chunk % 128 for chunk in args.chunks):
        ap.error("every chunk must be a positive multiple of 128")
    if args.repeats < 1 or args.warmups < 1:
        ap.error("repeats and warmups must be positive")

    prepared = next(Path(args.cache).glob("ggml-shi4-v01-*"), None)
    if prepared is None:
        ap.error(f"no prepared cache under {args.cache}")
    cache_file = prepared / "weights.cache"
    clips = read_clips(args.gguf)
    context = max(8192, max(args.chunks) + 16)

    for chunk in args.chunks:
        started = time.perf_counter()
        program = _cuda.prepare_recipe(
            str(cache_file),
            options(args.tp, args.devices, context=context, chunk=chunk, clips=clips),
        )
        prepare_s = time.perf_counter() - started
        try:
            result = measure(program, chunk, args.repeats, args.warmups)
        finally:
            program.close()
        print(json.dumps({
            "event": "measurement",
            "tp": args.tp,
            "chunk": chunk,
            "prepare_seconds": prepare_s,
            "warmups": args.warmups,
            "repeats": args.repeats,
            **result,
        }), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
