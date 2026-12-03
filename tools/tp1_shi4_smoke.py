#!/usr/bin/env python3
"""Smoke-test the real Qwen3.8-27B SHI4 checkpoint end to end, TP=1.

This is deliberately minimal: load, prefill a short prompt, decode a few
tokens, print the logits. The point is to separate "loads and computes
something sane" from "loads and computes garbage", which the earlier geometry
checks could not distinguish.

Must be run through tools/safe_run.sh: it touches two GPUs.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
# The compiled binding lives in the local build tree unless the wheel is
# installed; put it first so `import _cuda` resolves without a pip install.
sys.path.insert(0, str(REPO / "components/shifter-runtime/build-sm75"))
sys.path.insert(0, str(REPO / "components/shifter-runtime/src"))
sys.path.insert(0, str(REPO / "components/shifter-quant/python"))

import _cuda  # noqa: E402  (built extension, resolved from the wheel or build tree)

import shifter  # noqa: E402

shifter._cuda = _cuda
sys.modules["shifter._cuda"] = _cuda

from shifter.weights.adapters.ggml_shi4 import Reader  # noqa: E402


def options(tp: int, devices: list[int], *, context: int, chunk: int,
            clips=()) -> "_cuda.RecipeOptions":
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
    # SHI4 policy has to be in place before prepare seals the recipe.
    opt.three_product_clipping = [list(layer) for layer in clips]
    return opt


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf", type=Path)
    ap.add_argument("cache", type=Path, help="directory holding the prepared cache")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--devices", type=int, nargs="+", default=[0])
    ap.add_argument("--context", type=int, default=256)
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--prompt-tokens", type=int, default=32)
    ap.add_argument("--decode-steps", type=int, default=8)
    args = ap.parse_args()

    device = args.devices[0]
    caps = _cuda.device_capabilities(device)
    print(f"device {device}: {caps['name']} {caps['architecture']} "
          f"(compiled {caps['compiled_architecture']}) compatible={caps['compatible']}")
    if not caps["compatible"]:
        print("FAIL: runtime reports the device incompatible")
        return 1

    # The clipping table belongs to the checkpoint, not the prepared cache, so
    # read it from the GGUF exactly as the serving path does.
    print("reading SHI4 clipping table...", flush=True)
    t0 = time.perf_counter()
    reader = Reader(args.gguf)
    try:
        clips = reader.three_product_clipping
        name = reader.meta["name"]
        n_banks = len(reader.banks)
    finally:
        reader.close()
    print(f"  {n_banks} banks, name={name}, {time.perf_counter()-t0:.1f}s")

    prepared = next(Path(args.cache).glob("ggml-shi4-v01-*"), None)
    if prepared is None:
        print(f"FAIL: no prepared cache under {args.cache}")
        return 1
    cache_file = prepared / "weights.cache"

    print(f"prepare_recipe tp={args.tp} ({len(clips)} layer clip sets) ...", flush=True)
    t0 = time.perf_counter()
    program = _cuda.prepare_recipe(str(cache_file), options(
        args.tp, args.devices, context=args.context, chunk=args.chunk, clips=clips))
    print(f"  prepared in {time.perf_counter()-t0:.1f}s")
    try:
        print("  memory:", dict(program.memory()))
        slot = program.reserve()
        print(f"  slot reserved: {slot}")

        prompt = [(7 + i * 31) % 1000 for i in range(args.prompt_tokens)]
        positions = list(range(len(prompt)))
        print(f"prefill {len(prompt)} tokens ...", flush=True)
        t0 = time.perf_counter()
        logits_arr, seconds = program.execute(prompt, positions, slot, [len(prompt) - 1])
        logits = np.asarray(logits_arr, dtype=np.float32).reshape(-1)
        print(f"  prefill {seconds*1000:.1f}ms, logits shape={logits.shape}")

        # Sanity: a working model produces finite, non-degenerate logits whose
        # top-k spans a plausible range. A broken kernel typically yields
        # all-equal, all-zero, or NaN values instead.
        if not np.all(np.isfinite(logits)):
            print(f"FAIL: logits contain non-finite values "
                  f"({np.count_nonzero(~np.isfinite(logits))}/{logits.size})")
            return 1
        top = np.argsort(logits)[::-1][:5]
        print(f"  top-5 token ids: {top.tolist()}")
        print(f"  top-5 logits:    {[round(float(logits[i]), 4) for i in top]}")
        spread = float(logits.max() - logits.min())
        std = float(logits.std())
        print(f"  logit spread={spread:.3f} std={std:.3f}")
        if spread <= 0.0:
            print("FAIL: logits are constant; the projection produced nothing")
            return 1

        current = int(top[0])
        print(f"decode {args.decode_steps} steps from token {current} ...", flush=True)
        for step in range(args.decode_steps):
            pos = [len(prompt) + step]
            d_arr, dsec = program.execute([current], pos, slot, [0])
            dlogits = np.asarray(d_arr, dtype=np.float32).reshape(-1)
            if not np.all(np.isfinite(dlogits)):
                print(f"FAIL: decode step {step} produced non-finite logits")
                return 1
            nxt = int(np.argmax(dlogits))
            print(f"  step {step}: {dsec*1000:.2f}ms -> token {nxt} "
                  f"(logit {float(dlogits[nxt]):.4f}, spread {float(dlogits.max()-dlogits.min()):.3f})")
            current = nxt

        print("tp1 smoke test passed")
        return 0
    finally:
        program.close()


if __name__ == "__main__":
    sys.exit(main())
