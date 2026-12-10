#!/usr/bin/env python3
"""Qwen4 dense-W8A8 full-model finite-value and throughput probe."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
BUILD = Path(os.environ.get("SHIFTER_CUDA_BUILD", REPO / "build-sm75"))
for prefix in (BUILD, REPO / "components/shifter-runtime/src",
               REPO / "components/shifter-quant/python"):
    sys.path.insert(0, str(prefix))
import shifter

if not hasattr(shifter, "_cuda"):
    files = sorted(BUILD.glob("_cuda*.so"))
    if not files:
        raise SystemExit(f"no _cuda extension under {BUILD}")
    spec = importlib.util.spec_from_file_location("shifter._cuda", files[0])
    native = importlib.util.module_from_spec(spec)
    sys.modules["shifter._cuda"] = native
    spec.loader.exec_module(native)
    shifter._cuda = native

from tokenizers import Tokenizer
from shifter.regions.shifter.qwen4_moe.cuda import Qwen4MoeRegions
from shifter.weights.adapters.native_artifact.reader import Artifact

MODEL = REPO / "models/Qwen4-35B-A3B-Shifter-W4W5-DenseW8A8-H512.shiftr"
PROMPT = ("Explain how a hybrid language model combines recurrent linear attention "
          "and full attention for long contexts, then list the evidence needed to "
          "trust full-model inference.")
PAD = " Continue with runtime evidence, state isolation, and finite checks."


def ints(text: str) -> list[int]:
    try:
        values = [int(item) for item in text.split(",") if item.strip()]
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected integers") from error
    if not values or any(value < 0 for value in values):
        raise argparse.ArgumentTypeError("expected nonnegative integers")
    return values


def recipe(args, graphs: bool):
    value = shifter._cuda.RecipeOptions()
    value.architecture = "qwen4_moe"
    value.device = args.devices[0]
    value.devices = list(args.devices)
    value.tensor_parallel = len(args.devices)
    value.context = args.context
    value.chunk = args.chunk
    value.capacity = 1
    value.output_capacity = 256
    value.mtp_depth = 0
    value.graphs = graphs
    value.protected_a8 = True
    value.optimized_proposal = False
    value.int8_hadamard_kv = False
    value.protect_int8_query = False
    value.regions = dict(Qwen4MoeRegions.implementations)
    return value


def recipe_json(value):
    return {
        "architecture": value.architecture,
        "device": value.device,
        "devices": list(value.devices),
        "tensor_parallel": value.tensor_parallel,
        "context": value.context,
        "chunk": value.chunk,
        "capacity": value.capacity,
        "output_capacity": value.output_capacity,
        "mtp_depth": value.mtp_depth,
        "graphs": value.graphs,
        "protected_a8": value.protected_a8,
        "int8_hadamard_kv": value.int8_hadamard_kv,
        "protect_int8_query": value.protect_int8_query,
    }


def check(values, label: str):
    vector = np.asarray(values, dtype=np.float32).reshape(-1)
    good = np.isfinite(vector)
    if not good.all():
        raise RuntimeError(f"{label}: {good.size - int(good.sum())} nonfinite")
    space = vector[good]
    return {"elements": int(space.size), "min": float(space.min()),
            "max": float(space.max()), "max_abs": float(np.abs(space).max())}


def check_trace(words: list[int], label: str):
    bits = np.asarray(words, dtype="<u2").astype(np.uint32) << np.uint32(16)
    return check(bits.view(np.float32), label)


def tokenizer_for(model: Path) -> Tokenizer:
    with Artifact.open(model) as artifact:
        item = next(x for x in artifact.by_id if x.endswith("tokenizer.json"))
        return Tokenizer.from_str(artifact.read_object(item).decode())


def tokens_for(tokenizer: Tokenizer, count: int) -> list[int]:
    text = PROMPT
    while len(tokenizer.encode(text, add_special_tokens=False).ids) < count:
        text += PAD
    result = tokenizer.encode(text, add_special_tokens=False).ids[:count]
    if len(result) != count:
        raise RuntimeError(f"tokenizer gave {len(result)}, expected {count}")
    return result


def execute(program, tokens: list[int], slot: int, rows: list[int]):
    begin = int(program.frontiers()[slot])
    positions = list(range(begin, begin + len(tokens)))
    logits, seconds = program.execute(tokens, positions, slot, rows, False)
    result = np.asarray(logits, dtype=np.float32)
    if result.shape != (len(rows), program.public_vocabulary):
        raise RuntimeError(f"unexpected execute shape {result.shape}")
    return result, float(seconds)


def prefill(program, tokens: list[int], slot: int):
    positions = list(range(len(tokens)))
    logits, seconds = program.execute(tokens, positions, slot, [len(tokens) - 1], False)
    result = np.asarray(logits, dtype=np.float32)
    if result.shape != (1, program.public_vocabulary):
        raise RuntimeError(f"unexpected prefill shape {result.shape}")
    return result[0], float(seconds)


def sample(program, tokens: list[int], steps: int, tokenizer: Tokenizer):
    slot = -1
    start = time.perf_counter()
    sequence = []
    try:
        slot = program.reserve()
        if slot < 0 or list(program.frontiers())[slot]:
            raise RuntimeError("invalid fresh reservation")
        reserved = time.perf_counter()
        logits, native = prefill(program, tokens, slot)
        prefilled = time.perf_counter()
        check(logits, "prefill logits")
        pending = int(np.argmax(logits))
        decode_native = decode_wall = 0.0
        for step in range(steps):
            began = time.perf_counter()
            logits, seconds = execute(program, [pending], slot, [0])
            decode_wall += time.perf_counter() - began
            decode_native += seconds
            check(logits[0], f"decode {step} logits")
            pending = int(np.argmax(logits[0]))
            sequence.append(pending)
    finally:
        if slot >= 0:
            program.release(slot)
        end = time.perf_counter()
    return {"prefill_native": native, "prefill_wall": prefilled - reserved,
            "decode_native": decode_native, "decode_wall": decode_wall,
            "lease_wall": end - start, "tokens": sequence,
            "text": tokenizer.decode(sequence, skip_special_tokens=False)}


def traced(model: Path, tokens: list[int], steps: int, args):
    program = shifter._cuda.prepare_recipe(str(model), recipe(args, False))
    slot = -1
    try:
        program.enable_layer_trace(True)
        slot = program.reserve()
        if slot < 0:
            raise RuntimeError("invalid trace reservation")
        logits, _ = prefill(program, tokens, slot)
        check(logits, "trace prefill logits")
        full_layer, full_gdn = program.take_layer_trace(), program.take_gdn_trace()
        pending, decoded = int(np.argmax(logits)), None
        for step in range(steps):
            scores, _ = execute(program, [pending], slot, [0])
            check(scores[0], f"trace decode {step} logits")
            decoded = int(np.argmax(scores[0]))
            pending = decoded
        dec_layer = program.take_layer_trace() if steps else []
        dec_gdn = program.take_gdn_trace() if steps else []
        summaries = []
        for name, entries in (("prefill_residual", full_layer), ("prefill_gdn", full_gdn),
                              ("decode_residual", dec_layer), ("decode_gdn", dec_gdn)):
            for index, words in enumerate(entries):
                check_trace(words, f"{name} {index}")
            summaries.append({"name": name, "boundaries": len(entries),
                              "checked": len(entries)})
        return {"prefill_logits": check(logits, "trace prefill logits"),
                "decode_token": decoded, "trace": summaries}
    finally:
        if slot >= 0:
            program.release(slot)
        program.close()


def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--tokens", type=ints, default="1,4,5,16,17,128,512")
    parser.add_argument("--devices", type=ints, default="0,1")
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--chunk", type=int, default=512)
    parser.add_argument("--decode", type=int, default=8)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--no-graphs", action="store_true")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.tokens or min(args.tokens) < 1:
        parser.error("tokens must be positive")
    if not args.devices or len(args.devices) != len(set(args.devices)):
        parser.error("devices must be nonempty and unique")
    if args.context < max(args.tokens) + args.decode or args.chunk % 128:
        parser.error("context must cover decode and chunk must be 128-aligned")
    if args.chunk < max(args.tokens) or args.decode < 0 or args.warmups < 0 or args.repeats < 1:
        parser.error("chunk coverage, decode/warmups nonnegative, repeats positive")
    return args


def output(path: Path | None, data: dict[str, object]):
    text = json.dumps(data, indent=2, ensure_ascii=False)
    if path is None:
        print(text, flush=True)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n")
        print(json.dumps({"output": str(path.resolve())}), flush=True)


def main() -> int:
    args = parse()
    model = args.model.resolve()
    tokenizer = tokenizer_for(model)
    record = {"model": str(model),
              "options": recipe_json(recipe(args, not args.no_graphs)),
              "protocol": {"warmups": args.warmups, "repeats": args.repeats,
                           "decode_steps": args.decode,
                           "decode_tokens": "continuations after the prefill-predicted token",
                           "native_timing": "CUDA events around model execution",
                           "wall_timing": "execute including selected-logit readback",
                           "fresh_state_per_sample": True},
              "cases": []}
    prepared = None
    try:
        prepared = shifter._cuda.prepare_recipe(str(model), recipe(args, not args.no_graphs))
        record["memory"] = dict(prepared.memory())
        shapes = [(count, args.decode if count == args.tokens[0] else (1 if args.decode else 0))
                  for count in sorted(args.tokens, reverse=True)]
        for _ in range(args.warmups):
            for count, steps in shapes:
                sample(prepared, tokens_for(tokenizer, count), steps, tokenizer)
        first_tokens = tokens_for(tokenizer, args.tokens[0])
        for count in args.tokens:
            tokens = tokens_for(tokenizer, count)
            measured = [sample(prepared, tokens, args.decode, tokenizer)
                        for _ in range(args.repeats)]
            native = [float(item["prefill_native"]) for item in measured]
            wall = [float(item["prefill_wall"]) for item in measured]
            decode_native = [float(item["decode_native"]) for item in measured]
            decode_wall = [float(item["decode_wall"]) for item in measured]
            item = {"prefill_tokens": count,
                    "prefill_native_seconds": statistics.median(native),
                    "prefill_wall_seconds": statistics.median(wall),
                    "prefill_native_tokens_per_second": count / statistics.median(native),
                    "decode_native_tokens_per_second": (
                        args.decode / statistics.median(decode_native) if args.decode else None),
                    "decode_native_seconds": statistics.median(decode_native),
                    "decode_wall_tokens_per_second": (
                        args.decode / statistics.median(decode_wall) if args.decode else None),
                    "decode_wall_seconds": statistics.median(decode_wall),
                    "text": measured[-1]["text"], "decode_tokens": measured[-1]["tokens"]}
            record["cases"].append(item)
            print(json.dumps(item, ensure_ascii=False), flush=True)
        if args.trace:
            prepared.close()
            prepared = None
            record["trace"] = traced(model, first_tokens, min(1, args.decode), args)
    except Exception as error:
        record["error"] = f"{type(error).__name__}: {error}"
        output(args.output, record)
        raise
    finally:
        if prepared is not None:
            prepared.close()
    output(args.output, record)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
