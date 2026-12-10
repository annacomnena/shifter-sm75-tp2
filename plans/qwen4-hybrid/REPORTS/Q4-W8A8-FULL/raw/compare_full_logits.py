#!/usr/bin/env python3
"""Compare selected Qwen4 logits through the prepared TP2 recipe."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[5]
BUILD = Path(os.environ.get("SHIFTER_CUDA_BUILD", REPO / "build-sm75"))
for prefix in (
    BUILD,
    REPO / "components/shifter-runtime/src",
    REPO / "components/shifter-quant/python",
):
    sys.path.insert(0, str(prefix))

import shifter  # noqa: E402

if not hasattr(shifter, "_cuda"):
    import importlib.util

    candidates = sorted(BUILD.glob("_cuda*.so"))
    if not candidates:
        raise SystemExit(f"no CUDA extension under {BUILD}")
    spec = importlib.util.spec_from_file_location("shifter._cuda", candidates[0])
    cuda = importlib.util.module_from_spec(spec)
    sys.modules["shifter._cuda"] = cuda
    spec.loader.exec_module(cuda)
    shifter._cuda = cuda

RecipeOptions = shifter._cuda.RecipeOptions
from tokenizers import Tokenizer  # noqa: E402

from shifter.regions.shifter.qwen4_moe.cuda import Qwen4MoeRegions  # noqa: E402
from shifter.weights.adapters.native_artifact.reader import Artifact  # noqa: E402


def tokenizer(artifact_path: Path) -> Tokenizer:
    with Artifact.open(artifact_path) as artifact:
        resource = next(
            obj.id
            for obj in artifact.objects
            if obj.id.endswith("tokenizer.json")
        )
        return Tokenizer.from_str(artifact.read_object(resource).decode())


def options(devices: list[int], context: int, chunk: int) -> RecipeOptions:
    result = RecipeOptions()
    result.architecture = "qwen4_moe"
    result.device = devices[0]
    result.devices = devices
    result.tensor_parallel = len(devices)
    result.context = context
    result.chunk = chunk
    result.capacity = 1
    result.output_capacity = 1
    result.mtp_depth = 0
    result.graphs = False
    result.protected_a8 = True
    result.optimized_proposal = False
    result.int8_hadamard_kv = False
    result.protect_int8_query = False
    result.regions = dict(Qwen4MoeRegions.implementations)
    return result


def selected_logits(
    artifact: Path,
    tokens: list[int],
    devices: list[int],
    *,
    context: int,
    chunk: int,
    trace_layers: bool = False,
) -> tuple[
    np.ndarray,
    float,
    list[tuple[int, int, int, float | None]],
    list[tuple[int, int, int, float | None]],
    list[dict],
]:
    program = shifter._cuda.prepare_recipe(
        str(artifact),
        options(devices, context, chunk),
    )
    started = time.perf_counter()
    try:
        if trace_layers:
            program.enable_layer_trace(True)
        slot = program.reserve()
        if slot < 0:
            raise RuntimeError(f"{artifact}: failed to reserve a sequence slot")
        try:
            logits = program.execute(
                tokens,
                list(range(len(tokens))),
                slot,
                [len(tokens) - 1],
                False,
            )[0]
            traces = program.take_layer_trace() if trace_layers else []
            gdn_traces = program.take_gdn_trace() if trace_layers else []
        finally:
            program.release(slot)
    finally:
        program.close()
    trace_summaries = []
    for index, words in enumerate(traces):
        values = bf16_words_to_float32(words)
        finite = np.isfinite(values)
        trace_summaries.append(
            (
                index,
                int(finite.sum()),
                int(values.size),
                float(values[finite].max()) if finite.any() else None,
            )
        )
    gdn_trace_summaries = []
    gdn_trace_details = []
    for index, words in enumerate(gdn_traces):
        detail = trace_summary(index, words)
        gdn_trace_summaries.append(
            (
                detail["index"],
                detail["finite"],
                detail["elements"],
                detail["finite_max"],
            )
        )
        gdn_trace_details.append(detail)
    return (
        np.asarray(logits, dtype=np.float32).reshape(-1),
        time.perf_counter() - started,
        trace_summaries,
        gdn_trace_summaries,
        gdn_trace_details,
    )


def metrics(reference: np.ndarray, candidate: np.ndarray) -> dict:
    if reference.shape != candidate.shape:
        raise ValueError(
            f"logit shapes differ: {reference.shape} vs {candidate.shape}"
        )
    if not np.isfinite(reference).all() or not np.isfinite(candidate).all():
        raise ValueError("logits contain nonfinite values")
    delta = candidate.astype(np.float64) - reference.astype(np.float64)
    ref = reference.astype(np.float64)
    exponent = np.exp(ref - ref.max())
    reference_probability = exponent / exponent.sum()
    candidate_exponent = np.exp(candidate.astype(np.float64) - candidate.max())
    candidate_probability = candidate_exponent / candidate_exponent.sum()
    candidate_probability = np.maximum(candidate_probability, 1e-300)
    kl = float(
        np.sum(
            reference_probability
            * (np.log(np.maximum(reference_probability, 1e-300))
              - np.log(candidate_probability))
        )
    )
    reference_top = np.argpartition(reference, -5)[-5:]
    reference_top = reference_top[np.argsort(reference[reference_top])[::-1]]
    candidate_top = np.argpartition(candidate, -5)[-5:]
    candidate_top = candidate_top[np.argsort(candidate[candidate_top])[::-1]]
    denominator = float(np.linalg.norm(ref))
    cosine = float(
        np.dot(ref, candidate.astype(np.float64))
        / (denominator * float(np.linalg.norm(candidate.astype(np.float64))))
    )
    return {
        "shape": list(reference.shape),
        "reference_max": float(reference.max()),
        "candidate_max": float(candidate.max()),
        "max_abs": float(np.max(np.abs(delta))),
        "mean_abs": float(np.mean(np.abs(delta))),
        "rel_l2": float(np.linalg.norm(delta) / denominator),
        "cosine_similarity": cosine,
        "kl_reference_to_candidate": kl,
        "top1_equal": bool(reference_top[0] == candidate_top[0]),
        "reference_top1": int(reference_top[0]),
        "candidate_top1": int(candidate_top[0]),
        "reference_top5": reference_top.astype(int).tolist(),
        "candidate_top5": candidate_top.astype(int).tolist(),
        "top5_overlap": len(set(reference_top.tolist()) & set(candidate_top.tolist())),
    }


def finite_summary(logits: np.ndarray) -> dict:
    finite = np.isfinite(logits)
    return {
        "elements": int(logits.size),
        "finite": int(finite.sum()),
        "nonfinite": int((~finite).sum()),
        "nan": int(np.isnan(logits).sum()),
        "positive_infinity": int(np.isposinf(logits).sum()),
        "negative_infinity": int(np.isneginf(logits).sum()),
        "nonfinite_indices": np.flatnonzero(~finite).astype(int)[:32].tolist(),
        "finite_min": float(logits[finite].min()) if finite.any() else None,
        "finite_max": float(logits[finite].max()) if finite.any() else None,
    }


def bf16_words_to_float32(words: list[int]) -> np.ndarray:
    payload = np.asarray(words, dtype="<u2").astype(np.uint32) << np.uint32(16)
    return payload.view(np.float32)


def trace_summary(index: int, words: list[int]) -> dict:
    values = bf16_words_to_float32(words)
    finite = np.isfinite(values)
    finite_values = values[finite]
    nonfinite = np.flatnonzero(~finite)
    maximum = (
        int(np.argmax(np.abs(finite_values))) if finite_values.size else None
    )
    return {
        "index": index,
        "finite": int(finite.sum()),
        "elements": int(values.size),
        "nan": int(np.isnan(values).sum()),
        "positive_infinity": int(np.isposinf(values).sum()),
        "negative_infinity": int(np.isneginf(values).sum()),
        "nonfinite_indices": nonfinite[:64].astype(int).tolist(),
        "finite_min": (
            float(finite_values.min()) if finite_values.size else None
        ),
        "finite_max": (
            float(finite_values.max()) if finite_values.size else None
        ),
        "max_abs": (
            float(abs(finite_values[maximum])) if maximum is not None else None
        ),
        "max_abs_index": (
            int(np.flatnonzero(finite)[maximum]) if maximum is not None else None
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--prompt-tokens", default=1, type=int)
    parser.add_argument("--prompt", default="Count from one to ten in English:")
    parser.add_argument("--devices", default="0,1")
    parser.add_argument("--context", default=4096, type=int)
    parser.add_argument("--chunk", default=512, type=int)
    parser.add_argument("--trace-layers", action="store_true")
    args = parser.parse_args()
    devices = [int(item) for item in args.devices.split(",") if item.strip()]
    if not devices:
        raise SystemExit("--devices must name at least one GPU")
    frontend = tokenizer(args.reference)
    text = args.prompt
    if not text or args.prompt_tokens < 1:
        raise SystemExit("prompt must be nonempty and prompt-tokens must be positive")
    token_ids = frontend.encode(text, add_special_tokens=False).ids
    while len(token_ids) < args.prompt_tokens:
        text += args.prompt
        token_ids = frontend.encode(text, add_special_tokens=False).ids
    token_ids = token_ids[: args.prompt_tokens]
    if len(token_ids) != args.prompt_tokens:
        raise SystemExit(
            f"prompt produced {len(token_ids)} tokens, expected {args.prompt_tokens}"
        )

    (
        reference,
        reference_seconds,
        reference_trace,
        reference_gdn_trace,
        reference_gdn_details,
    ) = selected_logits(
        args.reference,
        token_ids,
        devices,
        context=args.context,
        chunk=args.chunk,
        trace_layers=args.trace_layers,
    )
    (
        candidate,
        candidate_seconds,
        candidate_trace,
        candidate_gdn_trace,
        candidate_gdn_details,
    ) = selected_logits(
        args.candidate,
        token_ids,
        devices,
        context=args.context,
        chunk=args.chunk,
        trace_layers=args.trace_layers,
    )
    summary = {
        "reference": str(args.reference),
        "candidate": str(args.candidate),
        "devices": devices,
        "tokens": token_ids,
        "reference_logits": finite_summary(reference),
        "candidate_logits": finite_summary(candidate),
        "prepare_from_open_through_release_seconds": {
            "reference": reference_seconds,
            "candidate": candidate_seconds,
        },
        "reference_layer_trace": reference_trace,
        "candidate_layer_trace": candidate_trace,
        "reference_gdn_trace": reference_gdn_trace,
        "candidate_gdn_trace": candidate_gdn_trace,
        "reference_gdn_trace_details": reference_gdn_details,
        "candidate_gdn_trace_details": candidate_gdn_details,
    }
    if np.isfinite(reference).all() and np.isfinite(candidate).all():
        summary["metrics"] = metrics(reference, candidate)
    print(
        json.dumps(
            summary,
            sort_keys=True,
        ),
        flush=True,
    )
    return 0 if "metrics" in summary else 1


if __name__ == "__main__":
    raise SystemExit(main())
