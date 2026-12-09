#!/usr/bin/env python3
"""Benchmark real Qwen4 text prefill through the public CUDA recipe API.

Each measured call uses one fresh state lease: reserve, execute, then release.
The wall interval begins before reserve and ends after the public execute
returns. It therefore includes state reset, frontier checks, input staging,
host synchronization, and selected-logit readback. Release is outside that
wall interval.

The public execute return value contains a CUDA-event interval. Its event start
is recorded before the model body and its event end after it. Score readback
and host synchronization happen after the end event. That field is named
``cuda_event_seconds``.

The four-layer artifact contains real GDN on layers 0, 1 and 2, then a full
attention layer. Its runtime path executes dense causal attention and does not
execute a QSA/indexer path. Results are therefore a dense-attention surrogate
for this four-layer chain. The artifact does not establish full Qwen4 QSA
semantics.

GPU work must run through tools/safe_run.sh. A T=128 smoke must pass before
compute-sanitizer memcheck. Do not run larger T before memcheck is clean.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
BUILD_DIR = Path(
    os.environ.get(
        "SHIFTER_CUDA_BUILD",
        REPO / "components/shifter-runtime/build-sm75",
    )
)
for prefix in (
    BUILD_DIR,
    REPO / "components/shifter-runtime/src",
    REPO / "components/shifter-quant/python",
):
    sys.path.insert(0, str(prefix))

import _cuda  # noqa: E402

import shifter  # noqa: E402

shifter._cuda = _cuda
sys.modules["shifter._cuda"] = _cuda

from tokenizers import Tokenizer  # noqa: E402

from shifter.regions.shifter.qwen4_moe.cuda import Qwen4MoeRegions  # noqa: E402
from shifter.weights.adapters.native_artifact.framing import (  # noqa: E402
    HEADER,
    MAGIC,
    PART_MAGIC,
)
from shifter.weights.adapters.native_artifact.reader import Artifact  # noqa: E402
from shifter.weights.adapters.native_artifact.schema import ResourceObject, TensorObject  # noqa: E402


SCOPE = (
    "Real Qwen4 four text-layer main forward; layer 3 uses dense causal attention "
    "surrogate; QSA/indexer execution is absent"
)
PROMPT = (
    "This benchmark measures the main text forward of a four-layer hybrid "
    "language model. Its layer sequence is a recurrent linear-attention block, "
    "a second recurrent linear-attention block, a third recurrent linear-attention "
    "block with an n-gram vocabulary feature, and a full-attention block. The "
    "description focuses on observable runtime behavior and avoids claims about "
    "components that the selected execution path does not invoke. "
    "Explain how a hybrid language model combines recurrent linear attention "
    "and full attention to process long contexts efficiently. Compare the roles "
    "of local token mixing, persistent compressed state, and exact retrieval of "
    "recent or selected context. Then describe how a mixture of experts routes "
    "tokens, why shared experts can stabilize routing, and what measurements a "
    "runtime engineer should collect before trusting a four-layer end-to-end "
    "prefill benchmark. Include prefill throughput, memory, numerical sanity, "
    "state isolation between runs, cache correctness, and failure handling. "
    "Finish with a concise checklist that distinguishes a working reference "
    "path from a production-ready implementation of sparse attention."
)


class RunFailure(RuntimeError):
    pass


def file_sha256(path: Path, chunk_bytes: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(chunk_bytes):
            digest.update(block)
    return digest.hexdigest()


def artifact_check(path: Path) -> dict[str, Any]:
    started = time.perf_counter()
    with path.open("rb") as entry:
        raw_entry_header = entry.read(HEADER.size)
    if len(raw_entry_header) != HEADER.size:
        raise RunFailure("artifact entry header is truncated")
    entry_magic, entry_json_bytes, entry_artifact_id = HEADER.unpack(
        raw_entry_header
    )
    if entry_magic != MAGIC:
        raise RunFailure("artifact entry has an invalid magic")
    files = [
        {
            "role": "entry",
            "path": str(path.resolve()),
            "file_bytes": path.stat().st_size,
            "header_magic": entry_magic.hex(),
            "artifact_id": entry_artifact_id.hex(),
            "directory_json_bytes": entry_json_bytes,
        }
    ]
    with Artifact(path) as artifact:
        if artifact.artifact_id != entry_artifact_id:
            raise RunFailure("entry header and directory artifact IDs differ")
        for index, directory_file in enumerate(
            artifact.directory.files[1:], start=1
        ):
            continuation = path.parent / directory_file.path
            with continuation.open("rb") as source:
                raw_continuation_header = source.read(HEADER.size)
            if len(raw_continuation_header) != HEADER.size:
                raise RunFailure(
                    f"{continuation}: continuation header is truncated"
                )
            part_magic, part_index, continuation_artifact_id = HEADER.unpack(
                raw_continuation_header
            )
            if part_magic != PART_MAGIC:
                raise RunFailure(
                    f"{continuation}: continuation has an invalid magic"
                )
            if part_index != index:
                raise RunFailure(
                    f"{continuation}: file index {part_index} != {index}"
                )
            if continuation_artifact_id != artifact.artifact_id:
                raise RunFailure(
                    f"{continuation}: continuation artifact ID differs"
                )
            files.append(
                {
                    "role": "continuation",
                    "index": index,
                    "path": str(continuation.resolve()),
                    "file_bytes": continuation.stat().st_size,
                    "header_magic": part_magic.hex(),
                    "artifact_id": continuation_artifact_id.hex(),
                }
            )
        metadata = artifact.directory.metadata
        resources = {
            obj.id: obj for obj in artifact.objects if isinstance(obj, ResourceObject)
        }
        tokenizer_objects = [
            obj
            for obj in artifact.objects
            if isinstance(obj, TensorObject)
            and ("token" in obj.id.lower() or "embed" in obj.id.lower())
        ]
        tokenizer_resource_id = next(
            (
                object_id
                for object_id in resources
                if object_id.endswith("tokenizer.json")
            ),
            None,
        )
        result = {
            "path": str(path.resolve()),
            "entry_stem": path.stem,
            "file_bytes": path.stat().st_size,
            "artifact_id": artifact.artifact_id.hex(),
            "architecture": metadata.get("architecture"),
            "name": metadata.get("name"),
            "ple_source_dir": metadata.get("ple_source_dir"),
            "files": files,
            "directory_files": [
                {
                    "path": directory_file.path,
                    "payload_bytes": directory_file.payload_bytes,
                }
                for directory_file in artifact.directory.files
            ],
            "objects": len(artifact.objects),
            "bindings": len(artifact.directory.bindings),
            "uses": len(artifact.directory.uses),
            "resources": sorted(resources),
            "tokenizer_resource": tokenizer_resource_id,
            "tokenizer_objects": [
                {
                    "id": obj.id,
                    "shape": list(obj.shape),
                    "format": obj.format,
                    "layout": obj.layout,
                }
                for obj in tokenizer_objects
            ],
            "parse_seconds": time.perf_counter() - started,
        }
        if result["architecture"] != "qwen4_moe":
            raise RunFailure(
                f"artifact architecture is {result['architecture']!r}, "
                "expected 'qwen4_moe'"
            )
        if tokenizer_resource_id is None:
            raise RunFailure("artifact has no tokenizer.json resource")
        return result


def validate_mixer_parents(
    artifact: Artifact,
    *,
    encoder_artifact: Path | None,
) -> dict[str, Any]:
    parents = {
        layer: {
            "object": f"text.layers.{layer}.gdn.qkv",
            "roles": (
                ("query", 0, 4_194_304),
                ("key", 4_194_304, 8_388_608),
                ("value", 8_388_608, 16_777_216),
                ("z", 16_777_216, 25_165_824),
            ),
            "shape": (12288, 2048),
        }
        for layer in range(3)
    }
    parents[3] = {
        "object": "text.layers.3.attn.qkv",
        "roles": (
            ("query", 0, 8_388_608),
            ("key", 8_388_608, 9_437_184),
            ("gate", 9_437_184, 17_825_792),
            ("value", 17_825_792, 18_874_368),
        ),
        "shape": (9216, 2048),
    }
    records = {}
    for layer, expected in parents.items():
        parent = artifact.by_id.get(expected["object"])
        if not isinstance(parent, TensorObject):
            raise RunFailure(f"missing mixer tensor parent {expected['object']}")
        if parent.shape != expected["shape"]:
            raise RunFailure(
                f"{parent.id}: shape {parent.shape} != {expected['shape']}"
            )
        if (parent.format, parent.layout) != ("bf16", "contiguous_le_v1"):
            raise RunFailure(
                f"{parent.id}: storage {parent.format}/{parent.layout} is not "
                "BF16 contiguous"
            )
        role_records = []
        expected_roles = {}
        for role, begin, end in expected["roles"]:
            role_name = (
                f"text/layers/{layer}/gdn/{role}"
                if layer < 3
                else f"text/layers/{layer}/attention/{role}"
            )
            expected_roles[role_name] = {
                "parts": [{"object": parent.id, "range": [begin, end]}]
            }
            role_records.append(
                {
                    "role": role_name,
                    "range": [begin, end],
                    "elements": end - begin,
                }
            )
        for role_name, expected_binding in expected_roles.items():
            actual_binding = artifact.directory.bindings.get(role_name)
            if actual_binding != expected_binding:
                raise RunFailure(
                    f"{role_name}: binding {actual_binding} != {expected_binding}"
                )
        covered = sorted(
            (begin, end)
            for _, begin, end in expected["roles"]
        )
        if any(left[1] != right[0] for left, right in zip(covered, covered[1:])):
            raise RunFailure(f"{parent.id}: role ranges are not contiguous")
        if covered[0][0] != 0 or covered[-1][1] != parent.shape[0] * parent.shape[1]:
            raise RunFailure(f"{parent.id}: role ranges do not cover the parent")
        records[str(layer)] = {
            "object": parent.id,
            "shape": list(parent.shape),
            "format": parent.format,
            "layout": parent.layout,
            "roles": role_records,
        }

    control_records = {}
    for layer in range(3):
        expected_roles = {
            f"text/layers/{layer}/gdn/a_projection": [0, 65_536],
            f"text/layers/{layer}/gdn/b_projection": [65_536, 131_072],
        }
        selected_objects = set()
        for role_name, expected_range in expected_roles.items():
            binding = artifact.directory.bindings.get(role_name)
            if not isinstance(binding, dict) or set(binding) != {"parts"}:
                raise RunFailure(
                    f"{role_name}: GDN control must be a sliced parent binding"
                )
            parts = binding["parts"]
            if (
                len(parts) != 1
                or any(set(part) != {"object", "range"} for part in parts)
                or parts[0]["range"] != expected_range
            ):
                raise RunFailure(
                    f"{role_name}: expected one range {expected_range}, got {binding}"
                )
            selected_objects.add(parts[0]["object"])
        if len(selected_objects) != 1:
            raise RunFailure(
                f"layer {layer}: GDN A/B must share one physical parent"
            )
        parent_id = next(iter(selected_objects))
        parent = artifact.by_id.get(parent_id)
        if not isinstance(parent, TensorObject) or parent.shape != (64, 2048):
            raise RunFailure(
                f"{parent_id}: expected a [64,2048] BF16 tensor"
            )
        if (parent.format, parent.layout) != (
            "bf16",
            "contiguous_le_v1",
        ):
            raise RunFailure(f"{parent_id}: expected BF16 contiguous storage")
        control_records[str(layer)] = {
            "object": parent.id,
            "shape": list(parent.shape),
            "format": parent.format,
            "layout": parent.layout,
            "roles": expected_roles,
        }

    source_comparison = None
    if encoder_artifact is not None:
        source_roles = (
            ("gdn/query", "gdn/query"),
            ("gdn/key", "gdn/key"),
            ("gdn/value", "gdn/value"),
            ("gdn/z", "gdn/z"),
            ("attention/query", "attn/query"),
            ("attention/key", "attn/key"),
            ("attention/gate", "attn/gate"),
            ("attention/value", "attn/value"),
        )
        with Artifact(encoder_artifact) as source:
            comparisons = []
            mixer_roles = {
                layer: tuple(
                    f"text/layers/{layer}/gdn/{role}"
                    for role in ("query", "key", "value", "z")
                )
                if layer < 3
                else tuple(
                    f"text/layers/3/attention/{role}"
                    for role in ("query", "key", "gate", "value")
                )
                for layer in range(4)
            }
            for layer in range(4):
                parent = artifact.by_id[
                    f"text.layers.{layer}.gdn.qkv"
                    if layer < 3
                    else "text.layers.3.attn.qkv"
                ]
                source_bindings = {
                    name: source.directory.bindings[name]
                    for name in mixer_roles[layer]
                }
                source_bytes = b"".join(
                    source.read_object(binding["object"])
                    for binding in source_bindings.values()
                )
                parent_bytes = artifact.read_object(parent.id)
                equal = source_bytes == parent_bytes
                if not equal:
                    raise RunFailure(
                        f"{parent.id}: concatenated source payloads differ"
                    )
                comparisons.append(
                    {
                        "layer": layer,
                        "source_bindings": sorted(source_bindings),
                        "source_bytes": len(source_bytes),
                        "parent_bytes": len(parent_bytes),
                        "byte_equal": equal,
                    }
                )
            for layer in range(3):
                control_parent = artifact.by_id[
                    control_records[str(layer)]["object"]
                ]
                control_parent_bytes = artifact.read_object(control_parent.id)
                # Runtime order is A then B, independent of old object IDs.
                source_control_bytes = (
                    source.read_object(
                        source.directory.bindings[
                            f"text/layers/{layer}/gdn/a_projection"
                        ]["object"]
                    )
                    + source.read_object(
                        source.directory.bindings[
                            f"text/layers/{layer}/gdn/b_projection"
                        ]["object"]
                    )
                )
                if source_control_bytes != control_parent_bytes:
                    raise RunFailure(
                        f"{control_parent.id}: concatenated A/B payloads differ"
                    )
                comparisons.append(
                    {
                        "layer": layer,
                        "kind": "gdn_control",
                        "source_bytes": len(source_control_bytes),
                        "parent_bytes": len(control_parent_bytes),
                        "byte_equal": True,
                    }
                )
            old_bindings = source.directory.bindings
            new_bindings = artifact.directory.bindings
            changed = {
                role
                for role in old_bindings
                if old_bindings[role] != new_bindings.get(role)
            }
            missing = sorted(set(old_bindings) - set(new_bindings))
            added = sorted(set(new_bindings) - set(old_bindings))
            parentized_roles = {
                role
                for roles in mixer_roles.values()
                for role in roles
            }
            parentized_roles.update(
                f"text/layers/{layer}/gdn/{role}"
                for layer in range(3)
                for role in ("a_projection", "b_projection")
            )
            non_mixer_changed = sorted(
                role
                for role in changed
                if role not in parentized_roles
            )
            if missing or added or non_mixer_changed:
                raise RunFailure(
                    "repack changed bindings outside the mixer parents: "
                    f"missing={missing}, added={added}, "
                    f"changed={non_mixer_changed}"
                )
            source_comparison = {
                "encoder_artifact": str(encoder_artifact.resolve()),
                "payloads": comparisons,
                "changed_binding_count": len(changed),
                "changed_bindings": sorted(changed),
                "uses_equal": source.directory.uses == artifact.directory.uses,
                "components_equal": (
                    source.directory.components == artifact.directory.components
                ),
                "metadata_equal": (
                    source.directory.metadata == artifact.directory.metadata
                ),
                "provenance_equal": (
                    source.directory.provenance == artifact.directory.provenance
                ),
            }
            for key in (
                "uses_equal",
                "components_equal",
                "metadata_equal",
                "provenance_equal",
            ):
                if not source_comparison[key]:
                    raise RunFailure(f"repack changed {key}")
    return {
        "parents": records,
        "gdn_controls": control_records,
        "source_comparison": source_comparison,
    }


def tokenizer_check(
    artifact_path: Path,
    token_limit: int,
    prompt_text: str | None = None,
) -> dict[str, Any]:
    with Artifact(artifact_path) as artifact:
        resource_id = next(
            object_id
            for object_id in artifact.by_id
            if object_id.endswith("tokenizer.json")
        )
        tokenizer_bytes = artifact.read_object(resource_id)
    tokenizer = Tokenizer.from_str(tokenizer_bytes.decode("utf-8"))
    text = PROMPT if prompt_text is None else prompt_text
    tokens = tokenizer.encode(text, add_special_tokens=False).ids
    if len(tokens) < token_limit:
        raise RunFailure(
            f"prompt produced {len(tokens)} tokens, fewer than requested {token_limit}"
        )
    used = tokens[:token_limit]
    return {
        "resource": resource_id,
        "resource_sha256": hashlib.sha256(tokenizer_bytes).hexdigest(),
        "vocabulary": len(tokenizer.get_vocab()),
        "prompt_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "tokens": used,
        "tokens_sha256": hashlib.sha256(
            np.asarray(used, dtype=np.int64).tobytes()
        ).hexdigest(),
        "full_prompt_tokens": len(tokens),
        "decoded_prefix_sha256": hashlib.sha256(
            tokenizer.decode(used, skip_special_tokens=False).encode("utf-8")
        ).hexdigest(),
    }


def text_for_token_count(tokenizer: Tokenizer, requested: int) -> str:
    if requested <= len(tokenizer.encode(PROMPT, add_special_tokens=False).ids):
        return PROMPT
    unit = (
        "\nContinue the technical analysis with concrete implementation details, "
        "failure modes, state invariants, numerical checks, and observable "
        "runtime evidence."
    )
    extended = PROMPT
    while len(tokenizer.encode(extended, add_special_tokens=False).ids) <= requested:
        extended += unit
    return extended


def recipe_options(
    args: argparse.Namespace, *, context: int, chunk: int
) -> "_cuda.RecipeOptions":
    options = _cuda.RecipeOptions()
    options.architecture = "qwen4_moe"
    options.device = args.device
    options.tensor_parallel = 1
    options.devices = []
    options.context = context
    options.chunk = chunk
    options.capacity = 1
    options.output_capacity = 1
    options.mtp_depth = 0
    options.graphs = False
    options.protected_a8 = True
    options.optimized_proposal = False
    options.int8_hadamard_kv = False
    options.protect_int8_query = False
    options.regions = dict(Qwen4MoeRegions.implementations)
    return options


def options_record(options: "_cuda.RecipeOptions") -> dict[str, Any]:
    return {
        "architecture": options.architecture,
        "device": options.device,
        "tensor_parallel": options.tensor_parallel,
        "devices": list(options.devices),
        "context": options.context,
        "chunk": options.chunk,
        "capacity": options.capacity,
        "output_capacity": options.output_capacity,
        "mtp_depth": options.mtp_depth,
        "graphs": options.graphs,
        "protected_a8": options.protected_a8,
        "int8_hadamard_kv": options.int8_hadamard_kv,
        "protect_int8_query": options.protect_int8_query,
        "regions": dict(options.regions),
    }


def run_prepare(
    args: argparse.Namespace, *, context: int, chunk: int
) -> tuple[Any, dict[str, Any]]:
    options = recipe_options(args, context=context, chunk=chunk)
    print(
        "options "
        + json.dumps(options_record(options), sort_keys=True),
        flush=True,
    )
    started = time.perf_counter()
    program = _cuda.prepare_recipe(str(Path(args.artifact).resolve()), options)
    elapsed = time.perf_counter() - started
    record = {
        "prepare_seconds": elapsed,
        "memory": dict(program.memory()),
        "memory_per_rank": [
            dict(rank) for rank in program.memory_per_rank()
        ],
        "public_vocabulary": program.public_vocabulary,
        "capabilities": {
            "graphs": False,
            "fresh_lease_per_run": True,
            "attention": "dense causal fallback",
            "qsa_indexer_consumed": False,
            "qsa_indexer_execution": "absent",
            "mtp": False,
        },
        "component_bindings": dict(program.component_bindings()),
        "kernel_bindings": dict(program.kernel_bindings()),
    }
    print(
        "prepare "
        + json.dumps(
            {
                "seconds": elapsed,
                "memory": record["memory"],
                "memory_per_rank": record["memory_per_rank"],
                "vocabulary": record["public_vocabulary"],
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return program, record


def numeric_summary(logits_array: Any, cuda_event_seconds: float) -> dict[str, Any]:
    logits = np.asarray(logits_array, dtype=np.float32)
    if logits.ndim != 2 or logits.shape[0] != 1:
        raise RunFailure(f"expected one logits row, got shape {logits.shape}")
    if logits.shape[1] not in (248077, 248320):
        raise RunFailure(f"unexpected public vocabulary extent {logits.shape[1]}")
    flat = logits.reshape(-1)
    finite = np.isfinite(flat)
    finite_count = int(np.count_nonzero(finite))
    if finite_count != flat.size:
        raise RunFailure(
            f"logits contain {flat.size - finite_count} non-finite values"
        )
    top_indices = np.argpartition(flat, -5)[-5:]
    top_indices = top_indices[np.argsort(flat[top_indices])[::-1]]
    spread = float(flat.max() - flat.min())
    standard_deviation = float(flat.std())
    if spread <= 0.0 or standard_deviation <= 0.0:
        raise RunFailure("logits are constant or all-zero")
    return {
        "shape": list(logits.shape),
        "finite": finite_count,
        "total": flat.size,
        "spread": spread,
        "std": standard_deviation,
        "top5_ids": top_indices.astype(int).tolist(),
        "top5_values": flat[top_indices].astype(float).tolist(),
        "cuda_event_seconds": cuda_event_seconds,
    }


def execute_once(
    program: Any,
    tokens: list[int],
    *,
    call_index: int,
) -> dict[str, Any]:
    positions = list(range(len(tokens)))
    output_position = len(tokens) - 1
    slot = None
    lease_started = False
    wall_started = 0.0
    try:
        wall_started = time.perf_counter()
        slot = program.reserve()
        lease_started = True
        if slot < 0:
            raise RunFailure("program.reserve() returned no state slot")
        frontiers_before = list(program.frontiers())
        if frontiers_before[slot] != 0:
            raise RunFailure(
                f"reserved slot {slot} does not start at frontier zero: "
                f"{frontiers_before}"
            )
        logits, cuda_event_seconds = program.execute(
            tokens,
            positions,
            slot,
            [output_position],
        )
        wall_seconds = time.perf_counter() - wall_started
        summary = numeric_summary(logits, cuda_event_seconds)
        token_count = len(tokens)
        return {
            "call_index": call_index,
            "slot": slot,
            "lease_cycle": "fresh reserve/execute/release",
            "tokens": token_count,
            "wall_seconds": wall_seconds,
            "wall_scope": "reserve+frontier+execute; release excluded",
            "wall_tokens_per_second": token_count / wall_seconds,
            "cuda_event_scope": "CUDA events around model body; readback and host sync excluded",
            "cuda_event_tokens_per_second": token_count / cuda_event_seconds,
            **summary,
        }
    finally:
        if lease_started:
            program.release(slot)


def check_execute_ready(args: argparse.Namespace) -> dict[str, Any]:
    native_library = Path(_cuda.__file__).resolve()
    ops_library = native_library.parent / "cuda/lib/libshifter_native_ops.so"
    return {
        "binding": str(native_library),
        "binding_mtime": native_library.stat().st_mtime,
        "ops_library": str(ops_library),
        "ops_library_mtime": (
            ops_library.stat().st_mtime if ops_library.exists() else None
        ),
        "device": _cuda.device_capabilities(args.device),
    }


def run_smoke(
    program: Any,
    token_record: dict[str, Any],
    *,
    warmups: int,
    repeats: int,
) -> dict[str, Any]:
    tokens = token_record["tokens"]
    calls = []
    for index in range(warmups + repeats):
        result = execute_once(program, tokens, call_index=index)
        print(
            "run "
            + json.dumps(
                {
                    "call_index": index,
                    "phase": "warmup" if index < warmups else "measurement",
                    "tokens": result["tokens"],
                    "slot": result["slot"],
                    "wall_ms": result["wall_seconds"] * 1000.0,
                    "cuda_event_ms": result["cuda_event_seconds"] * 1000.0,
                    "top5_ids": result["top5_ids"],
                },
                sort_keys=True,
            ),
            flush=True,
        )
        calls.append(result)
    measured = calls[warmups:]
    return {
        "calls": calls,
        "warmups": warmups,
        "repeats": repeats,
        "wall_median_seconds": statistics.median(
            result["wall_seconds"] for result in measured
        ),
        "cuda_event_median_seconds": statistics.median(
            result["cuda_event_seconds"] for result in measured
        ),
        "wall_throughput_tokens_per_second": len(tokens)
        / statistics.median(result["wall_seconds"] for result in measured),
        "cuda_event_throughput_tokens_per_second": len(tokens)
        / statistics.median(result["cuda_event_seconds"] for result in measured),
    }


def write_json(path: Path | None, record: dict[str, Any]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(record, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument(
        "--mode",
        choices=("layout-only", "prepare-only", "execute-smoke"),
        default="prepare-only",
    )
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--context", type=int, default=128)
    parser.add_argument("--chunk", type=int, default=128)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--compute-hash",
        action="store_true",
        help="also hash the complete artifact; this reads all 4.3 GB",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--prompt-file",
        type=Path,
        help="UTF-8 text used as the common prefix for every token count",
    )
    parser.add_argument(
        "--compare-encoder-artifact",
        type=Path,
        help="layout-only: prove projected parent bytes against this source artifact",
    )
    args = parser.parse_args()
    if args.tokens < 1:
        parser.error("--tokens must be positive")
    if args.context < args.tokens:
        parser.error("--context must cover --tokens")
    if args.chunk < 1 or args.chunk < args.tokens:
        parser.error("--chunk must cover --tokens")
    if args.chunk % 128:
        parser.error("--chunk must be a multiple of 128")
    if args.warmups < 0:
        parser.error("--warmups must be nonnegative")
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    return args


def main() -> int:
    args = parse_args()
    artifact = args.artifact.resolve()
    if not artifact.is_file():
        raise RunFailure(f"artifact does not exist: {artifact}")
    if args.compute_hash:
        hashing_started = time.perf_counter()
        artifact_sha256 = file_sha256(artifact)
        hashing_seconds = time.perf_counter() - hashing_started
        print(
            f"artifact_sha256 {artifact_sha256} "
            f"read_seconds={hashing_seconds:.3f}",
            flush=True,
        )
    else:
        artifact_sha256 = None
        hashing_seconds = None

    artifact_record = artifact_check(artifact)
    with Artifact(artifact) as artifact_for_mixer:
        mixer_record = validate_mixer_parents(
            artifact_for_mixer,
            encoder_artifact=args.compare_encoder_artifact,
        )
    if args.prompt_file is None:
        with Artifact(artifact) as artifact_for_prompt:
            prompt_resource = next(
                object_id
                for object_id in artifact_for_prompt.by_id
                if object_id.endswith("tokenizer.json")
            )
            prompt_tokenizer = Tokenizer.from_str(
                artifact_for_prompt.read_object(prompt_resource).decode("utf-8")
            )
        prompt_text = text_for_token_count(prompt_tokenizer, args.tokens)
    else:
        prompt_text = args.prompt_file.read_text(encoding="utf-8")

    token_record = tokenizer_check(artifact, args.tokens, prompt_text)
    record: dict[str, Any] = {
        "schema": 1,
        "scope": SCOPE,
        "scope_exclusions": {
            "qsa_indexer_consumed": False,
            "qsa_sparse_selection": False,
            "mtp": False,
            "cuda_graphs": False,
            "full_qwen4_semantics": False,
            "full_artifact_provenance": False,
        },
        "run_mode": args.mode,
        "artifact": {
            **artifact_record,
            "sha256": artifact_sha256,
            "hash_seconds": hashing_seconds,
        },
        "mixer": mixer_record,
        "tokens": token_record,
        "fresh_state_contract": (
            "One reserve before each execute and release after each execute; "
            "reserve clears the complete state image and resets frontier to zero."
        ),
        "python": sys.version,
        "executable": sys.executable,
    }

    program = None
    if args.mode == "layout-only":
        record["status"] = "layout-only-pass"
        record["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        write_json(args.output, record)
        print(json.dumps(record, ensure_ascii=False, indent=2), flush=True)
        return 0

    environment = check_execute_ready(args)
    if not environment["device"]["compatible"]:
        raise RunFailure(
            f"device {args.device} is incompatible: {environment['device']}"
        )
    record["environment"] = environment
    print(
        "environment "
        + json.dumps(
            {
                "binding": environment["binding"],
                "device": environment["device"],
                "tokenizer_tokens": len(token_record["tokens"]),
            },
            sort_keys=True,
        ),
        flush=True,
    )

    try:
        program, prepare_record = run_prepare(
            args,
            context=args.context,
            chunk=args.chunk,
        )
        record["prepare"] = prepare_record
        if args.mode == "prepare-only":
            record["status"] = "prepare-only-pass"
        else:
            record["smoke"] = run_smoke(
                program,
                token_record,
                warmups=args.warmups,
                repeats=args.repeats,
            )
            record["status"] = "execute-smoke-pass"
    except BaseException as error:
        record["status"] = "failed"
        record["error"] = {
            "type": type(error).__name__,
            "message": str(error),
        }
        raise
    finally:
        if program is not None:
            try:
                program.close()
            except BaseException as close_error:
                record["close_error"] = {
                    "type": type(close_error).__name__,
                    "message": str(close_error),
                }
        record["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        write_json(args.output, record)
    print(json.dumps(record, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
