#!/usr/bin/env python3
"""QT-03: Convert Qwen4-35B-A3B-FP8 (or a synthetic Qwen4 state dict) into a native v3 .shiftr artifact."""

from __future__ import annotations

import argparse
import concurrent.futures as cf
from contextlib import ExitStack
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
from typing import Callable

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[2]
for _p in (
    _ROOT / "components" / "shifter-quant" / "python",
    _ROOT / "components" / "shifter-runtime" / "src",
    _ROOT / "tools" / "quantization",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from shifter.weights.adapters.native_artifact.formats import get_format  # noqa: E402
from shifter.weights.adapters.native_artifact.layouts import (  # noqa: E402
    align_up,
    encoded_size,
    pquant_geometry,
)
from shifter.weights.adapters.native_artifact.schema import (  # noqa: E402
    ResourceSpec,
    TensorSpec,
    plan_objects,
)
from shifter.weights.adapters.native_artifact.writer import ArtifactWriter  # noqa: E402
import artifact_resume as AR  # noqa: E402
import qwen4_expert_artifact as EA  # noqa: E402
from qwen4_projection_layout import (  # noqa: E402
    PROJECTION_LAYOUT_ID,
    attention_parent,
    gdn_control_parent,
    gdn_parent,
)
import shifter_quant.quantization as SQ  # noqa: E402

PQ_LAYOUT = EA.LAYOUT
CONTIG_LAYOUT = "contiguous_le_v1"

ALLOWED_TEXT_CONFIG_KEYS = (
    "architectures",
    "model_type",
    "hidden_size",
    "vocab_size",
    "num_hidden_layers",
    "max_position_embeddings",
    "tie_word_embeddings",
    "rms_norm_eps",
    "layer_types",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "rope_parameters",
    "linear_num_key_heads",
    "linear_key_head_dim",
    "linear_num_value_heads",
    "linear_value_head_dim",
    "linear_conv_kernel_dim",
    "intermediate_size",
    "num_experts",
    "num_experts_per_tok",
    "moe_intermediate_size",
    "shared_expert_intermediate_size",
    "hc_count",
    "hc_lowrank",
    "ple_layer_ids",
    "ple_embed_dim",
    "ple_conv_kernel_size",
    "ngram_size",
    "heads_per_ngram",
    "eos_token_id",
    "ngram_vocab_size_base",
    "make_ngram_vocab_size_divisible_by",
    "split_ngram_parts",
    "indexer_n_heads",
    "indexer_kv_heads",
    "indexer_head_dim",
    "indexer_budget",
    "indexer_compress_ratio",
)


def _bf16_bytes(tensor: torch.Tensor) -> bytes:
    arr = tensor.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
    return arr.view(torch.uint16).numpy().tobytes()


def _f32_bytes(tensor: torch.Tensor) -> bytes:
    arr = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous()
    return arr.numpy().tobytes()


def _torch_tensor_content_digest(tensor: torch.Tensor) -> str:
    values = tensor.detach().to(device="cpu").contiguous()
    h = hashlib.sha256(str(values.dtype).encode() + b"\0")
    h.update(memoryview(values.view(torch.uint8).numpy()))
    return h.hexdigest()


def _qwen4_text_config(raw_config: dict) -> dict:
    tc = dict(raw_config.get("text_config", raw_config))
    out: dict = {}
    for k in ALLOWED_TEXT_CONFIG_KEYS:
        if k in tc and tc[k] is not None:
            out[k] = tc[k]
    if out.get("ple_layer_ids") == []:
        for k in ("ple_layer_ids", "ple_embed_dim", "ple_conv_kernel_size", "ngram_size", "heads_per_ngram"):
            out.pop(k, None)
    out["architectures"] = ["Qwen4MoeForCausalLM"]
    out["model_type"] = "qwen4_moe_text"
    if "rope_parameters" in out:
        rp = dict(out["rope_parameters"])
        out["rope_parameters"] = {
            k: rp[k] for k in ("rope_theta", "partial_rotary_factor", "mrope_section") if k in rp
        }
    return out


class _SafetensorsReader:
    def __init__(self, model_dir: Path) -> None:
        from safetensors import safe_open

        self.model_dir = Path(model_dir)
        index_path = self.model_dir / "model.safetensors.index.json"
        self.weight_map: dict[str, str] = json.loads(index_path.read_text())["weight_map"]
        self._safe_open = safe_open
        self._handles: dict[str, object] = {}
        self._content_digests: dict[str, str] = {}

    def _file(self, filename: str):
        handle = self._handles.get(filename)
        if handle is None:
            if len(self._handles) >= 64:
                self._handles.clear()
            handle = self._safe_open(self.model_dir / filename, framework="pt", device="cpu")
            self._handles[filename] = handle
        return handle

    def get_raw(self, key: str) -> torch.Tensor:
        return self._file(self.weight_map[key]).get_tensor(key)

    def get(self, key: str) -> torch.Tensor:
        tensor = self.get_raw(key)
        if key not in self._content_digests:
            self._content_digests[key] = _torch_tensor_content_digest(tensor)
        return tensor

    def content_digest(self, key: str) -> str:
        digest = self._content_digests.get(key)
        if digest is None:
            digest = _torch_tensor_content_digest(self.get_raw(key))
            self._content_digests[key] = digest
        return digest

    def get_fp32(self, key: str) -> np.ndarray:
        t = self.get(key)
        sk = key.removesuffix(".weight") + ".weight_scale_inv"
        if sk in self.weight_map:
            scale = self.get(sk).to(torch.float32)
            return EA.decode_block_fp8(t, scale, (128, 128))
        return t.to(torch.float32).numpy()


def _validate_device(device: str) -> str:
    """Validate an explicit converter quantization device."""
    if device == "cpu" or device == "cuda" or (device.startswith("cuda:") and device[5:].isdigit()):
        return device
    raise ValueError("device must be cpu, cuda, or cuda:<ordinal>")


def _quantize_matrix_raw(
    weights_f32: np.ndarray,
    codec: str,
    device: str,
    iterations: int = 4,
) -> bytes:
    fmt = EA.CODECS[codec]
    rows, cols = weights_f32.shape
    spec = TensorSpec(id="ex", shape=(rows, cols), format=fmt, layout=PQ_LAYOUT)
    q = SQ.quantize(weights_f32, codec=codec, rotation=False, iterations=iterations, device=device)
    return EA.native_payload(q, spec)


def _quantize_expert_planes(
    weights_f32: np.ndarray,
    codec: str,
    device: str,
    iterations: int = 4,
) -> tuple[bytes, bytes, bytes]:
    fmt = EA.CODECS[codec]
    rows, cols = weights_f32.shape
    raw = _quantize_matrix_raw(weights_f32, codec, device, iterations=iterations)
    g = pquant_geometry(fmt, (rows, cols))
    c = raw[: g["code_bytes"]]
    h = raw[g["high_offset"] : g["high_offset"] + g["high_bytes"]]
    s = raw[g["scale_offset"] : g["scale_offset"] + g["scale_bytes"]]
    return c, h, s


def _assemble_expert_bank(
    expert_pixels: list[tuple[bytes, bytes, bytes]],
    fmt: str,
    panel_shape: tuple[int, int],
) -> tuple[bytes, tuple[bytes, ...]]:
    """Build the plane-major expert bank payload (`[all codes][all highs][all scales]`)."""
    panel_geom = pquant_geometry(fmt, panel_shape)
    rows, cols = panel_shape
    bank_geom = pquant_geometry(fmt, (len(expert_pixels) * rows, cols))
    codes = bytearray()
    highs = bytearray()
    scales = bytearray()
    for code, high, scale in expert_pixels:
        if len(code) != panel_geom["code_bytes"]:
            raise ValueError("expert code plane does not match panel geometry")
        if len(high) != panel_geom["high_bytes"]:
            raise ValueError("expert high plane does not match panel geometry")
        if len(scale) != panel_geom["scale_bytes"]:
            raise ValueError("expert scale plane does not match panel geometry")
        codes.extend(code)
        highs.extend(high)
        scales.extend(scale)
    if (
        len(codes) != bank_geom["code_bytes"]
        or len(highs) != bank_geom["high_bytes"]
        or len(scales) != bank_geom["scale_bytes"]
    ):
        raise ValueError("assembled expert bank plane lengths do not match bank geometry")
    pad_high = bank_geom["high_offset"] - len(codes)
    pad_scale = bank_geom["scale_offset"] - (bank_geom["high_offset"] + len(highs))
    planes: list[bytes] = [bytes(codes)]
    if pad_high:
        planes.append(b"\x00" * pad_high)
    if len(highs):
        planes.append(bytes(highs))
    if pad_scale:
        planes.append(b"\x00" * pad_scale)
    planes.append(bytes(scales))
    payload = b"".join(planes)
    if len(payload) != bank_geom["payload_bytes"]:
        raise ValueError("assembled expert bank payload length does not match bank geometry")
    return payload, tuple(planes)


def _hash_shard_worker(args: tuple[str, str, list[str]]) -> tuple[str, str, dict[str, str]]:
    """Compute shard file SHA256 and content digests for all selected keys in one shard."""
    from safetensors import safe_open

    model_dir_str, shard_name, keys = args
    shard_path = Path(model_dir_str) / shard_name
    shard_sha = AR.file_sha256(shard_path)
    digests: dict[str, str] = {}
    with safe_open(shard_path, framework="pt", device="cpu") as handle:
        for key in keys:
            digests[key] = _torch_tensor_content_digest(handle.get_tensor(key))
    return shard_name, shard_sha, digests


_EXPERT_WORKER_STATE: dict[str, object] = {}


def _init_expert_worker(
    model_dir_str: str,
    device: str,
    expert_gu_codec: str,
    expert_dn_codec: str,
    iterations: int,
    hidden_size: int,
    moe_ir: int,
) -> None:
    """Initialize a persistent GPU worker with safetensors handles and CUDA context."""
    reader = _SafetensorsReader(Path(model_dir_str))
    gu_fmt = EA.CODECS[expert_gu_codec]
    dn_fmt = EA.CODECS[expert_dn_codec]
    # Warm CUDA quantization context once per worker.
    SQ.quantize(
        np.zeros((64, 512), dtype=np.float32),
        codec=expert_gu_codec,
        rotation=False,
        iterations=iterations,
        device=device,
    )
    _EXPERT_WORKER_STATE.clear()
    _EXPERT_WORKER_STATE.update(
        {
            "reader": reader,
            "device": device,
            "gu_codec": expert_gu_codec,
            "dn_codec": expert_dn_codec,
            "gu_geom": pquant_geometry(gu_fmt, (2 * moe_ir, hidden_size)),
            "dn_geom": pquant_geometry(dn_fmt, (hidden_size, moe_ir)),
            "gu_spec": TensorSpec(id="ex", shape=(2 * moe_ir, hidden_size), format=gu_fmt, layout=PQ_LAYOUT),
            "dn_spec": TensorSpec(id="ex", shape=(hidden_size, moe_ir), format=dn_fmt, layout=PQ_LAYOUT),
            "iterations": iterations,
        }
    )


def _decode_raw_fp32(reader: _SafetensorsReader, key: str) -> np.ndarray:
    t = reader.get_raw(key)
    sk = key.removesuffix(".weight") + ".weight_scale_inv"
    if sk in reader.weight_map:
        scale = reader.get_raw(sk).to(torch.float32)
        return EA.decode_block_fp8(t, scale, (128, 128))
    return t.to(torch.float32).numpy()


def _quantize_split_with_spec(
    weights_f32: np.ndarray,
    codec: str,
    device: str,
    iterations: int,
    spec: TensorSpec,
    g: dict[str, int],
) -> tuple[bytes, bytes, bytes]:
    q = SQ.quantize(weights_f32, codec=codec, rotation=False, iterations=iterations, device=device)
    raw = EA.native_payload(q, spec)
    c = raw[: g["code_bytes"]]
    h = raw[g["high_offset"] : g["high_offset"] + g["high_bytes"]]
    s = raw[g["scale_offset"] : g["scale_offset"] + g["scale_bytes"]]
    return c, h, s


def _quantize_expert_chunk(
    args: tuple[int | str, list[int]],
) -> list[tuple[int, tuple[bytes, bytes, bytes], tuple[bytes, bytes, bytes]]]:
    """Read, dequantize FP8, GPU-quantize, and pack a chunk of experts for one layer."""
    layer_key, expert_indices = args
    st = _EXPERT_WORKER_STATE
    reader: _SafetensorsReader = st["reader"]  # type: ignore[assignment]
    device: str = st["device"]  # type: ignore[assignment]
    gu_codec: str = st["gu_codec"]  # type: ignore[assignment]
    dn_codec: str = st["dn_codec"]  # type: ignore[assignment]
    gu_geom: dict[str, int] = st["gu_geom"]  # type: ignore[assignment]
    dn_geom: dict[str, int] = st["dn_geom"]  # type: ignore[assignment]
    gu_spec: TensorSpec = st["gu_spec"]  # type: ignore[assignment]
    dn_spec: TensorSpec = st["dn_spec"]  # type: ignore[assignment]
    iterations: int = st["iterations"]  # type: ignore[assignment]
    results: list[tuple[int, tuple[bytes, bytes, bytes], tuple[bytes, bytes, bytes]]] = []
    hp = "mtp.layers.0" if layer_key == "mtp" else f"model.language_model.layers.{layer_key}"
    for e in expert_indices:
        prefix = f"{hp}.mlp.experts.{e}"
        gate = _decode_raw_fp32(reader, f"{prefix}.gate_proj.weight")
        up = _decode_raw_fp32(reader, f"{prefix}.up_proj.weight")
        down = _decode_raw_fp32(reader, f"{prefix}.down_proj.weight")
        gu = np.concatenate([gate, up], axis=0)
        gu_planes = _quantize_split_with_spec(gu, gu_codec, device, iterations, gu_spec, gu_geom)
        dn_planes = _quantize_split_with_spec(down, dn_codec, device, iterations, dn_spec, dn_geom)
        results.append((e, gu_planes, dn_planes))
    return results


def _source_fingerprint(
    model_dir: Path,
    source_tensor_digests: dict[str, str],
    *,
    config_digest: str,
    frontend_digests: dict[str, str],
    expert_gu_codec: str,
    expert_dn_codec: str,
    iterations: int,
    device: str,
    max_layers: int | None,
    include_mtp: bool = False,
    shard_digests: dict[str, str] | None = None,
) -> dict:
    if shard_digests is None:
        shard_digests = {
            name: AR.file_sha256(model_dir / name)
            for name in sorted(
                set(json.loads(
                    (model_dir / "model.safetensors.index.json").read_text()
                )["weight_map"].values())
            )
        }
    else:
        shard_digests = dict(sorted(shard_digests.items()))
    return {
        "source": "qwen4_convert/v1",
        "config_sha256": config_digest,
        "index_sha256": AR.file_sha256(model_dir / "model.safetensors.index.json"),
        "shards": shard_digests,
        "frontend": frontend_digests,
        "tensors": dict(sorted(source_tensor_digests.items())),
        "expert_gu_codec": expert_gu_codec,
        "expert_dn_codec": expert_dn_codec,
        "iterations": iterations,
        "device": device,
        "layout": PQ_LAYOUT,
        "direct_layout": CONTIG_LAYOUT,
        "max_layers": max_layers,
        "include_mtp": include_mtp,
    }


def _load_frontend_resources(model_dir: Path) -> dict[str, bytes]:
    compat = model_dir / "tokenizer-compat"
    src_tok = compat if compat.is_dir() else model_dir
    files = {
        "tokenizer.json": src_tok / "tokenizer.json",
        "tokenizer_config.json": src_tok / "tokenizer_config.json",
        "chat_template.jinja": src_tok / "chat_template.jinja",
        "generation_config.json": model_dir / "generation_config.json",
    }
    return {name: path.read_bytes() for name, path in files.items()}


def _nearest_existing_path(path: Path) -> Path:
    path = path.resolve()
    while not path.exists():
        if path.parent == path:
            raise FileNotFoundError(f"no existing ancestor for {path}")
        path = path.parent
    return path


def _available_bytes(path: Path) -> int:
    status = os.statvfs(_nearest_existing_path(path))
    return status.f_bavail * status.f_frsize


def _same_filesystem(first: Path, second: Path) -> bool:
    return (
        _nearest_existing_path(first).stat().st_dev
        == _nearest_existing_path(second).stat().st_dev
    )


def _check_temporary_disk(
    *,
    output_free: int,
    staging_free: int,
    same_filesystem: bool,
    remaining_staging: int,
    writer_required: int,
) -> None:
    """Admit the two temporary copies according to their backing stores."""
    if same_filesystem:
        required = remaining_staging + writer_required
        if output_free < required or staging_free < required:
            raise AR.ResumeError(
                "insufficient temporary disk on the shared filesystem: "
                f"need {required:,} bytes, output has {output_free:,}, "
                f"staging has {staging_free:,}"
            )
        return
    if output_free < writer_required:
        raise AR.ResumeError(
            "insufficient output filesystem space: "
            f"need {writer_required:,} bytes, have {output_free:,}; "
            "staging is on a separate filesystem"
        )
    if staging_free < remaining_staging:
        raise AR.ResumeError(
            "insufficient staging filesystem space: "
            f"need {remaining_staging:,} bytes, have {staging_free:,}; "
            "output is on a separate filesystem"
        )


def write_qwen4_artifact(
    output_path: str | Path,
    raw_config: dict,
    get_tensor: Callable[[str], torch.Tensor],
    get_expert_fp32: Callable[[int | str, int], tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None,
    *,
    frontend_resources: dict[str, bytes],
    ple_source_dir: str | None = None,
    ple_host_table_bytes: bytes | None = None,
    expert_gu_codec: str = "sq4-g8-a1s1-v1",
    expert_dn_codec: str = "sq5-g8-a1s1-v1",
    iterations: int = 4,
    workers: int = 1,
    progress_cb: Callable[[str], None] | None = None,
    device: str = "cpu",
    resume: bool = True,
    staging_dir: str | Path | None = None,
    fingerprint: dict | None = None,
    max_file_bytes: int | None = None,
    interrupt_after_objects: int | None = None,
    interrupt_after_expert_banks: int | None = None,
    expert_model_dir: Path | None = None,
    quant_devices: tuple[str, ...] = (),
    cuda_workers: int = 1,
    include_mtp: bool = False,
) -> Path:
    _validate_device(device)
    if type(workers) is not int or workers != 1:
        raise ValueError("qwen4_convert conversion currently requires workers=1")
    text_cfg = _qwen4_text_config(raw_config)
    h = int(text_cfg["hidden_size"])
    vocab = int(text_cfg["vocab_size"])
    layers = int(text_cfg["num_hidden_layers"])
    hc = text_cfg["hc_count"]
    hc_wide = hc * h
    hc_rank = text_cfg["hc_lowrank"]
    n_experts = int(text_cfg["num_experts"])
    moe_ir = int(text_cfg["moe_intermediate_size"])
    shared_ir = int(text_cfg["shared_expert_intermediate_size"])
    ple_layers_1b = set(text_cfg.get("ple_layer_ids", []))
    layer_types = text_cfg["layer_types"]

    gu_fmt = EA.CODECS[expert_gu_codec]
    dn_fmt = EA.CODECS[expert_dn_codec]

    shared_fmt = EA.CODECS["int8-channel-v1"]
    shared_dev = device

    specs: list[TensorSpec | ResourceSpec] = []
    bindings: dict[str, dict] = {}
    uses: list[dict] = []
    direct_tensors: list[tuple[str, Callable[[], bytes]]] = []
    source_tensor_digests: dict[str, str] = {}
    resources_map: dict[str, str] = {}

    def add_tensor_obj(
        obj_id: str, shape: tuple[int, ...], fmt: str = "bf16", layout: str = CONTIG_LAYOUT
    ) -> None:
        specs.append(TensorSpec(id=obj_id, shape=shape, format=fmt, layout=layout))

    def bind_whole(param: str, obj_id: str, shape: tuple[int, ...]) -> None:
        del shape
        bindings[param] = {"object": obj_id}

    def bind_slice(param: str, obj_id: str, begin: int, end: int) -> None:
        bindings[param] = {"parts": [{"object": obj_id, "range": [begin, end]}]}

    def add_use(param: str, inp: str, policy: str = "A16Only") -> None:
        uses.append({"parameter": param, "input": inp, "activation_policy": policy, "auxiliaries": {}})

    # Frontend resources
    for role, payload in frontend_resources.items():
        oid = f"text.resource.{role}"
        specs.append(ResourceSpec(id=oid, bytes=len(payload)))
        resources_map[role] = oid
        direct_tensors.append((oid, lambda payload=payload: payload))

    if ple_host_table_bytes is not None:
        oid = "text.resource.ple_host_table"
        specs.append(ResourceSpec(id=oid, bytes=len(ple_host_table_bytes)))
        resources_map["ple_host_table"] = oid
        direct_tensors.append((oid, lambda payload=ple_host_table_bytes: payload))

    # Global tensors
    def tensor_payload(
        *keys: str,
        transform: Callable[[tuple[torch.Tensor, ...]], torch.Tensor] | None = None,
        fp32: bool = False,
    ) -> Callable[[], bytes]:
        def load() -> bytes:
            tensors = tuple(get_tensor(key) for key in keys)
            for key, tensor in zip(keys, tensors):
                source_tensor_digests[key] = _torch_tensor_content_digest(tensor)
            values = transform(tensors) if transform is not None else tensors[0]
            return _f32_bytes(values) if fp32 else _bf16_bytes(values)
        return load

    def checkpoint_payload(
        key: str,
        transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> Callable[[], bytes]:
        def load() -> bytes:
            tensor = get_tensor(key)
            source_tensor_digests[key] = _torch_tensor_content_digest(tensor)
            return _bf16_bytes(transform(tensor) if transform is not None else tensor)
        return load

    add_tensor_obj("text.token_embedding", (vocab, h))
    bind_whole("text/token_embedding", "text.token_embedding", (vocab, h))
    direct_tensors.append(
        (
            "text.token_embedding",
            tensor_payload("model.language_model.embed_tokens.weight"),
        )
    )

    add_tensor_obj("text.output_head", (vocab, h))
    bind_whole("text/output_head", "text.output_head", (vocab, h))
    add_use("text/output_head", "text/final_hidden", "A16Only")
    if include_mtp:
        add_use("text/output_head", "mtp/final_hidden", "A16Only")
    direct_tensors.append(("text.output_head", tensor_payload("lm_head.weight")))

    def _emit_hyper_connection(lp: str, op: str, hp: str, *, injection: bool) -> None:
        items = [
            ("hc_norm", (hc_wide,)),
            ("input_mix_weight_down", (hc_rank, hc_wide)),
            ("input_mix_weight_up", (hc_wide, hc_rank)),
        ]
        if injection:
            items.append(("block_inject_weight", (hc, hc_wide)))
        for suffix, shape in items:
            param = f"{lp}hyper_connection/{suffix}"
            oid = f"{op}{suffix}"
            add_tensor_obj(oid, shape)
            bind_whole(param, oid, shape)
            direct_tensors.append((oid, tensor_payload(f"{hp}{suffix}.weight")))
        add_use(f"{lp}hyper_connection/input_mix_weight_down", f"{lp}hyper_connection/block_output", "A16Only")
        add_use(f"{lp}hyper_connection/input_mix_weight_up", f"{lp}hyper_connection/mixed", "A16Only")

    def _emit_full_attention(component: str, layer_idx: int, lp: str, op: str, hp: str) -> None:
        nh = int(text_cfg["num_attention_heads"])
        nkv = int(text_cfg["num_key_value_heads"])
        hd = int(text_cfg["head_dim"])
        q_w = nh * hd
        kv_w = nkv * hd

        parent = attention_parent(
            layer_idx,
            query_width=q_w,
            key_value_width=kv_w,
            hidden_size=h,
            component=component,
        )
        add_tensor_obj(parent.object_id, parent.shape)
        for role in parent.roles:
            param = parent.parameter(layer_idx, role)
            bind_slice(param, parent.object_id, *parent.ranges[parent.roles.index(role)])
            add_use(param, f"{lp}mixer_input", "A16Only")

        def attention_qkv(
            q_key: str = f"{hp}self_attn.q_proj.weight",
            k_key: str = f"{hp}self_attn.k_proj.weight",
            v_key: str = f"{hp}self_attn.v_proj.weight",
            query_width: int = q_w,
            head_dim: int = hd,
        ) -> bytes:
            q_proj = get_tensor(q_key)
            key_proj = get_tensor(k_key)
            value_proj = get_tensor(v_key)
            for key, tensor in ((q_key, q_proj), (k_key, key_proj), (v_key, value_proj)):
                source_tensor_digests[key] = _torch_tensor_content_digest(tensor)
            row_order = np.arange(2 * query_width).reshape(-1, 2, head_dim)
            q_rows = torch.from_numpy(row_order[:, 0, :].ravel())
            gate_rows = torch.from_numpy(row_order[:, 1, :].ravel())
            return _bf16_bytes(torch.cat((q_proj[q_rows], key_proj, q_proj[gate_rows], value_proj), dim=0))

        direct_tensors.append((parent.object_id, attention_qkv))

        output_id = f"{op}attn.output"
        output_param = f"{lp}attention/output"
        add_tensor_obj(output_id, (h, q_w))
        bind_whole(output_param, output_id, (h, q_w))
        add_use(output_param, f"{lp}attention/gated_output", "A16Only")
        direct_tensors.append((output_id, checkpoint_payload(f"{hp}self_attn.o_proj.weight")))

        for pname, hname in (("query_norm", "q_norm.weight"), ("key_norm", "k_norm.weight")):
            oid = f"{op}attn.{pname}"
            add_tensor_obj(oid, (hd,))
            bind_whole(f"{lp}attention/{pname}", oid, (hd,))
            direct_tensors.append((oid, tensor_payload(f"{hp}self_attn.{hname}")))

        indexer_rows = (int(text_cfg["indexer_n_heads"]) + int(text_cfg["indexer_kv_heads"])) * int(
            text_cfg["indexer_head_dim"]
        )
        for name, key_suffix, shape in (
            ("index_qk_proj", "indexer.index_qk_proj.weight", (indexer_rows, h)),
            ("q_layernorm", "indexer.q_layernorm.weight", (int(text_cfg["indexer_head_dim"]),)),
            ("k_layernorm", "indexer.k_layernorm.weight", (int(text_cfg["indexer_head_dim"]),)),
        ):
            param = f"{lp}attention/indexer/{name}"
            oid = f"{op}attn.indexer.{name}"
            add_tensor_obj(oid, shape)
            bind_whole(param, oid, shape)
            direct_tensors.append((oid, tensor_payload(f"{hp}self_attn.{key_suffix}")))
        add_use(f"{lp}attention/indexer/index_qk_proj", f"{lp}mixer_input", "A16Only")

    # Top-level hyper_connection_mixer
    _emit_hyper_connection("text/", "text.hyper_connection.", "model.language_model.hyper_connection_mixer.", injection=False)

    # Per-layer metadata + non-expert tensors
    expert_objs: list[tuple[int | str, str, str, tuple[int, int], tuple[int, int]]] = []

    def _emit_moe(lp: str, op: str, hp: str, bank_key: int | str) -> None:
        ctrl_oid = f"{op}moe.control"
        ctrl_shape = (n_experts + 1, h)
        add_tensor_obj(ctrl_oid, ctrl_shape)
        bind_slice(f"{lp}moe/router", ctrl_oid, 0, n_experts * h)
        bind_slice(f"{lp}moe/shared_score", ctrl_oid, n_experts * h, (n_experts + 1) * h)
        add_use(f"{lp}moe/router", f"{lp}ffn_input", "A16Only")
        add_use(f"{lp}moe/shared_score", f"{lp}ffn_input", "A16Only")
        direct_tensors.append(
            (
                ctrl_oid,
                tensor_payload(
                    f"{hp}mlp.gate.weight",
                    f"{hp}mlp.shared_expert_gate.weight",
                    transform=lambda values: torch.cat(values, dim=0),
                ),
            )
        )

        sgu_oid = f"{op}moe.shared.gate_up"
        sgu_shape = (2 * shared_ir, h)
        add_tensor_obj(sgu_oid, sgu_shape, fmt=shared_fmt, layout=PQ_LAYOUT)
        bind_slice(f"{lp}moe/shared/gate", sgu_oid, 0, shared_ir * h)
        bind_slice(f"{lp}moe/shared/up", sgu_oid, shared_ir * h, 2 * shared_ir * h)
        add_use(f"{lp}moe/shared/gate", f"{lp}ffn_input", "AllowA8")
        add_use(f"{lp}moe/shared/up", f"{lp}ffn_input", "AllowA8")

        def shared_gate_up(
            gate_key: str = f"{hp}mlp.shared_expert.gate_proj.weight",
            up_key: str = f"{hp}mlp.shared_expert.up_proj.weight",
        ) -> bytes:
            gate = get_tensor(gate_key)
            up = get_tensor(up_key)
            source_tensor_digests[gate_key] = _torch_tensor_content_digest(gate)
            source_tensor_digests[up_key] = _torch_tensor_content_digest(up)
            return _quantize_matrix_raw(
                torch.cat([gate, up], dim=0).to(torch.float32).numpy(),
                "int8-channel-v1",
                device,
                iterations=iterations,
            )

        direct_tensors.append((sgu_oid, shared_gate_up))

        sdn_oid = f"{op}moe.shared.down"
        add_tensor_obj(sdn_oid, (h, shared_ir), fmt=shared_fmt, layout=PQ_LAYOUT)
        bind_whole(f"{lp}moe/shared/down", sdn_oid, (h, shared_ir))
        add_use(f"{lp}moe/shared/down", f"{lp}moe/shared/product", "AllowA8")

        def shared_down(key: str = f"{hp}mlp.shared_expert.down_proj.weight") -> bytes:
            tensor = get_tensor(key)
            source_tensor_digests[key] = _torch_tensor_content_digest(tensor)
            return _quantize_matrix_raw(
                tensor.to(torch.float32).numpy(),
                "int8-channel-v1",
                device,
                iterations=iterations,
            )

        direct_tensors.append((sdn_oid, shared_down))

        gu_oid = f"{op}moe.experts.gate_up"
        dn_oid = f"{op}moe.experts.down"
        add_tensor_obj(gu_oid, (n_experts * 2 * moe_ir, h), fmt=gu_fmt, layout=PQ_LAYOUT)
        add_tensor_obj(dn_oid, (n_experts * h, moe_ir), fmt=dn_fmt, layout=PQ_LAYOUT)
        expert_objs.append((bank_key, gu_oid, dn_oid, (2 * moe_ir, h), (h, moe_ir)))
        for e in range(n_experts):
            ep = f"{lp}moe/experts/{e}/"
            g_b = (e * 2 * moe_ir) * h
            u_b = (e * 2 * moe_ir + moe_ir) * h
            d_b = (e * h) * moe_ir
            bind_slice(ep + "gate", gu_oid, g_b, u_b)
            bind_slice(ep + "up", gu_oid, u_b, (e * 2 * moe_ir + 2 * moe_ir) * h)
            bind_slice(ep + "down", dn_oid, d_b, (e + 1) * h * moe_ir)
            add_use(ep + "gate", f"{lp}ffn_input", "AllowA8")
            add_use(ep + "up", f"{lp}ffn_input", "AllowA8")
            add_use(ep + "down", ep + "product", "AllowA8")

    for l in range(layers):
        lp = f"text/layers/{l}/"
        hp = f"model.language_model.layers.{l}."
        op = f"text.layers.{l}."

        # Hyper-connections
        _emit_hyper_connection(f"{lp}attn_", f"{op}attn_hc.", f"{hp}attn_hyper_connection.", injection=True)
        _emit_hyper_connection(f"{lp}mlp_", f"{op}mlp_hc.", f"{hp}mlp_hyper_connection.", injection=True)

        # PLE (weights + projections/conv, CPU embedding stays external or in resource)
        if (l + 1) in ple_layers_1b:
            ple_edim = int(text_cfg["ple_embed_dim"])
            ple_conv_k = int(text_cfg["ple_conv_kernel_size"])
            for suffix, key_suffix, shape in (
                ("key_proj", "key_proj.weight", (hc_wide, ple_edim)),
                ("value_proj", "value_proj.weight", (h, ple_edim)),
                ("norm_key", "norm_key.weight", (hc_wide,)),
                ("norm_query", "norm_query.weight", (hc_wide,)),
                ("norm_conv", "norm_conv.weight", (hc_wide,)),
            ):
                param = f"{lp}ple/{suffix}"
                oid = f"{op}ple.{suffix}"
                add_tensor_obj(oid, shape)
                bind_whole(param, oid, shape)
                direct_tensors.append((oid, tensor_payload(f"{hp}ple.{key_suffix}")))
            add_use(f"{lp}ple/key_proj", f"{lp}ple/embeddings", "A16Only")
            add_use(f"{lp}ple/value_proj", f"{lp}ple/embeddings", "A16Only")

            # Transpose conv1d [hc_wide, 1, conv_k] -> [conv_k, hc_wide]
            add_tensor_obj(f"{op}ple.conv1d", (ple_conv_k, hc_wide))
            bind_whole(f"{lp}ple/conv1d", f"{op}ple.conv1d", (ple_conv_k, hc_wide))
            direct_tensors.append(
                (
                    f"{op}ple.conv1d",
                    tensor_payload(
                        f"{hp}ple.conv1d.weight",
                        transform=lambda values: values[0].squeeze(1)
                        .transpose(0, 1)
                        .contiguous(),
                    ),
                )
            )

        # Mixer
        if layer_types[l] == "full_attention":
            _emit_full_attention("text", l, lp, op, hp)
        else:
            nk = int(text_cfg["linear_num_key_heads"])
            nv = int(text_cfg["linear_num_value_heads"])
            dk = int(text_cfg["linear_key_head_dim"])
            dv = int(text_cfg["linear_value_head_dim"])
            kw = nk * dk
            vw = nv * dv
            conv_k = int(text_cfg["linear_conv_kernel_dim"])
            conv_ch = 2 * kw + vw

            parent = gdn_parent(
                l,
                key_width=kw,
                value_width=vw,
                hidden_size=h,
            )
            add_tensor_obj(parent.object_id, parent.shape)
            for role in parent.roles:
                param = parent.parameter(l, role)
                bind_slice(param, parent.object_id, *parent.ranges[
                    parent.roles.index(role)
                ])
                add_use(param, f"{lp}mixer_input", "A16Only")

            def gdn_qkvz(
                qkv_key: str = f"{hp}linear_attn.in_proj_qkv.weight",
                z_key: str = f"{hp}linear_attn.in_proj_z.weight",
            ) -> bytes:
                qkv = get_tensor(qkv_key)
                z = get_tensor(z_key)
                source_tensor_digests[qkv_key] = _torch_tensor_content_digest(qkv)
                source_tensor_digests[z_key] = _torch_tensor_content_digest(z)
                return _bf16_bytes(torch.cat((qkv, z), dim=0))

            direct_tensors.append((parent.object_id, gdn_qkvz))

            control_parent = gdn_control_parent(
                l,
                control_width=nv,
                hidden_size=h,
            )
            add_tensor_obj(control_parent.object_id, control_parent.shape)
            for role in control_parent.roles:
                param = control_parent.parameter(l, role)
                bind_slice(
                    param,
                    control_parent.object_id,
                    *control_parent.ranges[control_parent.roles.index(role)],
                )
                add_use(param, f"{lp}mixer_input", "A16Only")

            def gdn_control(
                a_key: str = f"{hp}linear_attn.in_proj_a.weight",
                b_key: str = f"{hp}linear_attn.in_proj_b.weight",
            ) -> bytes:
                a_projection = get_tensor(a_key)
                b_projection = get_tensor(b_key)
                source_tensor_digests[a_key] = _torch_tensor_content_digest(
                    a_projection
                )
                source_tensor_digests[b_key] = _torch_tensor_content_digest(
                    b_projection
                )
                return _bf16_bytes(
                    torch.cat((a_projection, b_projection), dim=0)
                )

            direct_tensors.append(
                (control_parent.object_id, gdn_control)
            )

            for name, key, shape, inp in (
                (
                    "output",
                    f"{hp}linear_attn.out_proj.weight",
                    (h, vw),
                    f"{lp}gdn/gated_output",
                ),
            ):
                oid = f"{op}gdn.{name}"
                param = f"{lp}gdn/{name}"
                add_tensor_obj(oid, shape)
                bind_whole(param, oid, shape)
                add_use(param, inp, "A16Only")
                direct_tensors.append(
                    (
                        oid,
                        tensor_payload(key),
                    )
                )

            for name, key_suffix in (("a_log", "A_log"), ("dt_bias", "dt_bias")):
                oid = f"{op}gdn.{name}"
                add_tensor_obj(oid, (nv,), fmt="fp32")
                bind_whole(f"{lp}gdn/{name}", oid, (nv,))
                direct_tensors.append(
                    (
                        oid,
                        tensor_payload(f"{hp}linear_attn.{key_suffix}", fp32=True),
                    )
                )

            add_tensor_obj(f"{op}gdn.convolution", (conv_k, conv_ch))
            bind_whole(f"{lp}gdn/convolution", f"{op}gdn.convolution", (conv_k, conv_ch))
            direct_tensors.append(
                (
                    f"{op}gdn.convolution",
                    tensor_payload(
                        f"{hp}linear_attn.conv1d.weight",
                        transform=lambda values: values[0].squeeze(1)
                        .transpose(0, 1)
                        .contiguous(),
                    ),
                )
            )

            add_tensor_obj(f"{op}gdn.norm", (dv,))
            bind_whole(f"{lp}gdn/norm", f"{op}gdn.norm", (dv,))
            direct_tensors.append(
                (
                    f"{op}gdn.norm",
                    tensor_payload(f"{hp}linear_attn.norm.weight"),
                )
            )

        # MoE router + shared expert + routed experts
        _emit_moe(lp, op, hp, l)

    if include_mtp:
        for param, oid, key, shape, inp in (
            ("mtp/embedding_norm", "mtp.embedding_norm", "mtp.pre_fc_norm_embedding.weight", (h,), None),
            ("mtp/hidden_norm", "mtp.hidden_norm", "mtp.pre_fc_norm_hidden.weight", (hc_wide,), None),
            ("mtp/e_proj", "mtp.e_proj", "mtp.fc_embedding.weight", (h, h), "mtp/normalized_embedding"),
            ("mtp/h_proj", "mtp.h_proj", "mtp.fc_hidden.weight", (h, h), "mtp/normalized_hidden"),
        ):
            add_tensor_obj(oid, shape)
            bind_whole(param, oid, shape)
            direct_tensors.append((oid, tensor_payload(key)))
            if inp is not None:
                add_use(param, inp, "A16Only")
        _emit_hyper_connection("mtp/", "mtp.hyper_connection.", "mtp.hyper_connection_mixer.", injection=False)
        _emit_hyper_connection("mtp/layers/0/attn_", "mtp.layers.0.attn_hc.", "mtp.layers.0.attn_hyper_connection.", injection=True)
        _emit_hyper_connection("mtp/layers/0/mlp_", "mtp.layers.0.mlp_hc.", "mtp.layers.0.mlp_hyper_connection.", injection=True)
        _emit_full_attention("mtp", 0, "mtp/layers/0/", "mtp.layers.0.", "mtp.layers.0.")
        _emit_moe("mtp/layers/0/", "mtp.layers.0.", "mtp.layers.0.", "mtp")

    components = {
        "text": {
            "target": "text",
            "config": text_cfg,
            "resources": resources_map,
        }
    }
    if include_mtp:
        components["mtp"] = {
            "target": "text",
            "config": {"architectures": ["Qwen4MoeMTP"], "num_hidden_layers": 1},
            "resources": {},
        }
    metadata: dict = {
        "architecture": "qwen4_moe",
        "artifact_format": "shifter",
        "projection_layout": PROJECTION_LAYOUT_ID,
        "expert_gate_up_format": gu_fmt,
        "expert_down_format": dn_fmt,
    }
    if ple_source_dir is not None:
        metadata["ple_source_dir"] = ple_source_dir

    if fingerprint is None:
        raise ValueError("conversion resume requires a source fingerprint")
    planned_by_id = {obj.id: obj.bytes for obj in plan_objects(specs)}
    existing_journal = AR.load_journal(output_path)
    if fingerprint is not None:
        if existing_journal.fingerprint and existing_journal.fingerprint != fingerprint:
            raise AR.ResumeError(
                "source/content/config/frontend/codec/layout/device settings changed; "
                "existing staging was preserved. Use a fresh output or explicit "
                "new --staging-dir"
            )
        if not existing_journal.fingerprint and existing_journal.objects:
            raise AR.ResumeError(
                "legacy journal has completed objects but no source fingerprint; "
                "refusing to reuse them with a different source"
            )
    if staging_dir is not None:
        staging_root = Path(staging_dir) / (Path(output_path).name + ".staging.d")
    else:
        staging_root = (
            Path(existing_journal.staging)
            if existing_journal.staging
            else AR.objects_staging_path(output_path)
        )
    if (
        existing_journal.objects
        and existing_journal.staging
        and Path(existing_journal.staging).resolve() != Path(staging_root).resolve()
    ):
        raise AR.ResumeError(
            "completed progress belongs to an existing staging directory; "
            "refusing to switch --staging-dir while a journal has completed objects"
        )
    Path(staging_root).mkdir(parents=True, exist_ok=True)
    marker = Path(staging_root) / "target"
    if marker.exists() and marker.read_text() != str(output_path):
        raise AR.ResumeError(
            f"staging {staging_root} belongs to another artifact; refusing to reuse it"
        )
    marker.write_text(str(output_path))
    journal = AR.begin_resume(output_path, planned_by_id, fingerprint=fingerprint)
    journal.staging = str(staging_root)
    AR.save_journal(journal)

    planned_payload = sum(planned_by_id.values())
    writer_required = planned_payload + 2 * 1024 * 1024
    existing_staging = AR.object_staging_bytes(output_path)
    remaining_staging = max(0, planned_payload - existing_staging)
    output_free = _available_bytes(Path(output_path).parent)
    staging_free = _available_bytes(Path(journal.staging))
    same_filesystem = _same_filesystem(Path(output_path).parent, Path(journal.staging))
    _check_temporary_disk(
        output_free=output_free,
        staging_free=staging_free,
        same_filesystem=same_filesystem,
        remaining_staging=remaining_staging,
        writer_required=writer_required,
    )

    writer = ArtifactWriter(
        output_path,
        specs,
        components=components,
        bindings=bindings,
        uses=uses,
        metadata=metadata,
        **({"max_file_bytes": max_file_bytes} if max_file_bytes is not None else {}),
    )
    written_objects = 0
    try:
        def stop_check(object_id: str) -> None:
            nonlocal written_objects
            written_objects += 1
            if (
                interrupt_after_objects is not None
                and written_objects == interrupt_after_objects
            ):
                raise RuntimeError(
                    f"synthetic conversion interruption after {written_objects} "
                    f"writes, last {object_id}"
                )

        for oid, payload_fn in direct_tensors:
            payload = AR.read_staged_object(journal, oid)
            if payload is None:
                payload = payload_fn()
                AR.persist_object(journal, oid, planned_by_id[oid], payload)
            writer.write_object(oid, payload)
            stop_check(oid)

        assert get_expert_fp32 is not None
        active_devices = tuple(_validate_device(d) for d in quant_devices) if quant_devices else (device,)
        use_expert_pool = (
            expert_model_dir is not None
            and any(d != "cpu" for d in active_devices)
            and (cuda_workers > 1 or len(active_devices) > 1)
        )
        if use_expert_pool and any(d == "cpu" for d in active_devices):
            raise ValueError("quant_devices cannot mix cpu with cuda")
        effective_cuda_workers = max(1, cuda_workers) if use_expert_pool else 1
        with ExitStack() as pool_stack:
            expert_pools: list[cf.ProcessPoolExecutor] = []
            if use_expert_pool:
                ctx = mp.get_context("spawn")
                worker_devs = [
                    active_devices[i % len(active_devices)]
                    for i in range(effective_cuda_workers)
                ]
                expert_pools = [
                    pool_stack.enter_context(
                        cf.ProcessPoolExecutor(
                            max_workers=1,
                            mp_context=ctx,
                            initializer=_init_expert_worker,
                            initargs=(
                                str(expert_model_dir),
                                w_dev,
                                expert_gu_codec,
                                expert_dn_codec,
                                iterations,
                                h,
                                moe_ir,
                            ),
                        )
                    )
                    for w_dev in worker_devs
                ]
            for l, gu_oid, dn_oid, _, _ in expert_objs:
                staged_gu = AR.read_staged_planes(journal, gu_oid)
                staged_dn = AR.read_staged_planes(journal, dn_oid)
                if staged_gu is None or staged_dn is None:
                    if expert_pools:
                        n_pools = len(expert_pools)
                        futs = [
                            expert_pools[w].submit(
                                _quantize_expert_chunk,
                                (l, list(range(w, n_experts, n_pools))),
                            )
                            for w in range(n_pools)
                            if w < n_experts
                        ]
                        gu_panels = [None] * n_experts  # type: ignore[list-item]
                        dn_panels = [None] * n_experts  # type: ignore[list-item]
                        for fut in cf.as_completed(futs):
                            for e, gu_p, dn_p in fut.result():
                                gu_panels[e] = gu_p
                                dn_panels[e] = dn_p
                    else:
                        gu_panels = []
                        dn_panels = []
                        for e in range(n_experts):
                            gate, up, down = get_expert_fp32(l, e)
                            gu = np.concatenate([gate, up], axis=0)
                            c, high, scales = _quantize_expert_planes(
                                gu,
                                expert_gu_codec,
                                device,
                                iterations=iterations,
                            )
                            gu_panels.append((c, high, scales))
                            c, high, scales = _quantize_expert_planes(
                                down,
                                expert_dn_codec,
                                device,
                                iterations=iterations,
                            )
                            dn_panels.append((c, high, scales))
                    if staged_gu is None:
                        gu_payload, gu_panels = _assemble_expert_bank(
                            gu_panels, gu_fmt, (2 * moe_ir, h)
                        )
                        AR.persist_planes(
                            journal, gu_oid, planned_by_id[gu_oid], gu_panels
                        )
                    else:
                        gu_payload = b"".join(staged_gu)
                    if staged_dn is None:
                        dn_payload, dn_panels = _assemble_expert_bank(
                            dn_panels, dn_fmt, (h, moe_ir)
                        )
                        AR.persist_planes(
                            journal, dn_oid, planned_by_id[dn_oid], dn_panels
                        )
                    else:
                        dn_payload = b"".join(staged_dn)
                else:
                    gu_payload = b"".join(staged_gu)
                    dn_payload = b"".join(staged_dn)
                for oid, payload in ((gu_oid, gu_payload), (dn_oid, dn_payload)):
                    existing = AR.read_staged_object(journal, oid)
                    if existing is None:
                        AR.persist_object(journal, oid, planned_by_id[oid], payload)
                    writer.write_object(oid, payload)
                    stop_check(oid)
                if (
                    interrupt_after_expert_banks is not None
                    and l == interrupt_after_expert_banks
                ):
                    raise RuntimeError(
                        f"synthetic conversion interruption after expert bank {l}"
                    )
                if progress_cb:
                    progress_cb("mtp layer 1/1" if l == "mtp" else f"layer {l + 1}/{layers}")

        finished = writer.finish()
        AR.finish_resume(output_path)
        return finished
    except BaseException:
        writer.abort()
        raise


def convert_checkpoint(
    model_dir: Path,
    output_path: Path,
    *,
    expert_gu_codec: str = "sq4-g8-a1s1-v1",
    expert_dn_codec: str = "sq5-g8-a1s1-v1",
    iterations: int = 4,
    workers: int = 1,
    max_layers: int | None = None,
    device: str = "cpu",
    staging_dir: Path | None = None,
    interrupt_after_objects: int | None = None,
    interrupt_after_expert_banks: int | None = None,
    hash_workers: int = 1,
    quant_devices: tuple[str, ...] | None = None,
    cuda_workers: int = 1,
    include_mtp: bool = False,
) -> Path:
    _validate_device(device)
    if hash_workers < 1 or cuda_workers < 1:
        raise ValueError("hash_workers and cuda_workers must be >= 1")
    model_dir = Path(model_dir).resolve()
    output_path = Path(output_path).resolve()
    if staging_dir is not None:
        staging_dir = Path(staging_dir).resolve()
    if (
        type(iterations) is not int
        or not 0 <= iterations <= 64
        or type(workers) is not int
        or workers != 1
    ):
        raise ValueError(
            "invalid iterations, or workers is not 1; "
            "CPU conversion currently supports exactly one worker"
        )
    raw_config = json.loads((model_dir / "config.json").read_text())
    if max_layers is not None:
        tc = dict(raw_config["text_config"])
        tc["num_hidden_layers"] = max_layers
        tc["layer_types"] = tc["layer_types"][:max_layers]
        tc["ple_layer_ids"] = [i for i in tc.get("ple_layer_ids", []) if i <= max_layers]
        raw_config = {**raw_config, "text_config": tc}

    reader = _SafetensorsReader(model_dir)
    frontend = _load_frontend_resources(model_dir)
    def selected_source(key: str) -> bool:
        if key in {
            "model.language_model.embed_tokens.weight",
            "lm_head.weight",
            "model.language_model.hyper_connection_mixer.hc_norm.weight",
            "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
            "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
        }:
            return True
        if include_mtp and key.startswith("mtp."):
            return True
        layer_prefix = "model.language_model.layers."
        if not key.startswith(layer_prefix):
            return False
        return int(key[len(layer_prefix) :].split(".", 1)[0]) < int(
            raw_config["text_config"]["num_hidden_layers"]
        )

    shard_names = sorted(set(reader.weight_map.values()))
    source_tensor_keys = sorted(
        (key for key in reader.weight_map if selected_source(key)),
        key=lambda k: (reader.weight_map[k], k),
    )
    shard_digests: dict[str, str] | None = None
    if hash_workers > 1 and len(shard_names) > 1:
        keys_by_shard: dict[str, list[str]] = {name: [] for name in shard_names}
        for key in source_tensor_keys:
            keys_by_shard[reader.weight_map[key]].append(key)
        tasks = [
            (str(model_dir), name, keys_by_shard[name])
            for name in shard_names
        ]
        shard_digests = {}
        source_digests = {}
        ctx = mp.get_context("spawn")
        with cf.ProcessPoolExecutor(max_workers=min(hash_workers, len(tasks)), mp_context=ctx) as ex:
            for s_name, s_sha, t_digests in ex.map(_hash_shard_worker, tasks):
                shard_digests[s_name] = s_sha
                source_digests.update(t_digests)
        reader._content_digests.update(source_digests)
    else:
        source_digests = {
            key: reader.content_digest(key)
            for key in source_tensor_keys
        }
    fingerprint = _source_fingerprint(
        model_dir,
        source_digests,
        config_digest=AR.file_sha256(model_dir / "config.json"),
        frontend_digests={
            role: AR.file_sha256(
                (
                    model_dir / "tokenizer-compat"
                    if (model_dir / "tokenizer-compat").is_dir()
                    else model_dir
                )
                / role
                if role != "generation_config.json"
                else model_dir / role
            )
            for role in (
                "tokenizer.json",
                "tokenizer_config.json",
                "chat_template.jinja",
                "generation_config.json",
            )
        },
        expert_gu_codec=expert_gu_codec,
        expert_dn_codec=expert_dn_codec,
        iterations=iterations,
        device=device,
        max_layers=max_layers,
        include_mtp=include_mtp,
        shard_digests=shard_digests,
    )
    fingerprint["initial_tensors"] = source_digests

    def get_expert_fp32(layer_key: int | str, expert_idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        hp = "mtp.layers.0" if layer_key == "mtp" else f"model.language_model.layers.{layer_key}"
        prefix = f"{hp}.mlp.experts.{expert_idx}"
        return (
            reader.get_fp32(f"{prefix}.gate_proj.weight"),
            reader.get_fp32(f"{prefix}.up_proj.weight"),
            reader.get_fp32(f"{prefix}.down_proj.weight"),
        )

    return write_qwen4_artifact(
        output_path,
        raw_config,
        reader.get,
        get_expert_fp32,
        frontend_resources=frontend,
        ple_source_dir=str(model_dir),
        expert_gu_codec=expert_gu_codec,
        expert_dn_codec=expert_dn_codec,
        iterations=iterations,
        workers=workers,
        progress_cb=lambda msg: print(f"[qwen4_convert] {msg}", flush=True),
        device=device,
        staging_dir=staging_dir,
        fingerprint=fingerprint,
        interrupt_after_objects=interrupt_after_objects,
        interrupt_after_expert_banks=interrupt_after_expert_banks,
        expert_model_dir=model_dir,
        quant_devices=quant_devices or (),
        cuda_workers=cuda_workers,
        include_mtp=include_mtp,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=_ROOT / "models" / "Qwen4-35B-A3B-FP8")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expert-gu-codec", default="sq4-g8-a1s1-v1", choices=tuple(EA.CODECS))
    parser.add_argument("--expert-dn-codec", default="sq5-g8-a1s1-v1", choices=tuple(EA.CODECS))
    parser.add_argument("--iterations", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--hash-workers", type=int, default=1)
    parser.add_argument("--quant-devices", default=None, help="Comma-separated CUDA devices for parallel expert workers")
    parser.add_argument("--cuda-workers", type=int, default=1, help="Number of parallel CUDA worker processes")
    parser.add_argument("--max-layers", type=int, default=None)
    parser.add_argument("--include-mtp", action="store_true", help="Also convert the mtp component and experts")
    parser.add_argument("--staging-dir", type=Path, default=None)
    parser.add_argument("--interrupt-after-objects", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--interrupt-after-expert-banks", type=int, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()
    quant_devs = tuple(s.strip() for s in args.quant_devices.split(",") if s.strip()) if args.quant_devices else None
    out = convert_checkpoint(
        args.model,
        args.output,
        expert_gu_codec=args.expert_gu_codec,
        expert_dn_codec=args.expert_dn_codec,
        iterations=args.iterations,
        workers=args.workers,
        max_layers=args.max_layers,
        device=args.device,
        staging_dir=args.staging_dir,
        interrupt_after_objects=args.interrupt_after_objects,
        interrupt_after_expert_banks=args.interrupt_after_expert_banks,
        hash_workers=args.hash_workers,
        quant_devices=quant_devs,
        cuda_workers=args.cuda_workers,
        include_mtp=args.include_mtp,
    )
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
