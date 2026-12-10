#!/usr/bin/env python3
"""Exercise Qwen4 layer-0 TP2 INT8 segments and audit each rank locally."""
import importlib.util
import json
import sys
import sysconfig
from pathlib import Path

import numpy as np
import torch

repo = Path("/home/annacomnena/shifter-sm75")
sys.path.insert(0, str(repo / "components/shifter-runtime/src"))
sys.path.insert(0, str(repo / "tools/quantization"))
from qwen4_expert_artifact import decode_native
from shifter.weights.adapters.native_artifact.layouts import encoded_size
from shifter.weights.adapters.native_artifact.reader import Artifact


def extension(name):
    path = Path("/tmp") / (name + sysconfig.get_config_var("EXT_SUFFIX"))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


artifact_path = Path("/tmp/qwen4-l0-w8a8-probe-artifact.shiftr")
input_path = Path("/tmp/qwen4-real-layer0-hc-t512.npy")
input_values = np.load(input_path)
probe = extension("_qwen4_w8a8_complete")
slicer = extension("qwen4_tp_slice_probe")

# The temporary slicer invokes the production build_row_sliced_parent logic on
# the real W8 payload. For attention, each production child is a separate
# native parent. The aggregate blob returned here is split at exact child
# extents before dispatch.
gdn0 = slicer.rebuild(str(artifact_path), 0, 0)
gdn1 = slicer.rebuild(str(artifact_path), 1, 0)
attention_widths = (4096, 512, 4096, 512)
attention_parts = []
for rank in (0, 1):
    aggregate = slicer.rebuild(str(artifact_path), rank, 1)
    offset = 0
    rank_parts = []
    for width in attention_widths:
        rows = width // 2
        extent = encoded_size(
            "pq_channel_m128_v1", "pq_int8_channel_bf16", (rows, 2048)
        )
        rank_parts.append(aggregate[offset:offset + extent])
        offset += extent
    if offset != len(aggregate):
        raise RuntimeError(f"attention rank {rank}: extent mismatch")
    attention_parts.append(rank_parts)

with Artifact(artifact_path) as artifact:
    result = probe.projection_tp2(
        0,
        artifact,
        "gdn.qkvz.bf16",
        "gdn.qkvz.w8",
        input_values,
        gdn0,
        gdn1,
        *attention_parts[0],
        *attention_parts[1],
        512,
        3,
        7,
    )
    raw_objects = {
        name: artifact.read_object(name)
        for name in ("gdn.qkvz.bf16", "gdn.qkvz.w8", "attn.qkv.bf16", "attn.qkv.w8")
    }

summary = {}
for rank in (0, 1):
    row = result["gdn"][rank]
    summary[f"gdn_rank{rank}"] = {
        key: value for key, value in row.items() if key != "values"
    }
for rank in (0, 1):
    for segment, row in enumerate(result["attention_segments"][rank]):
        summary[f"attention_rank{rank}_segment{segment}"] = {
            key: value for key, value in row.items() if key != "values"
        }

    def dequantized_host(name):
        from shifter.weights.adapters.native_artifact.layouts import pquant_geometry
        spec = next(obj for obj in artifact.directory.objects if obj.id == name)
        raw = raw_objects[spec.id]
        if spec.format == "pq_int8_channel_bf16":
            return decode_native(raw, spec, "int8-channel-v1").dequantize()
        words = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
        return words.view(np.float32).reshape(spec.shape)

    dense_g = torch.from_numpy(dequantized_host('gdn.qkvz.bf16').astype(np.float32))
    dense_a = torch.from_numpy(dequantized_host('attn.qkv.bf16').astype(np.float32))
    w8_g = torch.from_numpy(dequantized_host('gdn.qkvz.w8').astype(np.float32))
    w8_a = torch.from_numpy(dequantized_host('attn.qkv.w8').astype(np.float32))
    raw_input = np.load(input_path)
    x = (raw_input.astype(np.uint32) << 16).view(np.float32)
    x = torch.from_numpy(x)
    g_reference = (x @ dense_g.T).float().numpy()
    a_reference = (x @ dense_a.T).float().numpy()
    g_w8_reference = (x @ w8_g.T).float().numpy()
    a_w8_reference = (x @ w8_a.T).float().numpy()

    def words_float(words):
        bits = np.asarray(words, dtype=np.uint16).astype(np.uint32) << 16
        return bits.view(np.float32)

    maps = (
        ((0, 1024), (2048, 3072), (3072, 5120), (8192, 10240)),
        ((1024, 2048), (3072, 4096), (5120, 7168), (10240, 12288)),
    )
    for rank, ranges in enumerate(maps):
        ref = np.concatenate([g_reference[:, a:b] for a, b in ranges], axis=1)[:, :8]
        ref_w8 = np.concatenate([g_w8_reference[:, a:b] for a, b in ranges], axis=1)[:, :8]
        got = words_float(result['gdn_values'][rank])[:, :8]
        err = got.astype(np.float64) - ref.astype(np.float64)
        err_w8 = got.astype(np.float64) - ref_w8.astype(np.float64)
        summary[f'gdn_rank{rank}'].update(
            relL2_vs_bf16=float(np.sqrt(np.sum(err * err) / np.sum(ref.astype(np.float64) ** 2))),
            relL2_vs_w8_dequant=float(np.sqrt(np.sum(err_w8 * err_w8) / np.sum(ref_w8.astype(np.float64) ** 2))),
            max_abs_vs_bf16=float(np.abs(err).max()),
            max_abs_vs_w8_dequant=float(np.abs(err_w8).max()),
            finite=int(np.isfinite(got).sum()))

    starts = (0, 4096, 4608, 8704)
for rank in (0, 1):
    for segment, start in enumerate(starts):
        width = attention_widths[segment]
        local = start + rank * width // 2
        ref = a_reference[:, local:local + width // 2]
        ref_w8 = a_w8_reference[:, local:local + width // 2]
        got = words_float(result['attention_values'][rank][segment])[:, :8]
        ref = ref[:, :8]
        ref_w8 = ref_w8[:, :8]
        err = got.astype(np.float64) - ref.astype(np.float64)
        err_w8 = got.astype(np.float64) - ref_w8.astype(np.float64)
        summary[f'attention_rank{rank}_segment{segment}'].update(
            relL2_vs_bf16=float(np.sqrt(np.sum(err * err) / np.sum(ref.astype(np.float64) ** 2))),
            relL2_vs_w8_dequant=float(np.sqrt(np.sum(err_w8 * err_w8) / np.sum(ref_w8.astype(np.float64) ** 2))),
            max_abs_vs_bf16=float(np.abs(err).max()),
            max_abs_vs_w8_dequant=float(np.abs(err_w8).max()),
            finite=int(np.isfinite(got).sum()))

Path("/tmp/qwen4-w8a8-tp2-segments-t512.json").write_text(
    json.dumps(summary, indent=2) + "\n"
)
print(json.dumps(summary, sort_keys=True))
