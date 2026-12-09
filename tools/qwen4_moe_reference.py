#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Independent CPU oracle for the Qwen4 W8 channel MoE production profile.

The reference reads the native artifact payload directly.  It does not call the
quantization extension's dequantizer or any runtime kernel.  Arithmetic that
must remain FP32 is expressed with explicit float32 rounding, and the warp and
CTA reduction orders from channel.cuh/channel_quant.cuh are reproduced.

The input fixture is the one used by qwen4_ep2_bank_probe.cpp:

    hidden=2048 intermediate=512 experts=256 top_k=8
    values={0x3e80, 0xbf00, 0x3f80, 0x0000, 0xbf40}
    input[i] = values[(i * 17 + i / 11) % 5]
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Iterable

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
_RUNTIME = _REPO / "components" / "shifter-runtime" / "src"
if str(_RUNTIME) not in sys.path:
    sys.path.insert(0, str(_RUNTIME))

from shifter.weights.adapters.native_artifact.layouts import pquant_geometry
from shifter.weights.adapters.native_artifact.reader import Artifact


HIDDEN = 2048
INTERMEDIATE = 512
EXPERTS = 256
TOP_K = 8
PATHS = TOP_K + 1

_F32 = np.float32
_ONE = _F32(1.0)
_ZERO = _F32(0.0)
_INV127 = _F32(1.0 / 127.0)
_INV_ROOT512 = _F32(0.04419417382415922)
_FIXTURE_WORDS = np.array(
    (0x3E80, 0xBF00, 0x3F80, 0x0000, 0xBF40), dtype=np.uint16
)


def bf16_to_float32(words: np.ndarray) -> np.ndarray:
    """Exact widening of little-endian BF16 words."""
    words = np.asarray(words, dtype=np.uint16)
    return (words.astype(np.uint32) << 16).view(np.float32)


def float32_to_bf16_words(values: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even float32 to BF16, preserving NaN payloads."""
    bits = np.asarray(values, dtype=np.float32).view(np.uint32)
    return (
        (bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) >> 16
    ).astype(np.uint16)


def _mul32(a, b) -> np.ndarray:
    return np.asarray(np.float32(a) * np.float32(b), dtype=np.float32)


def _add32(a, b) -> np.ndarray:
    return np.asarray(np.float32(a) + np.float32(b), dtype=np.float32)


def _fma32(a, b, c) -> np.ndarray:
    """Single-rounded float32 FMA.

    A float32 multiplication is exact in binary64 and adding a float32 value
    remains exact in binary64.  Casting that sum once to float32 therefore
    reproduces the fused float32 result on the supported finite input domain.
    """
    return np.asarray(
        np.float64(np.float32(a)) * np.float64(np.float32(b))
        + np.float64(np.float32(c)),
        dtype=np.float32,
    )


@dataclass(frozen=True)
class ChannelMatrix:
    """Raw W8 codes and BF16 channel scales from pq_channel_m128_v1."""

    codes: np.ndarray
    scale_words: np.ndarray
    scales: np.ndarray

    def __post_init__(self) -> None:
        if self.codes.dtype != np.int8 or self.codes.ndim != 2:
            raise ValueError("channel codes must be a rank-2 int8 matrix")
        rows, columns = self.codes.shape
        expected = (rows // 128, 128 + columns)
        if rows % 128 or self.scales.shape != expected:
            raise ValueError("channel scales do not match the M128 geometry")
        if self.scale_words.shape != expected or self.scales.shape != expected:
            raise ValueError("channel scale word and value shapes differ")
        if not np.isfinite(self.scales).all():
            raise ValueError("channel scales must be finite")

    def value_panel(self, row_begin: int, row_end: int) -> np.ndarray:
        """Exact float64 decoded weight values for a complete scale panel."""
        if row_begin % 128 or row_end - row_begin != 128:
            raise ValueError("decoded value panels must be complete 128-row tiles")
        tile = row_begin // 128
        output = self.scales[tile, :128].astype(np.float64)
        codes = self.codes[row_begin:row_end].astype(np.float64)
        input_scale = self.scales[tile, 128:].astype(np.float64)
        return codes * output[:, None] * input_scale[None, :]

    def panel(self, row_begin: int) -> "ChannelPanel":
        """Return one M128 row panel with its absolute scale-domain index."""
        if row_begin % 128 or not 0 <= row_begin < self.codes.shape[0]:
            raise ValueError("panel rows must align to M128")
        panel = row_begin // 128
        return ChannelPanel(
            self.codes[row_begin:row_begin + 128].copy(),
            self.scales[panel, 128:].copy(),
            self.scales[panel, :128].copy(),
            panel,
        )


@dataclass(frozen=True)
class ChannelPanel:
    """A complete 128-row projection panel and its original scale domain."""

    codes: np.ndarray
    input_scales: np.ndarray
    output_scales: np.ndarray
    panel: int


@dataclass(frozen=True)
class ExpertBank:
    gate_up: ChannelMatrix
    down: ChannelMatrix

    def __post_init__(self) -> None:
        if self.gate_up.codes.shape != (4 * INTERMEDIATE, HIDDEN):
            raise ValueError(
                "W8 bank must contain two experts' fused gate/up matrices"
            )
        if self.down.codes.shape != (2 * HIDDEN, INTERMEDIATE):
            raise ValueError("W8 bank must contain two experts' down matrices")

    @property
    def resident_experts(self) -> tuple[int, ...]:
        return (
            self.gate_up.codes.shape[0] // (2 * INTERMEDIATE),
            self.down.codes.shape[0] // HIDDEN,
        )


def load_bank(path: str | Path) -> ExpertBank:
    """Read and validate the two W8 bank objects without runtime kernels."""
    with Artifact(path) as artifact:
        objects = {}
        for object_id in ("gate_up", "down"):
            obj = artifact.object(object_id)
            if obj.format != "pq_int8_channel_bf16":
                raise ValueError(f"{object_id}: expected pq_int8_channel_bf16")
            geometry = pquant_geometry(obj.format, obj.shape)
            raw = artifact.read_object(object_id)
            rows, columns = obj.shape
            codes = np.frombuffer(
                raw, dtype=np.int8, count=rows * columns
            ).reshape(rows, columns).copy()
            scale_words = np.frombuffer(
                raw,
                dtype="<u2",
                count=geometry["scale_bytes"] // 2,
                offset=geometry["scale_offset"],
            ).reshape(rows // 128, 128 + columns).copy()
            objects[object_id] = ChannelMatrix(
                codes, scale_words, bf16_to_float32(scale_words)
            )
    return ExpertBank(objects["gate_up"], objects["down"])


def fixture_input(tokens: int) -> np.ndarray:
    """Return the probe input as contiguous float32 [tokens, hidden]."""
    indices = np.arange(tokens * HIDDEN, dtype=np.int64)
    words = _FIXTURE_WORDS[(indices * 17 + indices // 11) % 5]
    return bf16_to_float32(words.reshape(tokens, HIDDEN))


def _warp_sum(values: np.ndarray, axis: int = 0) -> np.ndarray:
    values = np.array(values, dtype=np.float32, copy=True)
    for distance in (16, 8, 4, 2, 1):
        left = [slice(None)] * values.ndim
        right = [slice(None)] * values.ndim
        dest = [slice(None)] * values.ndim
        left[axis] = slice(0, distance)
        right[axis] = slice(distance, 2 * distance)
        dest[axis] = slice(0, distance)
        values[tuple(dest)] = _add32(
            values[tuple(left)], values[tuple(right)]
        )
    return values.take(0, axis=axis)


def _warp_max(values: np.ndarray, axis: int = 0) -> np.ndarray:
    values = np.array(values, dtype=np.float32, copy=True)
    for distance in (16, 8, 4, 2, 1):
        left = [slice(None)] * values.ndim
        right = [slice(None)] * values.ndim
        dest = [slice(None)] * values.ndim
        left[axis] = slice(0, distance)
        right[axis] = slice(distance, 2 * distance)
        dest[axis] = slice(0, distance)
        values[tuple(dest)] = np.maximum(
            values[tuple(left)], values[tuple(right)]
        )
    return values.take(0, axis=axis)


def _lane_dot(
    codes: np.ndarray,
    input_a16: np.ndarray,
    input_scale_words: np.ndarray,
    output_scale: np.ndarray,
    *,
    fused_input_scale: bool,
) -> np.ndarray:
    """channel_gu/dn warp arithmetic for [tokens, columns] and [rows, columns].

    The returned shape is [tokens, rows].  ``fused_input_scale`` corresponds
    to channel_gu, where m.value() is supplied to fmaf.  The down path first
    multiplies by the input scale and supplies the signed code to fmaf.
    """
    tokens, columns = input_a16.shape
    rows = codes.shape[0]
    lane_acc = np.zeros((32, rows, tokens), dtype=np.float32)
    input_scale = np.asarray(input_scale_words, dtype=np.float32)
    for column in range(columns):
        if fused_input_scale:
            weight = _mul32(
                codes[:, column].astype(np.float32),
                output_scale,
            )
            weight = _mul32(weight, input_scale[column])
            lane_acc[column % 32] = _fma32(
                weight[:, None],
                input_a16[:, column].reshape(1, -1),
                lane_acc[column % 32],
            )
        else:
            value = _mul32(input_a16[:, column], input_scale[column])
            lane_acc[column % 32] = _fma32(
                codes[:, column].astype(np.float32).reshape(-1, 1),
                value.reshape(1, -1),
                lane_acc[column % 32],
            )
    sums = _warp_sum(lane_acc, axis=0)
    if not fused_input_scale:
        sums = _mul32(sums, output_scale.reshape(-1, 1))
    return sums.T


def channel_a16_projection(
    matrix: ChannelMatrix,
    panels: Iterable[ChannelPanel],
    input_a16: np.ndarray,
    *,
    fused_input_scale: bool,
) -> np.ndarray:
    """FP32 lane-ordered A16 projection for complete row panels."""
    outputs = []
    for panel in panels:
        outputs.append(
            _lane_dot(
                panel.codes,
                input_a16,
                panel.input_scales,
                panel.output_scales,
                fused_input_scale=fused_input_scale,
            )
        )
    return np.concatenate(outputs, axis=1)


def silu_f32(value: np.ndarray) -> np.ndarray:
    denominator = _ONE + np.exp(-np.asarray(value, dtype=np.float32))
    return _mul32(value, _ONE / denominator)


@dataclass(frozen=True)
class ProtectedActivation:
    values: np.ndarray
    codes: np.ndarray
    scale: np.float32
    outliers: np.ndarray
    columns: np.ndarray
    threshold: np.float32


def protected_activation_block(
    raw_a16: np.ndarray,
    input_scale_words: np.ndarray,
    *,
    threads: int = 256,
    kernel_columns: int = 512,
) -> ProtectedActivation:
    """Reproduce channel_quantize_values<K> with a block of 256 threads."""
    if threads != 256:
        raise ValueError("channel_quantize_values is instantiated with 256 threads")
    raw = np.asarray(raw_a16, dtype=np.float32)
    if raw.ndim != 1:
        raise ValueError("one protected activation vector is required")
    columns = raw.size
    if columns != kernel_columns or kernel_columns % threads:
        raise ValueError("protected activation extent differs from kernel K")
    values = _mul32(raw, np.asarray(input_scale_words, dtype=np.float32))

    # thread t owns columns t, t+256, ...
    local_energy = np.zeros(threads, dtype=np.float32)
    for item in range(kernel_columns // threads):
        value = values[item * threads:(item + 1) * threads]
        local_energy = _fma32(value, value, local_energy)
    warp_energy = np.zeros(8, dtype=np.float32)
    for warp in range(8):
        warp_energy[warp] = _warp_sum(local_energy[warp * 32:(warp + 1) * 32])
    energy = np.float32(0.0)
    for warp in range(8):
        energy = _add32(energy, warp_energy[warp])
    threshold = _F32(
        _F32(6.0) * np.sqrt(_mul32(energy, _F32(1.0 / columns)))
    )

    # The 32-iteration threshold expansion is part of the cached A8 contract.
    for _ in range(32):
        outlier_mask = np.abs(values) > threshold
        count = int(outlier_mask.sum())
        peak_values = np.where(outlier_mask, _ZERO, np.abs(values))
        warp_peaks = np.zeros(8, dtype=np.float32)
        for warp in range(8):
            warp_peaks[warp] = _warp_max(
                peak_values[warp * 32:(warp + 1) * 32]
            )
        maximum = np.float32(0.0)
        for warp in range(8):
            maximum = np.maximum(maximum, warp_peaks[warp])
        scale = _F32(max(_mul32(maximum, _INV127), _F32(1e-30)))
        if count <= 32:
            break
        threshold = _mul32(threshold, _F32(2.0))
    else:
        raise ValueError("protected activation never reached at most 32 outliers")

    outlier_mask = np.abs(values) > threshold
    rounded = np.rint(_mul32(values, _F32(1.0) / scale))
    codes = np.where(
        outlier_mask,
        np.int32(0),
        np.clip(rounded, -127, 127).astype(np.int32),
    )
    outlier_columns = np.flatnonzero(outlier_mask)
    # channel_quantize_values explicitly sorts columns after its atomics.
    order = np.argsort(outlier_columns, kind="stable")
    outlier_columns = outlier_columns[order]
    outlier_values = values[outlier_columns]
    return ProtectedActivation(
        values.astype(np.float32),
        codes.astype(np.int32),
        scale,
        outlier_values.astype(np.float32),
        outlier_columns.astype(np.int32),
        threshold,
    )


def protected_dot(
    matrix: ChannelMatrix,
    panel: ChannelPanel,
    activation: ProtectedActivation,
) -> np.ndarray:
    """channel_cached_dot_bits for one complete M128 output panel."""
    rows = 128
    columns = activation.codes.size
    lane_acc = np.zeros((32, rows), dtype=np.int32)
    for column in range(columns):
        lane_acc[column % 32] += (
            panel.codes[:, column].astype(np.int32)
            * activation.codes[column]
        )
    for distance in (16, 8, 4, 2, 1):
        lane_acc[:distance] += lane_acc[distance:2 * distance]
    accum = lane_acc[0]

    sparse = np.zeros(rows, dtype=np.float32)
    if activation.columns.size:
        weights = panel.codes[:, activation.columns]
        products = _fma32(
            weights.astype(np.float32),
            activation.outliers[None, :],
            0.0,
        )
        if activation.columns.size == 1:
            sparse = products[:, 0]
        else:
            sparse_by_lane = np.zeros((32, rows), dtype=np.float32)
            sparse_by_lane[:activation.columns.size, :] = products.T
            sparse = _warp_sum(sparse_by_lane, axis=0)
    output_scale = panel.output_scales
    main = _mul32(accum.astype(np.float32), activation.scale)
    return _mul32(_add32(main, sparse), output_scale)


def standalone_activation(
    raw_a16: np.ndarray,
    input_scale_words: np.ndarray,
    *,
    kernel_columns: int,
) -> ProtectedActivation:
    """Reproduce the non-cached protected A8 quantization in channel_a8_dot."""
    raw = np.asarray(raw_a16, dtype=np.float32)
    if raw.ndim != 1 or raw.size != kernel_columns:
        raise ValueError("one complete channel_a8_dot input vector is required")
    values = _mul32(raw, np.asarray(input_scale_words, dtype=np.float32))
    if kernel_columns % 32:
        raise ValueError("channel_a8_dot requires a warp-aligned extent")

    lane_values = values.reshape(-1, 32)
    lane_energy = np.zeros(32, dtype=np.float32)
    for item in lane_values:
        lane_energy = _fma32(item, item, lane_energy)
    energy = _warp_sum(lane_energy)
    variance = np.asarray(np.float32(energy) / np.float32(kernel_columns),
                          dtype=np.float32)
    square_root = np.asarray(np.sqrt(variance.astype(np.float64)),
                             dtype=np.float32)
    threshold = _mul32(_F32(6.0), square_root)

    # The non-signs channel_a8_dot path has a fixed RMS threshold and no
    # protected-outlier cap. Its threshold admits RMS*6 outliers, which can
    # exceed 32 for K=2048. The cached K=512 path has the separate cap.
    outlier_mask = np.abs(values) > threshold
    peak_by_lane = np.zeros(32, dtype=np.float32)
    for lane in range(32):
        peak_by_lane[lane] = np.max(
            np.where(outlier_mask[lane::32], _ZERO, np.abs(values[lane::32]))
        )
    maximum = _warp_max(peak_by_lane)
    scale = np.maximum(
        np.asarray(np.float32(maximum) / np.float32(127.0),
                   dtype=np.float32),
        np.float32(1e-30),
    )

    inverse = np.asarray(np.float32(1.0) / scale, dtype=np.float32)
    rounded = np.rint(_mul32(values, inverse))
    codes = np.where(
        outlier_mask,
        np.int32(0),
        np.clip(rounded, -127, 127).astype(np.int32),
    )
    outlier_columns = np.flatnonzero(outlier_mask)
    return ProtectedActivation(
        values.astype(np.float32),
        codes.astype(np.int32),
        scale,
        values[outlier_columns].astype(np.float32),
        outlier_columns.astype(np.int32),
        threshold,
    )


def standalone_dot(
    matrix: ChannelMatrix,
    panel: ChannelPanel,
    raw_a16: np.ndarray,
) -> np.ndarray:
    """Reproduce one complete panel of the non-cached channel_a8_dot path."""
    columns = raw_a16.size
    activation = standalone_activation(
        raw_a16,
        panel.input_scales,
        kernel_columns=columns,
    )
    rows = panel.codes.shape[0]
    lane_accum = np.zeros((32, rows), dtype=np.int32)
    lane_sparse = np.zeros((32, rows), dtype=np.float32)
    outlier_mask = np.abs(activation.values) > activation.threshold

    # Each lane processes four adjacent columns per 128-column group and
    # combines them through channel_a8_dot's native dp4a accumulation.
    for lane in range(32):
        for column in range(lane * 4, columns, 128):
            for offset in range(4):
                at = column + offset
                weight = panel.codes[:, at].astype(np.int32)
                lane_accum[lane] += weight * activation.codes[at]
                if outlier_mask[at]:
                    lane_sparse[lane] = _fma32(
                        weight.astype(np.float32),
                        activation.values[at],
                        lane_sparse[lane],
                    )
    for distance in (16, 8, 4, 2, 1):
        lane_accum[:distance] += lane_accum[distance:2 * distance]
        lane_sparse[:distance] += lane_sparse[distance:2 * distance]
    accum = lane_accum[0]
    sparse = lane_sparse[0]
    main = _mul32(accum.astype(np.float32), activation.scale)
    return _mul32(_add32(main, sparse), panel.output_scales)


def expert_a16(
    bank: ExpertBank,
    expert: int,
    input_a16: np.ndarray,
) -> np.ndarray:
    """One W8A16 expert, returning float32 [tokens, hidden]."""
    row = expert * 2 * INTERMEDIATE
    fused = channel_a16_projection(
        bank.gate_up,
        [bank.gate_up.panel(row + offset)
         for offset in range(0, 2 * INTERMEDIATE, 128)],
        input_a16,
        fused_input_scale=True,
    )
    # fused is [tokens, rows]. channel_gu writes gate then up for each row.
    gate, up = np.split(fused, 2, axis=1)
    activation = _mul32(silu_f32(gate), up)
    return channel_a16_projection(
        bank.down,
        [bank.down.panel(expert * HIDDEN + offset)
         for offset in range(0, HIDDEN, 128)],
        activation,
        fused_input_scale=False,
    )


def expert_a8(
    bank: ExpertBank,
    expert: int,
    input_a16: np.ndarray,
) -> np.ndarray:
    """One W8A8 expert through standalone routed_swiglu without a shared term."""
    output = np.empty((input_a16.shape[0], HIDDEN), dtype=np.float32)
    row = expert * 2 * INTERMEDIATE
    down_row = expert * HIDDEN
    for token in range(input_a16.shape[0]):
        # Standalone channel_gu evaluates gate and up at the same row index.
        # The current audit bank gives their four panels identical all-one
        # input scales, so their nonlinear combination shares one domain.
        fused = np.concatenate([
            standalone_dot(
                bank.gate_up,
                bank.gate_up.panel(row + panel * 128),
                input_a16[token],
            )
            for panel in range(2 * INTERMEDIATE // 128)
        ])
        gate, up = np.split(fused, 2)
        activation = _mul32(silu_f32(gate), up)
        pieces = []
        for panel in range(HIDDEN // 128):
            pieces.append(
                standalone_dot(
                    bank.down,
                    bank.down.panel(down_row + panel * 128),
                    activation,
                )
            )
        output[token] = np.concatenate(pieces)
    return output


@dataclass(frozen=True)
class RouterResult:
    ids: np.ndarray
    coefficients: np.ndarray
    shared_coefficient: np.ndarray
    scores: np.ndarray


def topk_router(
    control: np.ndarray,
    input_a16: np.ndarray,
) -> RouterResult:
    """Independent top-k router with the kernel's tie and softmax rules."""
    control = np.asarray(control, dtype=np.float32)
    if control.shape != (EXPERTS + 1, HIDDEN):
        raise ValueError("control must contain E routed rows and one shared row")
    # A full FP32 accumulation order is deterministic but not the theorem under
    # test.  The GPU probes compare the resulting IDs and coefficients.
    scores = (
        input_a16.astype(np.float64) @ control.astype(np.float64).T
    ).astype(np.float32)
    ids = np.empty((input_a16.shape[0], TOP_K), dtype=np.int32)
    coefficients = np.empty((input_a16.shape[0], TOP_K), dtype=np.float32)
    shared = np.empty(input_a16.shape[0], dtype=np.float32)
    for token in range(input_a16.shape[0]):
        # Descending score, then ascending expert ID, is the kernel's total order.
        order = np.lexsort((np.arange(EXPERTS), -scores[token, :EXPERTS]))
        ids[token] = order[:TOP_K]
        logits = scores[token, ids[token]]
        numerator = np.exp((logits - logits[0]).astype(np.float32))
        coefficients[token] = _mul32(numerator, _ONE / np.sum(numerator))
        shared[token] = _F32(
            _ONE / (_ONE + np.exp(-scores[token, EXPERTS]))
        )
    return RouterResult(ids, coefficients, shared, scores)


@dataclass
class RankResult:
    routed: np.ndarray
    complete: np.ndarray
    shared_term: np.ndarray
    router: RouterResult


def complete_rank(
    bank: ExpertBank,
    tokens: int,
    *,
    ordinal: int,
    a8: bool,
    owned: set[int] | None = None,
    control: np.ndarray | None = None,
    shared_expert: int = 0,
    shared_bank: ExpertBank | None = None,
    expert_cache: dict[int, np.ndarray] | None = None,
) -> RankResult:
    """Compute one EP2 rank's complete output for the probe fixture.

    ``control`` defaults to the probe's all-zero E+1 BF16 matrix.  Only experts
    in ``owned`` are resident on this rank; absent routed contributions are
    exactly zero.  Rank 1 uses a zero shared down matrix in the probe.
    """
    input_a16 = fixture_input(tokens)
    if owned is None:
        owned = {ordinal}
    if control is None:
        control = np.zeros((EXPERTS + 1, HIDDEN), dtype=np.float32)
    router = topk_router(control, input_a16)
    expert = expert_a8 if a8 else expert_a16
    cache = {} if expert_cache is None else expert_cache
    required = set(owned)
    for expert_id in required:
        if expert_id >= 2:
            raise ValueError("the audited W8 bank contains only experts 0 and 1")
        if expert_id not in cache:
            cache[expert_id] = expert(bank, expert_id, input_a16)
    shared_cache_key = ("shared", shared_expert)
    if shared_cache_key not in cache:
        cache[shared_cache_key] = expert(
            bank if shared_bank is None else shared_bank,
            shared_expert,
            input_a16,
        )

    routed = np.zeros((tokens, HIDDEN), dtype=np.float32)
    for token in range(tokens):
        for slot, expert_id in enumerate(router.ids[token]):
            if int(expert_id) not in owned:
                continue
            routed[token] = _add32(
                routed[token],
                _mul32(
                    cache[int(expert_id)][token],
                    router.coefficients[token, slot],
                ),
            )

    shared_activation = cache[shared_cache_key]
    if ordinal != 0:
        shared_activation = np.zeros_like(shared_activation)
    shared_term = _mul32(
        shared_activation,
        router.shared_coefficient[:, None],
    )
    complete = _add32(routed, shared_term)
    return RankResult(routed, complete, shared_term, router)


def routed_single_expert(
    bank: ExpertBank,
    tokens: int,
    expert_id: int,
    coefficient: np.float32,
    *,
    a8: bool,
    precomputed: np.ndarray | None = None,
) -> np.ndarray:
    """Standalone routed_swiglu contribution used by the probe's .0/.1 files."""
    input_a16 = fixture_input(tokens)
    if precomputed is None:
        function = expert_a8 if a8 else expert_a16
        precomputed = function(bank, expert_id, input_a16)
    return _mul32(precomputed, coefficient)


def _load_f32(path: Path) -> np.ndarray:
    values = np.fromfile(path, dtype="<f4")
    if values.size % HIDDEN:
        raise ValueError(f"{path}: output is not an H-multiple")
    return values.reshape(-1, HIDDEN)


def _metrics(reference: np.ndarray, actual: np.ndarray) -> dict[str, object]:
    reference = np.asarray(reference, dtype=np.float32)
    actual = np.asarray(actual, dtype=np.float32)
    if reference.shape != actual.shape:
        raise ValueError(
            f"shape mismatch: reference {reference.shape}, actual {actual.shape}"
        )
    delta = reference.astype(np.float64) - actual.astype(np.float64)
    denominator = float(np.linalg.norm(actual.astype(np.float64)))
    return {
        "values": int(actual.size),
        "bit_mismatches": int(
            np.count_nonzero(reference.view(np.uint32) != actual.view(np.uint32))
        ),
        "relative_l2": (
            float(np.linalg.norm(delta)) / denominator if denominator else 0.0
        ),
        "max_abs": float(np.max(np.abs(delta))) if delta.size else 0.0,
        "rmse": float(np.sqrt(np.mean(np.square(delta)))) if delta.size else 0.0,
    }


def compare_fixture(
    bank_path: Path,
    output_root: str,
    tokens: Iterable[int] = (1, 4, 33),
) -> dict[str, object]:
    """Compare independent calculations with every persisted probe output."""
    bank = load_bank(bank_path)
    report: dict[str, object] = {
        "bank": str(bank_path),
        "bank_sha256": hashlib.sha256(bank_path.read_bytes()).hexdigest(),
        "cases": {},
    }
    for count in tokens:
        for a8 in (False, True):
            label = "a8" if a8 else "a16"
            prefix = Path(str(output_root).format(tokens=count, mode=label))
            cache: dict[int, np.ndarray] = {}
            rank0 = complete_rank(
                bank, count, ordinal=0, a8=a8, expert_cache=cache
            )
            rank1 = complete_rank(
                bank, count, ordinal=1, a8=a8, expert_cache=cache
            )
            rank0_routed = routed_single_expert(
                bank, count, 0, _F32(0.75), a8=a8,
                precomputed=cache[0],
            )
            rank1_routed = routed_single_expert(
                bank, count, 1, _F32(0.25), a8=a8,
                precomputed=cache[1],
            )
            expected = {
                ".0": rank0_routed,
                ".1": rank1_routed,
                ".complete.0": rank0.complete,
                ".complete.1": rank1.complete,
                ".complete.sum.0": _add32(rank0.complete, rank1.complete),
                ".complete.sum.1": _add32(rank1.complete, rank0.complete),
            }
            metrics = {}
            for suffix, reference in expected.items():
                path = Path(str(prefix) + suffix)
                if not path.exists():
                    metrics[suffix] = {"missing": str(path)}
                    continue
                metrics[suffix] = _metrics(reference, _load_f32(path))
            report["cases"][f"T{count}-{label}"] = {
                "ids": rank0.router.ids.tolist(),
                "coefficients": rank0.router.coefficients.tolist(),
                "shared_coefficient": rank0.router.shared_coefficient.tolist(),
                "metrics": metrics,
            }
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "bank",
        type=Path,
        nargs="?",
        default=Path("/tmp/qwen4-bank.w3dijz/bank.shiftr"),
    )
    parser.add_argument(
        "--output-root",
        type=str,
        help=(
            "probe output prefix pattern; {tokens} and {mode} are substituted, "
            "for example /tmp/MOE-02-t{tokens}-p2p-{mode}-accepted"
        ),
    )
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 4, 33])
    parser.add_argument("--json", type=Path, help="write the full comparison report")
    args = parser.parse_args(argv)

    if args.output_root:
        report = compare_fixture(args.bank, args.output_root, args.tokens)
        text = json.dumps(report, indent=2)
        print(text)
        if args.json:
            args.json.write_text(text + "\n")
        worst = max(
            metric["relative_l2"]
            for case in report["cases"].values()
            for metric in case["metrics"].values()
            if "relative_l2" in metric
        )
        # A8 has an explicit activation-quantization contract.  A16 exercises
        # the same arithmetic and must agree much more tightly.
        for key, case in report["cases"].items():
            tolerance = 2e-2 if key.endswith("a8") else 1e-5
            for suffix, metric in case["metrics"].items():
                if "missing" in metric:
                    print(f"{key} {suffix}: missing", file=sys.stderr)
                    return 2
                if metric["relative_l2"] >= tolerance:
                    print(
                        f"{key} {suffix}: relative L2 {metric['relative_l2']} "
                        f"exceeds {tolerance}",
                        file=sys.stderr,
                    )
                    return 1
        print(f"worst relative L2: {worst:.9g}")
        return 0

    bank = load_bank(args.bank)
    input_a16 = fixture_input(1)
    router = topk_router(
        np.zeros((EXPERTS + 1, HIDDEN), dtype=np.float32), input_a16
    )
    print(f"objects: gate_up={bank.gate_up.codes.shape} down={bank.down.codes.shape}")
    print(f"router ids: {router.ids[0].tolist()}")
    print(f"router coefficients: {router.coefficients[0].tolist()}")
    print(f"shared coefficient: {router.shared_coefficient[0]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
