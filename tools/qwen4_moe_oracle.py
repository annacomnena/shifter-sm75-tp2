#!/usr/bin/env python3
"""MOE-01 technical-debt paydown: an independent FP32 CPU oracle.

The kernel tests in test_native_moe_projection_cuda.py are A/B bit-exact:
they prove the tiled path equals the single-tile path, but not that either
path computes the right arithmetic. This file decodes the weights and
recomputes the projection in float64 on CPU from the formulas in
groupwise_int/channel.cuh, so the kernel output has an independent
reference.

Three formulas are mirrored, each traced to source:

  value(row, col)  channel.cuh:20-23
      = code(row, col)
        * scales[(row/128)*(128+k) + row%128]      output-channel scale
        * scales[(row/128)*(128+k) + 128+col]      input-channel scale

  signed_h512      hadamard.cuh:5-21
      v = value * sign
      stage 1: 4 butterfly rounds of shfl_xor over the 32 lanes
      stage 2: 4 rounds of local add/sub across the 16 registers
      v *= 1 / sqrt(512)

  quantised activation is int8 with a single per-assignment scale, and the
  result is sum_k act[k] * value(row, k) in the channel domain.

The oracle is intentionally slow and vectorised only over experts; it is
meant to be run once on a small shape, not as a benchmark.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


# ------------------------------------------------------------------ hadamard


def signed_h512(values: np.ndarray, signs: np.ndarray | None) -> np.ndarray:
    """hadamard.cuh signed_h512_warp, vectorised over the last axis.

    The kernel lays one complete 512-vector across a warp: register i holds
    element i*32 + lane. Stage 1 shuffles across lanes with stride 1,2,4,8,
    16 (five rounds, since `for stride=1; stride<32`). Stage 2 does local
    add/sub over the 16 registers with strides 1,2,4,8.
    """
    if signs is None:
        return values
    v = values * signs
    # reshape to (..., 16 regs, 32 lanes) to mirror the register layout
    original = v.shape
    v = v.reshape(*original[:-1], original[-1] // 32, 32).copy()

    # stage 1: shfl_xor over lanes, stride 1..16
    for stride in (1, 2, 4, 8, 16):
        lanes = np.arange(32)
        pair = lanes ^ stride
        other = v[..., pair]
        # (lane & stride) ? other - v : v + other
        sign = np.where((lanes & stride) != 0, -1.0, 1.0).reshape(*([1] * (v.ndim - 1)), 32)
        v = np.where((lanes & stride) != 0, other - v, v + other)
        del sign

    # stage 2: local butterflies over registers, stride 1,2,4,8
    regs = v.shape[-2]
    for stride in (1, 2, 4, 8):
        for i in range(regs):
            if not (i & stride):
                a = v[..., i, :].copy()
                b = v[..., i + stride, :].copy()
                v[..., i, :] = a + b
                v[..., i + stride, :] = a - b

    v *= 0.04419417382415922  # 1 / sqrt(512)
    return v.reshape(original)


# ------------------------------------------------------------------ decoding


def channel_code(
    q_bytes: np.ndarray, r_bytes: np.ndarray | None, element: int, k: int, bits: int,
    append: bool, g16: bool,
) -> np.ndarray:
    """channel_code from channel_int.cuh, in the flat (row, col) layout.

    For the probe's geometry element(row, col, k) = row*k + col because
    tile_columns is 0.
    """
    if bits == 4 and not append:
        # Low nibble at even element indices, high nibble at odd, and the
        # stored code is offset by 8 so that it spans -8..7.
        byte = q_bytes[element // 2].astype(np.int32)
        even = (element % 2) == 0
        nib = np.where(even, byte >> 4, byte & 0xF)
        return nib - 8

    if bits in (5, 6):
        # 4 low bits in q, one or two high bits stashed in the r plane.
        byte = q_bytes[element // 2].astype(np.int32)
        even = (element % 2) == 0
        nib = np.where(even, byte >> 4, byte & 0xF)
        idx = element // 32
        bit = (r_bytes[idx].astype(np.int32) >> (element % 32)) & 1
        value = nib | (bit << 4)
        return value - (16 if bits == 5 else 32)

    raise NotImplementedError(f"bits={bits} append={append} g16={g16}")


def decode_weight(
    q: np.ndarray, r: np.ndarray | None, scales: np.ndarray, rows: int, cols: int, bits: int
) -> np.ndarray:
    """Full float64 weight matrix for one expert: value(row, col) of channel.cuh."""
    k = cols
    elements = np.arange(rows * k, dtype=np.int64)
    codes = channel_code(q, r, elements, k, bits, append=False, g16=False).astype(np.float64)
    codes = codes.reshape(rows, k)

    # `scales` arrives shaped (rows/128, 128 + k): the first 128 columns are
    # the output-channel scales, the remaining k are the input-channel ones.
    # channel.cuh:22-23 indexes them flat, which is the same as this 2-D form.
    row_index = np.arange(rows)
    out_scale = scales[row_index // 128, row_index % 128].astype(np.float64)
    in_scale = scales[row_index[:, None] // 128, 128 + np.arange(k)[None, :]].astype(np.float64)
    return codes * out_scale[:, None] * in_scale


# ------------------------------------------------------------------ projections


def channel_a8_dot(
    weight_codes: np.ndarray, activation: np.ndarray,
    row: int, rows: int, scale_out: np.ndarray, scale_in: np.ndarray,
) -> np.ndarray:
    """channel_a8_dot from channel_a8.cuh, in float64.

    The contraction is not a plain dot product. Each warp computes a dynamic
    RMS threshold of the scaled activation, excludes anything above it (those
    are accumulated exactly in FP32 as "outliers"), quantises the remainder to
    int8 with a single per-assignment scale derived from the peak of the
    kept values, then reports

        (int_accum * scale + outliers) * output_channel_scale

    Args:
        weight_codes: int32 codes shaped (rows_total, k) for the expert.
        activation:   float64 scaled activation vector of length k.
        row:          first output row to accumulate.
        rows:         number of rows to accumulate in one call.
        scale_out:    (rows_total,) output-channel scales.
        scale_in:     (k,) input-channel scales.
    """
    k = activation.shape[0]

    # threshold = 6 * sqrt(energy / K) over the scaled activation
    scaled = activation  # already multiplied by input-channel scales by caller
    energy = float(np.sum(scaled * scaled))
    threshold = 6.0 * np.sqrt(energy / k)

    keep = np.abs(scaled) <= threshold
    peak = float(np.max(np.abs(scaled[keep]))) if keep.any() else 0.0
    scale = max(peak / 127.0, 1e-30)

    codes = np.zeros(k, dtype=np.int64)
    outliers = np.zeros(k, dtype=np.float64)
    ints = np.clip(np.rint(scaled / scale), -127, 127).astype(np.int64)
    codes = np.where(keep, ints, 0)
    outliers = np.where(keep, 0.0, scaled)

    result = np.empty(rows, dtype=np.float64)
    for r in range(rows):
        w = weight_codes[row + r]
        int_accum = float(np.dot(w, codes))
        sparse = float(np.dot(w.astype(np.float64), outliers))
        result[r] = (int_accum * scale + sparse) * scale_out[row + r]
    return result


def moe_gate_up_kernel_path(
    q: np.ndarray, r: np.ndarray | None, co: np.ndarray, signs: np.ndarray | None,
    act_int8: np.ndarray, act_scale: float,
    inter: int, hidden: int, rows_in_block: int = 512,
) -> np.ndarray:
    """Reproduce channel_gu<...> from channel.cuh:150-190, in float64.

    For each output row r in [0, inter):
      a        = signed_h512(act)                      (activation domain)
      g        = sum_c a[c] * value(r,       c)          gate rows
      u        = sum_c a[c] * value(r+inter, c)          up rows
      out[r]   = silu(g) * u

    `value` already folds in the output-channel and input-channel scales
    (channel.cuh:20-23), and the activation scale is applied separately as
    the kernel does through the int8 quantisation.

    NOTE: this is the *exact/infinite-precision* variant, useful as an upper
    bound. The kernel actually runs channel_a8_dot, which drops outliers from
    the int8 contraction; see that function for the faithful reproduction.
    """
    a = signed_h512(act_int8.astype(np.float64), None) if signs is None else         signed_h512(act_int8.astype(np.float64), signs.astype(np.float64))
    a = a * act_scale

    gate = decode_weight(q, r, co, rows_in_block * 2, hidden, bits=4)
    g = gate[:rows_in_block] @ a
    u = gate[rows_in_block : rows_in_block * 2] @ a

    # silu in float64
    sig = 1.0 / (1.0 + np.exp(-g))
    return g * sig * u


def moe_gate_up_oracle(
    q_all: np.ndarray, r_all: np.ndarray | None, co_all: np.ndarray,
    expert_ids: np.ndarray, act: np.ndarray,
    rows: int, cols: int, bits: int,
) -> np.ndarray:
    """Recompute `act` = decode(W) @ act for each routed path, in FP32/FP64.

    `act` is indexed by assignment (token * topk + path).
    Returns float64 array of the same shape as `act`.
    """
    out = np.zeros_like(act, dtype=np.float64)
    n_assignments = act.shape[0]
    for assignment in range(n_assignments):
        expert = int(expert_ids[assignment]) if assignment < expert_ids.shape[0] else 0
        weight = decode_weight(q_all[expert], None if r_all is None else r_all[expert],
                               co_all[expert], rows, cols, bits)
        out[assignment] = weight @ act[assignment].astype(np.float64)
    return out


def main() -> int:
    """Self-check the oracle against a hand-built identity case."""
    print("=== oracle self-check: Hadamard on a constant vector ===")
    rng = np.random.default_rng(0)
    signs = (rng.integers(0, 2, 512) * 2 - 1).astype(np.float64)
    v = np.ones(512)
    out = signed_h512(v, signs)
    # A normalized Hadamard of a constant vector has energy 512, and the
    # transform is its own inverse up to scale, so |out| should be
    # uniform: |out|^2 summed = 512 / 512 = 1 per element only if the
    # input was already white. Just check energy is preserved.
    energy_in = np.sum(v * v)
    energy_out = np.sum(out * out)
    print(f"  in energy  {energy_in}")
    print(f"  out energy {energy_out}")
    print(f"  preserved  {abs(energy_out - energy_in) < 1e-9}")

    print("\n=== oracle self-check: match 1/sqrt(512) * H512 exactly ===")
    h = np.array([[1.0]])
    while h.shape[0] < 512:
        h = np.block([[h, h], [h, -h]])
    reference = (h @ (v * signs)) / np.sqrt(512)
    print(f"  max |oracle - 1/sqrt(512)*H512*(signs*v)| {np.max(np.abs(out - reference)):.3e}")

    print("\n=== oracle self-check: no signs is a genuine passthrough ===")
    # signed_h512_block returns nullptr when signs is null, and the kernel
    # then reads the raw value. So a None mask must not transform at all.
    raw = signed_h512(v, None)
    print(f"  max |oracle(v, None) - v| {np.max(np.abs(raw - v)):.3e}")

    print("\n=== oracle self-check: energy under a signed mask ===")
    # The mask is an orthonormal diagonal, so it must not change energy.
    print(f"  energy preserved {abs(np.sum(out * out) - energy_in) < 1e-9}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
