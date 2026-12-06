#!/usr/bin/env python3
"""QT-01: channel INT8 reference and error accounting.

The converter cannot push a GGUF block codec straight into the native
INT8 channel path: Q8_0 carries one fp16 scale per 32 weights, while the
native contract in the plan's section 3.2 requires

    W[n, k] ~= s_n * R8[n, k]        per-output-channel s_n, signed int8 R8
    Y[m, n]  = a_m * s_n * I32[m, n]

so the per-block scales have to be folded into a per-channel scale, and
the code that survives has to stay inside int8 and keep the reconstruction
within a checked range. This module does that on CPU, in float64, and
reports the error so QT-02's codec search has a baseline to beat.

Everything here is deterministic: no sampling, no seeds, no GPU.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ChannelInt8:
    """A per-output-channel symmetric INT8 representation."""

    codes: np.ndarray      # int8, shape (n, k)
    scales: np.ndarray     # float32, shape (n,)

    def dequantize(self) -> np.ndarray:
        return self.scales[:, None] * self.codes.astype(np.float32)


@dataclass(frozen=True)
class ErrorReport:
    max_abs: float
    rms: float
    relative_frobenius: float
    saturated: int
    n_elements: int

    def __str__(self) -> str:
        return (
            f"max_abs {self.max_abs:.6e}  rms {self.rms:.6e}  "
            f"rel_fro {self.relative_frobenius:.6e}  "
            f"saturated {self.saturated}/{self.n_elements}"
        )


def choose_channel_scale(row: np.ndarray, qmax: int = 127) -> float:
    """maxabs/127, with the plan's zero-row guard."""
    peak = float(np.max(np.abs(row))) if row.size else 0.0
    if peak == 0.0:
        # A fully zero row has no meaningful scale; 1.0 keeps the codes zero
        # and avoids division by zero, which is what the plan specifies.
        return 1.0
    return peak / qmax


def encode_channel_int8(weights: np.ndarray, qmax: int = 127) -> ChannelInt8:
    """Fold per-row data into codes and one scale per output channel.

    This is deliberately the *simple* reference, not an error-minimising
    fit: it is the baseline QT-02 must improve on, and its size is the
    honest upper bound on what per-channel INT8 costs.
    """
    if weights.ndim != 2:
        raise ValueError("expected a 2-D weight matrix")
    n, k = weights.shape
    scales = np.empty(n, dtype=np.float32)
    codes = np.empty((n, k), dtype=np.int8)
    for r in range(n):
        s = choose_channel_scale(weights[r], qmax)
        scales[r] = s
        codes[r] = np.clip(np.rint(weights[r] / s), -qmax, qmax).astype(np.int8)
    return ChannelInt8(codes=codes, scales=scales)


def measure(original: np.ndarray, reconstructed: np.ndarray) -> ErrorReport:
    diff = np.asarray(original, dtype=np.float64) - np.asarray(reconstructed, dtype=np.float64)
    denom = float(np.linalg.norm(original))
    return ErrorReport(
        max_abs=float(np.max(np.abs(diff))),
        rms=float(np.sqrt(np.mean(diff * diff))),
        relative_frobenius=float(np.linalg.norm(diff)) / denom if denom else 0.0,
        saturated=0,
        n_elements=int(diff.size),
    )


def saturation_count(weights: np.ndarray, enc: ChannelInt8, qmax: int = 127) -> int:
    """How many codes sit at the rail, i.e. were clipped rather than rounded."""
    ideal = weights / enc.scales[:, None]
    return int(np.sum(np.abs(ideal) > qmax))


# ------------------------------------------------------------------ int8 contract


def int32_accumulation_bound(k: int, act_max: int = 127, weight_max: int = 127) -> int:
    """Conservative worst case for the int32 accumulator, per the plan.

    The plan requires this be checked for every new geometry rather than
    assumed, so the caller can compare it against 2**31-1.
    """
    return k * abs(act_max) * abs(weight_max)


INT32_MAX = 2**31 - 1


def check_int32_bound(k: int, act_max: int = 127, weight_max: int = 127) -> tuple[int, bool]:
    bound = int32_accumulation_bound(k, act_max, weight_max)
    return bound, bound <= INT32_MAX


# ------------------------------------------------------------------ round-trip


def quantize_dequantize(weights: np.ndarray) -> tuple[ChannelInt8, np.ndarray, ErrorReport, int]:
    enc = encode_channel_int8(weights)
    back = enc.dequantize()
    return enc, back, measure(weights, back), saturation_count(weights, enc)


def main() -> int:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "readers"))
    from gguf_q8 import dequantize, read_gguf_header

    path = sys.argv[1]
    g = read_gguf_header(path)
    import gguf as gg

    official = gg.GGUFReader(str(path))

    def by_name(name: str):
        for t in official.tensors:
            if t.name == name:
                return t
        return None

    print(f"=== channel INT8 round-trip on {path} ===")
    for info in g.tensors:
        if len(info.shape) == 0:
            continue
        values = dequantize(g, info).astype(np.float32)
        # flatten to (rows, -1) for anything with more than 2 dims
        flat = values.reshape(values.shape[0], -1) if values.ndim >= 2 else values.reshape(1, -1)
        enc, back, report, sat = quantize_dequantize(flat)
        print(f"  {info.name:24s} {info.type_name:6s} {flat.shape}  {report}  bpw {info.bpw:.2f}")
        del back

    print("\n=== int32 accumulator bound ===")
    for k in (512, 2048):
        bound, ok = check_int32_bound(k)
        print(f"  K={k:5d}  bound {bound:>12,}  fits int32: {ok}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
