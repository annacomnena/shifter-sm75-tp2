#!/usr/bin/env python3
"""QT-02: Progressive W4/W5 + W8 encoder/decoder on the real codec contract.

The first version of this file invented a `d`/`z` parameterisation and produced
numbers that happened to look reasonable. Then reading
`components/shifter-quant/src/core.cpp` showed the actual format is
block floating point, not a per-group step and zero point:

    value = (q * 2^append_bits + (state & mask)) * 2^(state >> append_bits)
    value = value / 2^drop_lsb_bits        (signed division, round away from zero)
    value = clamp(value, clamp_min, clamp_max)   when `saturate`

`q` is the signed base field, and `state` is a per-group integer whose
top bits are an exponent and whose low `append_bits` are a mantissa offset. That
is what the codec registry calls `sq4-g8-a1s1-v1`: base 4 bits, one append bit,
one shift bit, group of 8. So a group of 8 weights carries 8*4 + 2 = 34 bits,
which is 4.25 bits per weight, exactly the "+0.25 bpw for group 8" that the plan
predicted. SQ5 is 8*5 + 2 = 42 bits, or 5.25 bpw.

This module therefore does not reimplement the codec. It drives the real one
through `shifter_quant.quantize()`, decodes through the real decoder, and reports
the true cost including metadata and channel scales. Inventing a parallel format
was the wrong move; the numbers below come from the code that will actually
produce the weights.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_SHIFTER_QUANT = Path(__file__).resolve().parents[3] / "components" / "shifter-quant" / "python"
if str(_SHIFTER_QUANT) not in sys.path:
    sys.path.insert(0, str(_SHIFTER_QUANT))

from shifter_quant import _binding as B  # noqa: E402
from shifter_quant import quantization as Q  # noqa: E402

INT8_MIN = -127
INT8_MAX = 127

# codec name -> (base bits, group size, group metadata bits)
CODECS = {
    "sq4-g8-a1s1-v1": (4, 8, 2),
    "sq5-g8-a1s1-v1": (5, 8, 2),
    "sq4-g16-a2s2-msb-v1": (4, 16, 4),
    "sq5-g16-a2s2-msb-v1": (5, 16, 4),
    "int8-channel-v1": (8, 1, 0),
}


@dataclass(frozen=True)
class Cost:
    codec: str
    bits: int
    group_size: int
    group_bits: int
    k: int

    def bpw(self) -> float:
        """Real bits per weight: codes, group metadata, and the bf16 scale."""
        return self.bits + self.group_bits / self.group_size + 16.0 / self.k

    def payload_bytes(self, n: int) -> int:
        """Bytes for an (n, k) matrix, counting the per-row scale."""
        total_bits = n * (self.bits * self.k + self.group_bits * (self.k // self.group_size))
        return total_bits // 8 + 2 * n


def describe(codec: str, k: int) -> Cost:
    if codec not in CODECS:
        raise ValueError(f"unknown codec {codec}; known: {sorted(CODECS)}")
    bits, gs, gqb = CODECS[codec]
    return Cost(codec=codec, bits=bits, group_size=gs, group_bits=gqb, k=k)


def encode(weights: np.ndarray, codec: str = "sq4-g8-a1s1-v1", **kwargs):
    """Quantise with the repository codec. Deterministic for a fixed config."""
    return Q.quantize(weights, codec=codec, **kwargs)


def decode(quantized) -> np.ndarray:
    return quantized.dequantize()


# ------------------------------------------------------------------ range contract


def int32_bound(k: int, act_max: int = 127, weight_max: int = 127) -> int:
    return k * abs(act_max) * abs(weight_max)


INT32_MAX = 2**31 - 1


def check_int32(k: int, act_max: int = 127, weight_max: int = 127) -> tuple[int, bool]:
    b = int32_bound(k, act_max, weight_max)
    return b, b <= INT32_MAX


def decoded_operand_range(quantized) -> tuple[int, int]:
    """Range of the decoded integer operand, i.e. `decode_operands()`.

    The plan requires the range be checked rather than assumed, so the encoder
    surfaces it for every geometry. Note this is the *decoded* operand and can
    exceed the raw base field: sq4 stores a signed 4-bit code plus a per-group
    2-bit state, so the reconstructed integer spans [-32, 30] rather than
    [-8, 7]. The MMA consumes that reconstructed value, so this is the range
    that has to fit the hardware contract.
    """
    ops = np.asarray(quantized.decode_operands())
    return int(ops.min()), int(ops.max())


def check_int8(quantized) -> tuple[bool, tuple[int, int]]:
    lo, hi = decoded_operand_range(quantized)
    return (INT8_MIN <= lo <= INT8_MAX and INT8_MIN <= hi <= INT8_MAX), (lo, hi)


# ------------------------------------------------------------------ round-trip


@dataclass(frozen=True)
class RoundTrip:
    codec: str
    rel_fro: float
    max_abs: float
    bpw: float
    operand_lo: int
    operand_hi: int
    int8_ok: bool

    def __str__(self) -> str:
        return (
            f"{self.codec:24s} rel_fro {self.rel_fro:.4e}  max_abs {self.max_abs:.4e}  "
            f"bpw {self.bpw:.4f}  operand [{self.operand_lo:4d},{self.operand_hi:4d}]  "
            f"int8 {'ok' if self.int8_ok else 'OUT OF RANGE'}"
        )


def round_trip(weights: np.ndarray, codec: str = "sq4-g8-a1s1-v1", **kwargs) -> RoundTrip:
    w = np.asarray(weights, dtype=np.float32)
    q = encode(w, codec=codec, **kwargs)
    back = decode(q).reshape(w.shape)
    diff = w - back
    c = describe(codec, w.shape[-1])
    ok, (lo, hi) = check_int8(q)
    return RoundTrip(
        codec=codec,
        rel_fro=float(np.linalg.norm(diff)) / float(np.linalg.norm(w)),
        max_abs=float(np.max(np.abs(diff))),
        bpw=c.bpw(),
        operand_lo=lo,
        operand_hi=hi,
        int8_ok=ok,
    )


def main() -> int:
    rng = np.random.default_rng(2024)
    print("=== QT-02 round-trip on the repository codec ===")
    print("weights: gaussian sigma=0.02, K=2048, 64 rows, no rotation (raw fit)\n")
    n, k = 64, 2048
    w = (rng.normal(size=(n, k)) * 0.02).astype(np.float32)

    for codec in ("sq4-g8-a1s1-v1", "sq5-g8-a1s1-v1", "int8-channel-v1"):
        rt = round_trip(w, codec=codec, rotation=False, iterations=3, chunk_rows=16)
        print("  " + str(rt))

    print("\n=== real bits per weight (metadata counted, not assumed) ===")
    print(f"{'codec':>22}{'codes':>8}{'meta grp':>10}{'scale':>8}{'bpw':>9}{'bytes@(256,2048)':>20}")
    for codec in CODECS:
        c = describe(codec, 2048)
        print(f"{codec:>22}{c.bits:>8}{f'{c.group_bits}/{c.group_size}':>10}"
              f"{16.0 / c.k:>8.3f}{c.bpw():>9.4f}{c.payload_bytes(256):>20,}")

    print("\n=== int32 accumulator bound ===")
    for kk in (512, 2048):
        b, ok = check_int32(kk)
        print(f"  K={kk:5d}  bound {b:>12,}  fits int32: {ok}")

    print("\n=== determinism (same input twice) ===")
    # codes() returns (codes, groups); calling the attribute was a previous
    # bug in this file's own self-check, which compared two bound methods.
    for codec in ("sq4-g8-a1s1-v1", "sq5-g8-a1s1-v1"):
        a = encode(w, codec=codec, rotation=False, iterations=3, chunk_rows=16)
        b = encode(w, codec=codec, rotation=False, iterations=3, chunk_rows=16)
        ca, ga = a.codes()
        cb, gb = b.codes()
        same = bool(np.array_equal(ca, cb) and np.array_equal(ga, gb))
        print(f"  {codec:22s} codes+groups bit-identical: {same}  "
              f"code [{ca.min()},{ca.max()}] group [{ga.min()},{ga.max()}]")

    print("\n=== real bpw measured from the emitted tensors ===")
    n, k = 64, 2048
    for codec in ("sq4-g8-a1s1-v1", "sq5-g8-a1s1-v1", "int8-channel-v1"):
        # CODECS is (base bits, group size, group metadata bits); unpacking it in
        # the wrong order here previously reported 5.0078 bpw for SQ4, using the
        # group size of 8 as if it were a bit count.
        bits, group_size, md_bits = CODECS[codec]
        q = encode(w, codec=codec, rotation=False, iterations=3, chunk_rows=16)
        codes_arr, groups_arr = q.codes()
        code_bits = int(bits) * codes_arr.size
        group_bits = int(md_bits) * groups_arr.size
        scale_bits = 16 * n
        total = code_bits + group_bits + scale_bits
        observed_group = groups_arr.size * int(md_bits) / (n * k)
        print(f"  {codec:22s} {total:>9,} bits  bpw {total / (n * k):.4f}"
              f"  (codes {code_bits:,} + grp {group_bits:,} + scale {scale_bits:,})")
        # A codec with no group metadata reports zero group columns, so the
        # group size has to come from the codec table rather than by dividing.
        if groups_arr.shape[1]:
            detail = f"groups {groups_arr.shape} -> group size {k // groups_arr.shape[1]}"
        else:
            detail = f"groups {groups_arr.shape} -> per-weight codec, no metadata"
        print(f"  {'':22s} {detail}, metadata {observed_group:.3f} bpw")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
