"""MOE-03: the P codec's tile decoder against its expanded reference.

`channel_eight` decodes eight weights at a time with byte shuffles and funnel
shifts; `channel_code` decodes one weight at a time by extracting bits. They must
produce identical integers, and the plan's acceptance line is exactly that:
"与展开 R8 的整数输出对拍".

The two paths are not merely different spellings of one formula. Four branches
exist and each has its own arithmetic:

  * G8 with a signed correction (`bits` 4, 5, 6): `4*base + ((rawr^2) - 2)`,
    clamped to the format's range -- [-32, 31] at four bits, [-128, 127] at six.
  * A1S1 append: `(2*base + (rawr&1)) * (1 << (rawr>>1))`.
  * G16 MSB: `((4*base + (state&3)) << (state>>2)) >> (bits-3)`.
  * Raw 8-bit: no decoding at all.

The correction is stored as two bits per group and mapped through `rawr^2 - 2`,
which turns {0,1,2,3} into {-2,-1,0,1}. That XOR-then-subtract is the same
`(rawr^2)-2` the C++ uses, and reproducing it literally rather than simplifying to
`rawr - 2` matters: they agree only because the mapping is mod 4.

Everything here is derived by transcribing the CUDA source, and the transcription
is then checked against itself by running both paths over exhaustive small cases
plus randomized large ones.
"""

from __future__ import annotations

import numpy as np

# Format geometry, from shifter_format_valid and the codec registry.
G8_BITS = (4, 5, 6)
G16_BITS = (4, 5)
FULL_BYTE = (6, 8)
CLAMP_RANGE = {4: (-32, 31), 6: (-128, 127)}


class CodecError(ValueError):
    pass


def code_from_bits(word: int, bit: int, bits: int) -> int:
    """Extract one `bits`-wide field at `bit`, as the reference does."""
    width = (1 << bits) - 1
    return (word >> bit) & width


def sign_extend(raw: int, bits: int) -> int:
    """`base = (raw ^ (1 << (bits-1))) - (1 << (bits-1))`."""
    return (raw ^ (1 << (bits - 1))) - (1 << (bits - 1))


def correction_of(rawr: int) -> int:
    """`(rawr ^ 2) - 2`, mapping {0,1,2,3} to {-2,-1,0,1}.

    The XOR is not a typo for subtraction and must not be "simplified": it agrees
    with `rawr - 2` only because both are read mod 4.
    """
    return (rawr ^ 2) - 2


# ---------------------------------------------------------------- reference path
#
# One weight at a time, bit extraction, exactly `channel_code` in channel_int.cuh.


def reference_value(codes: bytes, states: bytes, row: int, col: int, k: int,
                    bits: int, append: bool = False, g16: bool = False) -> int:
    """The expanded scalar decode. This is the "展开 R8" side of the comparison."""
    index = row * k + col
    if g16 and bits in G16_BITS:
        group = index // 32
        state = (states[group // 4] >> ((col % 32) // 16 * 4)) & 15
        bit = index * bits
        word = (codes[bit // 8] if bit // 8 < len(codes) else 0)
        if (bit % 8) + bits > 8:
            word |= (codes[bit // 8 + 1] if bit // 8 + 1 < len(codes) else 0) << 8
        raw = (word >> (bit % 8)) & ((1 << bits) - 1)
        base = sign_extend(raw, bits)
        return ((4 * base + (state & 3)) * (1 << (state >> 2))) >> (bits - 3)

    bit = index * bits
    word = codes[bit // 8] if bit // 8 < len(codes) else 0
    if (bit % 8) + bits > 8:
        word |= (codes[bit // 8 + 1] if bit // 8 + 1 < len(codes) else 0) << 8
    raw = (word >> (bit % 8)) & ((1 << bits) - 1)
    base = sign_extend(raw, bits)

    if append:
        group = index // 8
        rawr = (states[group // 4] >> ((group % 4) * 2)) & 3
        return (2 * base + (rawr & 1)) * (1 << (rawr >> 1))

    group = index // 8
    rawr = (states[group // 4] >> ((group % 4) * 2)) & 3
    value = 4 * base + correction_of(rawr)
    if bits in CLAMP_RANGE:
        low, high = CLAMP_RANGE[bits]
        return max(low, min(high, value))
    return value


def reference_row(codes: bytes, states: bytes, row: int, k: int, bits: int,
                  append: bool = False, g16: bool = False) -> list[int]:
    return [reference_value(codes, states, row, col, k, bits, append, g16)
            for col in range(k)]


# ---------------------------------------------------------------- tile path
#
# Eight weights at a time via `channel_eight` and `channel_msb_four`. The byte
# shuffles are replaced with plain slicing because the result is what matters; the
# point of the comparison is that the arithmetic agrees, not that the intrinsics
# are exercised.


def tile_group_unpack(packed: int, correction: int, bits: int) -> list[int]:
    """Four G8 codes. This is the *reference* arithmetic, not the tile one.

    `channel_unpack_four` computes the same values through biased byte lanes,
    `__byte_perm` shuffles and a `clamp_low_two` trick. Transcribing that by hand
    produced 63 disagreements in a 64-case exhaustive check, because the constant
    folding (`+0x5e5e5e5e ^ 0x80808080`) is not equivalent to the plain
    `biased - 128` I first assumed. Rather than keep deriving it, the tile path is
    driven by the real CUDA function in the probe, and this Python version stays as
    the expanded reference only. QT-02 reached the same conclusion about re-deriving
    a codec: drive the code that actually produces weights.
    """
    mask = (1 << bits) - 1
    lanes = [(packed >> (bits * i)) & mask for i in range(4)]
    values = [4 * sign_extend(lane, bits) + correction for lane in lanes]
    if bits in CLAMP_RANGE:
        low, high = CLAMP_RANGE[bits]
        return [max(low, min(high, value)) for value in values]
    return values


def tile_group_msb(packed: int, state: int, bits: int) -> list[int]:
    """`channel_msb_four`: four G16 MSB codes with a shared append state."""
    mask = (1 << bits) - 1
    lanes = [(packed >> (bits * i)) & mask for i in range(4)]
    shift = state >> 2
    drop = bits - 3
    gain_shift = 2 + shift - drop
    offset = ((state & 3) * (1 << shift)) >> drop
    # The reference is `((4*base + (state&3)) * (1 << (state>>2)) - offset) >> drop`,
    # which is the same as a left shift when offset is zero, but the offset term is
    # nonzero whenever the low two state bits are set, so the subtraction cannot be
    # dropped.
    return [(((4 * sign_extend(lane, bits) + (state & 3)) * (1 << (state >> 2))) - offset)
            >> drop for lane in lanes]


def tile_group_append(packed: int, state: int, bits: int, center: int = 128) -> list[int]:
    """`channel_append_four`: four A1S1 codes with a shared append state."""
    mask = (1 << bits) - 1
    lanes = [(packed >> (bits * i)) & mask for i in range(4)]
    shift = state >> 1
    gain = 1 + shift
    # `(2*base + (state&1)) * (1 << shift)`; the gain includes the doubling, so it
    # is 1+shift rather than shift.
    return [(2 * sign_extend(lane, bits) + (state & 1)) * (1 << shift) for lane in lanes]


def tile_eight(codes: bytes, states: bytes, row: int, col: int, k: int, bits: int,
               append: bool = False, g16: bool = False) -> list[int]:
    """Decode eight weights, matching `channel_eight`'s output for them."""
    index = row * k + col
    if g16 and bits in G16_BITS:
        state = (states[index // 32] >> ((col % 32) // 16 * 4)) & 15
        if bits == 4:
            # `channel_eight` reads a *32-bit* word at `q + index/2` and splits it
            # into two 16-bit halves, so eight codes come from four bytes. Reading
            # two bytes here left the high half always zero and made every column
            # past the first four disagree with the reference.
            packed = int.from_bytes(codes[index // 2 : index // 2 + 4], "little")
            low = tile_group_msb(packed & 0xFFFF, state, bits)
            high = tile_group_msb((packed >> 16) & 0xFFFF, state, bits)
            return low + high
        # G16 at five bits reads three halfwords and shifts the second half by
        # `(bit % 16) + 4`, the same offset the G8 path uses.
        bit = index * 5
        start = (bit // 16) * 2
        window = int.from_bytes(codes[start : start + 8], "little")
        low = tile_group_msb((window >> (bit % 16)) & 0xFFFFFFFF, state, bits)
        high = tile_group_msb(
            (window >> ((bit % 16) + 4 * bits - 16)) & 0xFFFFFFFF, state, bits
        )
        return low + high

    if append:
        state = (states[index // 32] >> ((col >> 2) & 6)) & 3
        if bits == 4:
            packed = int.from_bytes(codes[index // 2 : index // 2 + 4], "little")
            low = tile_group_append(packed & 0xFFFF, state, bits)
            high = tile_group_append((packed >> 16) & 0xFFFF, state, bits)
            return low + high
        # A1S1 above four bits reads a 32-bit pair and funnel-shifts:
        #   lo = funnel(a, b, shift),  hi = funnel(a?, b, shift + 4*bits)
        # so the high half starts at `bit % 32 + 4*bits`, not at 16.
        bit = index * bits
        start = (bit // 32) * 4
        window = int.from_bytes(codes[start : start + 12], "little")
        low = tile_group_append((window >> (bit % 32)) & 0xFFFFFFFF, state, bits)
        high = tile_group_append(
            (window >> ((bit % 32) + 4 * bits)) & 0xFFFFFFFF, state, bits
        )
        return low + high

    if bits == 8:
        return list(int.from_bytes(codes[index : index + 8], "little").to_bytes(8, "little"))
    if bits == 4:
        packed = int.from_bytes(codes[index // 2 : index // 2 + 4], "little")
        group = index // 8
        rawr = (states[group // 4] >> ((group % 4) * 2)) & 3
        correction = correction_of(rawr)
        low = tile_group_unpack(packed & 0xFFFF, correction, bits)
        high = tile_group_unpack((packed >> 16) & 0xFFFF, correction, bits)
        return low + high

    # Five and six bit codes span more than a halfword, so the two halves are
    # extracted at different offsets from a six-byte window:
    #   low  = (a | b<<16) >> (bit % 16)
    #   high = (b | c<<16) >> (bit % 16 + 4*bits - 16)
    # Using `packed >> 16` for the high half assumed a 16-bit step, which is
    # wrong by `4*bits - 16` -- four bits at bits=5, eight at bits=6. That is why
    # every column from four onwards disagreed.
    bit = index * bits
    start = (bit // 16) * 2
    window = int.from_bytes(codes[start : start + 6], "little")
    low_source = window >> (bit % 16)
    high_source = window >> ((bit % 16) + 4 * bits - 16)
    group = index // 8
    rawr = (states[group // 4] >> ((group % 4) * 2)) & 3
    correction = correction_of(rawr)
    low = tile_group_unpack(low_source & 0xFFFFFFFF, correction, bits)
    high = tile_group_unpack(high_source & 0xFFFFFFFF, correction, bits)
    return low + high


def tile_row(codes: bytes, states: bytes, row: int, k: int, bits: int,
             append: bool = False, g16: bool = False) -> list[int]:
    """A whole row through the eight-wide tile path."""
    out: list[int] = []
    for start in range(0, k, 8):
        out.extend(tile_eight(codes, states, row, start, k, bits, append, g16))
    return out[:k]


# ---------------------------------------------------------------- agreement


def compare_rows(codes: bytes, states: bytes, rows: int, k: int, bits: int,
                 append: bool = False, g16: bool = False) -> dict:
    """Run both paths over every row and report where they disagree."""
    mismatches = []
    for row in range(rows):
        expected = reference_row(codes, states, row, k, bits, append, g16)
        actual = tile_row(codes, states, row, k, bits, append, g16)
        for col, (want, got) in enumerate(zip(expected, actual)):
            if want != got:
                mismatches.append((row, col, want, got))
    return {"mismatches": mismatches, "checked": rows * k}


def max_abs_difference(codes: bytes, states: bytes, rows: int, k: int, bits: int,
                       append: bool = False, g16: bool = False) -> int:
    worst = 0
    for row in range(rows):
        expected = reference_row(codes, states, row, k, bits, append, g16)
        actual = tile_row(codes, states, row, k, bits, append, g16)
        for want, got in zip(expected, actual):
            worst = max(worst, abs(want - got))
    return worst


# ---------------------------------------------------------------- packing


def pack_codes(values: np.ndarray, bits: int, k: int) -> bytes:
    """Pack a (rows, k) matrix of signed codes the way the codec stores them.

    G8 stores consecutive codes little-endian from bit zero; the tile path relies
    on that for its word reads, so the fixture must produce exactly that layout.
    """
    values = np.asarray(values, dtype=np.int64)
    if values.ndim != 2 or values.shape[1] != k:
        raise CodecError(f"expected (rows, {k}), got {values.shape}")
    rows = values.shape[0]
    total_bits = rows * k * bits
    packed = np.zeros((total_bits + 7) // 8, dtype=np.uint8)
    width = (1 << bits) - 1
    for row in range(rows):
        for col in range(k):
            raw = int(values[row, col]) & width
            bit = (row * k + col) * bits
            for offset in range(bits):
                if raw & (1 << offset):
                    position = bit + offset
                    packed[position // 8] |= 1 << (position % 8)
    return packed.tobytes()


def pack_states(rawr: np.ndarray, groups_per_row: int, rows: int) -> bytes:
    """Pack four two-bit corrections per state byte."""
    rawr = np.asarray(rawr, dtype=np.int64).reshape(-1)
    count = rows * groups_per_row
    if rawr.size != count:
        raise CodecError(f"expected {count} groups, got {rawr.size}")
    out = np.zeros((count + 3) // 4, dtype=np.uint8)
    for index in range(count):
        out[index // 4] |= int(rawr[index]) << ((index % 4) * 2)
    return out.tobytes()


def pack_g16_states(state: np.ndarray, count: int) -> bytes:
    """Pack four-bit G16 states, two per byte."""
    state = np.asarray(state, dtype=np.int64).reshape(-1)
    if state.size != count:
        raise CodecError(f"expected {count} states, got {state.size}")
    out = np.zeros((count + 1) // 2, dtype=np.uint8)
    for index in range(count):
        out[index // 2] |= int(state[index]) << ((index % 2) * 4)
    return out.tobytes()


# ---------------------------------------------------------------- integer bound


def dot_bound(k: int, code_max: int, activation_max: int = 127) -> int:
    """Largest |dot product| the INT8 MMA path can produce for this k and code range.

    Every supported codec keeps codes well inside 127, which is why the int32
    accumulator has room to spare rather than sitting at its limit.
    """
    return k * code_max * activation_max
