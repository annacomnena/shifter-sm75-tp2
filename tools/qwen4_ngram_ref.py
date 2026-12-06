#!/usr/bin/env python3
"""Qwen4 n-gram (PLE) index rule -- standalone reference, numpy only.

Purpose
-------
This is PLE-01's CPU reference. It reimplements the index computation of
`transformers/models/qwen4_moe/modeling_qwen4_moe.py`
`Qwen4MoeTextNGramEmbedding` without importing transformers or torch, so
the rule can be frozen as a golden fixture and diffed against the official
implementation.

Every rule below is traced to a source line; nothing is inferred.

Source constants (all verified against the shipped checkpoint):
  _MASK64         = modeling_qwen4_moe.py:750
  _SPLITMIX_GAMMA = :751
  _PRIME_1        = :754
  seed default    = configuration_qwen4_moe.py:156   (1234)
  layer_multipliers reproduced bit-exactly -> DECISIONS.md D-023

Index geometry (verified against 64,361 tensor headers):
  ngram_heads          = (ngram_size - 1) * heads_per_ngram = 2 * 8 = 16
  head_dim_per_ngram   = ple_embed_dim // ngram_heads       = 2048 // 16 = 128
  head vocab sizes     = nth primes >= ngram_vocab_size_base
  total rows           = sum(head vocab sizes)  = 160,003,086
  padded rows          = ceil(total/512)*512    = 160,003,584
  shards               = 128, each ceil(total/128) = 1,250,028 rows
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

MASK64 = (1 << 64) - 1
SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
SPLITMIX_M1 = 0xBF58476D1CE4E5B9
SPLITMIX_M2 = 0x94D049BB133111EB
PRIME_1 = 10007
DEFAULT_SEED = 1234


# ---------------------------------------------------------------- splitmix64


def splitmix64(value: int) -> int:
    value = (value + SPLITMIX_GAMMA) & MASK64
    value = ((value ^ (value >> 30)) * SPLITMIX_M1) & MASK64
    value = ((value ^ (value >> 27)) * SPLITMIX_M2) & MASK64
    return (value ^ (value >> 31)) & MASK64


def build_layer_multipliers(
    unigram_vocab_size: int, ngram_size: int, ple_layer_index: int, seed: int = DEFAULT_SEED
) -> list[int]:
    """modeling_qwen4_moe.py:764-776, reproduced verbatim."""
    max_long = (1 << 63) - 1
    multiplier_max = max_long // max(unigram_vocab_size, 1)
    half_bound = max(1, multiplier_max // 2)
    base_seed = seed + PRIME_1 * ple_layer_index
    multipliers = []
    for index in range(ngram_size):
        value = (base_seed + SPLITMIX_GAMMA * (index + 1)) & MASK64
        multipliers.append(2 * (splitmix64(value) % half_bound) + 1)
    return multipliers


# ---------------------------------------------------------------- primes


def is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    divisor = 3
    limit = math.isqrt(value)
    while divisor <= limit:
        if value % divisor == 0:
            return False
        divisor += 2
    return True


def find_nth_prime_after(start: int, count: int) -> int:
    """modeling_qwen4_moe.py:789-794."""
    prime = start
    for _ in range(count):
        prime += 1
        while not is_prime(prime):
            prime += 1
    return prime


# ---------------------------------------------------------------- geometry


@dataclass(frozen=True)
class HeadLayout:
    heads_per_ngram: int
    ngram_heads: int
    head_dim: int
    vocab_sizes: tuple[int, ...]
    offsets: tuple[int, ...]
    total_rows: int
    padded_rows: int
    shards: int
    rows_per_shard: int
    pad_tail_rows: int

    def rows_for_head(self, head_index: int) -> int:
        return self.vocab_sizes[head_index]


def build_head_layout(
    ngram_size: int = 3,
    heads_per_ngram: int = 8,
    ple_embed_dim: int = 2048,
    ngram_vocab_size_base: int = 10_000_000,
    make_ngram_vocab_size_divisible_by: int = 512,
    split_ngram_parts: int = 128,
    ple_layer_index: int = 0,
) -> HeadLayout:
    """modeling_qwen4_moe.py:796-830 + checkpoint geometry."""
    ngram_heads = (ngram_size - 1) * heads_per_ngram
    head_dim = ple_embed_dim // ngram_heads

    sizes: list[int] = []
    offsets: list[int] = []
    total = 0
    for head_idx in range(ngram_heads):
        global_head_idx = ple_layer_index * ngram_heads + head_idx
        size = find_nth_prime_after(ngram_vocab_size_base - 1, global_head_idx + 1)
        sizes.append(size)
        offsets.append(total)
        total += size

    padded = math.ceil(total / make_ngram_vocab_size_divisible_by) * make_ngram_vocab_size_divisible_by
    # Sharding divides the PADDED table, not the raw total. Verified against the
    # checkpoint: 128 shards of 1,250,028 rows give 160,003,584 = padded_rows.
    # Using ceil(total / 128) = 1,250,025 would be off by three rows.
    rows_per_shard = padded // split_ngram_parts
    return HeadLayout(
        heads_per_ngram=heads_per_ngram,
        ngram_heads=ngram_heads,
        head_dim=head_dim,
        vocab_sizes=tuple(sizes),
        offsets=tuple(offsets),
        total_rows=total,
        padded_rows=padded,
        shards=split_ngram_parts,
        rows_per_shard=rows_per_shard,
        pad_tail_rows=padded - total,
    )


# ---------------------------------------------------------------- shifted tokens


def shift_right_ignore_eos(
    token_history: Sequence[int], shift: int, eos_token_id: int, seq_idx: Sequence[int] | None = None
) -> list[int]:
    """modeling_qwen4_moe.py:867-889.

    `token_history` must already carry the `context_len = ngram_size - 1`
    prefix of previous tokens (EOS at a fresh sequence start). `seq_idx`,
    when given, covers only the *new* tokens; the prefix belongs to the
    same segment as the first new token.

    Segment boundaries are EOS positions or packed-sequence boundaries, so
    an n-gram context never crosses either. Positions before the segment
    start become EOS.
    """
    if shift == 0:
        return list(token_history)

    length = len(token_history)
    positions = list(range(length))

    # previous_eos_inclusive = cummax(where(tok==eos, pos, -1)); previous_eos = exclusive
    prev_inclusive = []
    running = -1
    for pos in positions:
        if token_history[pos] == eos_token_id:
            running = pos
        prev_inclusive.append(running)
    previous_eos = [-1] + prev_inclusive[:-1]

    segment_start = [pe + 1 for pe in previous_eos]

    if seq_idx is not None:
        # modeling_qwen4_moe.py:885-888
        #   is_start = F.pad(seq_idx[:,1:] != seq_idx[:,:-1], (seq_len - seq_idx.shape[1] + 1, 0))
        # The pad prepends `length - len(seq_idx) + 1` entries, so the slot just
        # before the first new token is the boundary and all prefix slots are 0.
        prefix_len = length - len(seq_idx)
        is_start = [False] * length
        is_start[prefix_len] = True
        for i in range(1, len(seq_idx)):
            is_start[prefix_len + i] = seq_idx[i] != seq_idx[i - 1]
        packed_start = []
        running = 0
        for pos in positions:
            if is_start[pos]:
                running = pos
            packed_start.append(running)
        segment_start = [max(a, b) for a, b in zip(segment_start, packed_start)]

    out = []
    for pos in positions:
        position_in_segment = pos - segment_start[pos]
        source_position = pos - shift
        if position_in_segment >= shift and source_position >= 0:
            out.append(token_history[source_position])
        else:
            out.append(eos_token_id)
    return out


def build_token_history(
    new_tokens: Sequence[int],
    ngram_size: int,
    eos_token_id: int,
    cached_context: Sequence[int] | None = None,
) -> list[int]:
    """modeling_qwen4_moe.py:856-880 -- prepend the cached context.

    With no cache the prefix is `context_len = ngram_size - 1` EOS tokens.
    """
    context_len = ngram_size - 1
    if cached_context is None:
        prefix = [eos_token_id] * context_len
    else:
        prefix = list(cached_context[-context_len:])
    return prefix + list(new_tokens)


# ---------------------------------------------------------------- index rule


def ngram_ids(
    new_tokens: Sequence[int],
    layout: HeadLayout,
    multipliers: Sequence[int],
    ngram_size: int = 3,
    eos_token_id: int = 248044,
    seq_idx: Sequence[int] | None = None,
    cached_context: Sequence[int] | None = None,
) -> list[list[int]]:
    """modeling_qwen4_moe.py:896-910 -- ids for the *new* tokens only.

    The n-gram context is carried by prepending `ngram_size - 1` previous
    tokens (EOS at a fresh sequence start, or `cached_context` when a cache
    exists). This mirrors the module's `token_history` construction.

    For each n-gram order `ngram` in 2..ngram_size, the ids of a position
    are mixed with `ngram` different multipliers as

        mixed = t0*m[0] XOR t1*m[1] XOR ... XOR t_{k-1}*m[k-1]

    then reduced modulo each of that order's head vocab sizes and shifted
    by the head's global row offset.
    """
    n = len(new_tokens)
    history = build_token_history(new_tokens, ngram_size, eos_token_id, cached_context)
    history_len = len(history)
    history_seq_idx = None
    if seq_idx is not None:
        # seq_idx covers only the new tokens; shift_right handles the prefix.
        history_seq_idx = list(seq_idx)

    shifted = [shift_right_ignore_eos(history, s, eos_token_id, history_seq_idx) for s in range(ngram_size)]

    # Output only the trailing `n` positions, matching `[:, -input_ids.shape[1]:]`
    per_position: list[list[int]] = [[] for _ in range(n)]
    for ngram in range(2, ngram_size + 1):
        start_idx = (ngram - 2) * layout.heads_per_ngram
        end_idx = start_idx + layout.heads_per_ngram
        sizes = layout.vocab_sizes[start_idx:end_idx]
        offsets = layout.offsets[start_idx:end_idx]
        for pos in range(n):
            hpos = history_len - n + pos
            mixed = shifted[0][hpos] * multipliers[0]
            for order in range(1, ngram):
                mixed ^= shifted[order][hpos] * multipliers[order]
            for size, offset in zip(sizes, offsets):
                per_position[pos].append(mixed % size + offset)
    return per_position


def flatten_ids(per_position: Iterable[Sequence[int]]) -> list[int]:
    """modeling_qwen4_moe.py:909 `.flatten(-2)` -- order is position-major."""
    flat: list[int] = []
    for row in per_position:
        flat.extend(row)
    return flat


# ---------------------------------------------------------------- shard mapping


def locate_row(layout: HeadLayout, row: int) -> tuple[int, int]:
    """Map a global embedding row to (shard, row_within_shard)."""
    if row < 0 or row >= layout.padded_rows:
        raise IndexError(f"row {row} outside [0, {layout.padded_rows})")
    return row // layout.rows_per_shard, row % layout.rows_per_shard


def rows_per_head_in_shard(layout: HeadLayout, shard: int) -> list[int]:
    """Per-head row counts inside one shard, for gathering from a shard file."""
    lo = shard * layout.rows_per_shard
    hi = min(lo + layout.rows_per_shard, layout.padded_rows)
    counts = []
    for head_idx, (off, size) in enumerate(zip(layout.offsets, layout.vocab_sizes)):
        start = max(lo, off)
        end = min(hi, off + size)
        counts.append(max(0, end - start))
    return counts


def main() -> int:
    layout = build_head_layout()
    print("=== layout (from config defaults) ===")
    print(f"  ngram_heads      {layout.ngram_heads}   (=(ngram_size-1)*heads_per_ngram)")
    print(f"  head_dim         {layout.head_dim}")
    print(f"  total_rows       {layout.total_rows}")
    print(f"  padded_rows      {layout.padded_rows}")
    print(f"  shards           {layout.shards}")
    print(f"  rows_per_shard   {layout.rows_per_shard}")
    print(f"  pad_tail_rows    {layout.pad_tail_rows}")
    print(f"  first 4 sizes    {layout.vocab_sizes[:4]}")
    print(f"  first 4 offsets  {layout.offsets[:4]}")

    mult = build_layer_multipliers(248320, 3, 0)
    print("\n=== layer_multipliers, layer ple index 0 ===")
    print(f"  {mult}")
    print("  checkpoint:")
    print("  [23703573157769, 20109073645365, 8052911324071]")
    print(f"  MATCH: {mult == [23703573157769, 20109073645365, 8052911324071]}")

    print("\n=== index rule on a toy sequence ===")
    eos = 248044
    seq = [10, 11, 12, 13, 14]
    ids = ngram_ids(seq, layout, mult, eos_token_id=eos)
    for pos, row in enumerate(ids):
        print(f"  pos {pos} token {seq[pos]:>6}  -> {row}")
        print(f"        head order: {[f'h{i}' for i in range(layout.ngram_heads)]}")
    print(f"  flattened length {len(flatten_ids(ids))}  (= T * ngram_heads)")

    print("\n=== EOS resets the n-gram context ===")
    seq2 = [10, 11, eos, 20, 21]
    ids2 = ngram_ids(seq2, layout, mult, eos_token_id=eos)
    for pos, row in enumerate(ids2):
        print(f"  pos {pos} token {seq2[pos]:>6}  -> {row}")

    print("\n=== shard mapping ===")
    last = layout.total_rows - 1
    for row in (0, layout.rows_per_shard - 1, layout.rows_per_shard, last, layout.padded_rows - 1):
        shard, within = locate_row(layout, row)
        print(f"  row {row:>10} -> shard {shard:>3}, offset {within}")

    print("\n=== shard 0 head occupancy (first 4 heads) ===")
    occ = rows_per_head_in_shard(layout, 0)
    print(f"  {occ[:4]}  sum={sum(occ)}  rows_per_shard={layout.rows_per_shard}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
