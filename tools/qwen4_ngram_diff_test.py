#!/usr/bin/env python3
"""PLE-01 differential test: standalone reference vs official implementation.

The ground truth is `Qwen4MoeTextNGramEmbedding` from transformers
5.26.0 (`transformers/models/qwen4_moe/modeling_qwen4_moe.py`), running on
CPU with a shrunken config so the table fits in memory.

`tools/qwen4_ngram_ref.py` is the standalone numpy/Python version that has
no transformers dependency and is what the CUDA kernel will be checked
against. If these two disagree, the standalone one is wrong.

Cases covered:
  1. layer_multipliers bit-exactness across several ple_layer_index values
  2. head vocab sizes and row offsets
  3. n-gram ids for a plain sequence, with and without EOS
  4. n-gram ids under token packing (seq_idx present)
  5. shard/row mapping consistency with the real 128-shard geometry
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwen4_ngram_ref as ref  # noqa: E402

from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig  # noqa: E402
from transformers.models.qwen4_moe.modeling_qwen4_moe import (  # noqa: E402
    Qwen4MoeTextNGramEmbedding,
)

FAILURES: list[str] = []


def check(name: str, got, want) -> None:
    ok = got == want
    print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    if not ok:
        print(f"        got  {got}")
        print(f"        want {want}")
        FAILURES.append(name)


def small_config(**overrides) -> Qwen4MoeTextConfig:
    """A config whose n-gram table is small enough to instantiate on CPU.

    Geometry is kept structurally identical: 3-gram, 8 heads per n-gram,
    so 16 heads and head_dim = ple_embed_dim // 16.
    """
    base = dict(
        vocab_size=256,
        hidden_size=32,
        ngram_size=3,
        heads_per_ngram=8,
        ple_embed_dim=128,           # -> head_dim 8
        ngram_vocab_size_base=97,    # small primes, keeps the table tiny
        make_ngram_vocab_size_divisible_by=16,
        seed=1234,
        eos_token_id=250,
    )
    base.update(overrides)
    return Qwen4MoeTextConfig(**base)


# ------------------------------------------------------------------ case 1


def case_layer_multipliers() -> None:
    print("\n[1] layer_multipliers")
    cfg = small_config()
    for ple_layer_index in (0, 1, 2):
        module = Qwen4MoeTextNGramEmbedding(cfg, cfg.ple_embed_dim, layer_idx=1, ple_layer_index=ple_layer_index)
        official = module.layer_multipliers.tolist()
        ours = ref.build_layer_multipliers(cfg.vocab_size, cfg.ngram_size, ple_layer_index, cfg.seed)
        check(f"layer_multipliers ple_layer_index={ple_layer_index}", ours, official)

    # The real model: vocab 248320, ngram_size 3, ple_layer_index 0, seed 1234
    ours = ref.build_layer_multipliers(248320, 3, 0, 1234)
    checkpoint = [23703573157769, 20109073645365, 8052911324071]
    check("real-model multipliers vs checkpoint", ours, checkpoint)


# ------------------------------------------------------------------ case 2


def case_head_layout() -> None:
    print("\n[2] head vocab sizes and offsets")
    cfg = small_config()
    module = Qwen4MoeTextNGramEmbedding(cfg, cfg.ple_embed_dim, layer_idx=1, ple_layer_index=0)
    official_sizes = module.ngram_heads_vocab_sizes.tolist()
    official_offsets = module.ngram_heads_offsets.tolist()

    layout = ref.build_head_layout(
        ngram_size=cfg.ngram_size,
        heads_per_ngram=cfg.heads_per_ngram,
        ple_embed_dim=cfg.ple_embed_dim,
        ngram_vocab_size_base=cfg.ngram_vocab_size_base,
        make_ngram_vocab_size_divisible_by=cfg.make_ngram_vocab_size_divisible_by,
        split_ngram_parts=128,
        ple_layer_index=0,
    )
    check("ngram_heads", layout.ngram_heads, module.ngram_heads)
    check("vocab_sizes", list(layout.vocab_sizes), official_sizes)
    check("offsets", list(layout.offsets), official_offsets)
    check("total_rows", layout.total_rows, module.total_vocab_size)
    check("padded_rows", layout.padded_rows, module.ngram_embedding.weight.shape[0])
    check("head_dim", layout.head_dim, module.ngram_embedding.weight.shape[1])


# ------------------------------------------------------------------ case 3


def compare_ids(cfg, token_ids: list[int], seq_idx: list[int] | None = None, label: str = "") -> None:
    module = Qwen4MoeTextNGramEmbedding(cfg, cfg.ple_embed_dim, layer_idx=1, ple_layer_index=0)
    module.eval()

    tokens = torch.tensor([token_ids], dtype=torch.long)
    kwargs = {}
    if seq_idx is not None:
        kwargs["seq_idx"] = torch.tensor([seq_idx], dtype=torch.long)

    with torch.no_grad():
        embeddings = module(tokens, cache=None, **kwargs)

    length = len(token_ids)
    ours_per_pos = ref.ngram_ids(
        token_ids,
        ref.build_head_layout(
            ngram_size=cfg.ngram_size,
            heads_per_ngram=cfg.heads_per_ngram,
            ple_embed_dim=cfg.ple_embed_dim,
            ngram_vocab_size_base=cfg.ngram_vocab_size_base,
            make_ngram_vocab_size_divisible_by=cfg.make_ngram_vocab_size_divisible_by,
            split_ngram_parts=128,
        ),
        ref.build_layer_multipliers(cfg.vocab_size, cfg.ngram_size, 0, cfg.seed),
        ngram_size=cfg.ngram_size,
        eos_token_id=cfg.eos_token_id,
        seq_idx=seq_idx,
    )

    # Official returns the flattened embedding; recompute its ids by re-running
    # the same internal steps so we compare ids, not floats. The module builds
    # `token_history = cat([previous_context, input_ids])` with a context_len
    # prefix of EOS when there is no cache, so the shift must see that prefix.
    context_len = module.context_len
    previous_context = torch.full((1, context_len), cfg.eos_token_id, dtype=torch.long)
    token_history = torch.cat([previous_context, tokens], dim=-1)
    shifted = [module._shift_right_ignore_eos(token_history, s, **kwargs)[0].tolist() for s in range(cfg.ngram_size)]
    history_len = token_history.shape[1]
    official_ids: list[list[int]] = [[] for _ in range(length)]
    for ngram in range(2, cfg.ngram_size + 1):
        start_idx = (ngram - 2) * module.heads_per_ngram
        end_idx = start_idx + module.heads_per_ngram
        mixed = torch.tensor(shifted[0], dtype=torch.long) * int(module.layer_multipliers[0])
        for position in range(1, ngram):
            mixed = torch.bitwise_xor(mixed, torch.tensor(shifted[position], dtype=torch.long) * int(module.layer_multipliers[position]))
        sizes = module.ngram_heads_vocab_sizes[start_idx:end_idx]
        offsets = module.ngram_heads_offsets[start_idx:end_idx]
        ids = torch.remainder(mixed.unsqueeze(-1), sizes.view(1, -1)) + offsets.view(1, -1)
        for pos in range(length):
            official_ids[pos].extend(ids[history_len - length + pos].tolist())

    check(f"ngram ids {label}", ref.flatten_ids(ours_per_pos), ref.flatten_ids(official_ids))
    check(f"embedding shape {label}", list(embeddings.shape), [1, length, cfg.ple_embed_dim])


def case_plain_sequence() -> None:
    print("\n[3] n-gram ids, plain sequence")
    cfg = small_config()
    compare_ids(cfg, [10, 11, 12, 13, 14], label="plain")
    compare_ids(cfg, [10, 11, cfg.eos_token_id, 20, 21], label="with-eos")
    compare_ids(cfg, [7], label="single-token")


# ------------------------------------------------------------------ case 4


def case_chunked_continuity() -> None:
    """Two chunks fed sequentially must give the same ids as one shot.

    This is the property PLE-02/PLE-03 and Q4-02 depend on: the n-gram
    context carried across a chunk boundary is exactly the last
    `context_len` tokens.
    """
    print("\n[6] chunked continuity vs single shot")
    cfg = small_config()
    tokens = [10, 11, 12, 13, 14, 15, 16, 17]

    # one shot
    whole = ref.flatten_ids(
        ref.ngram_ids(
            tokens,
            ref.build_head_layout(
                ngram_size=cfg.ngram_size,
                heads_per_ngram=cfg.heads_per_ngram,
                ple_embed_dim=cfg.ple_embed_dim,
                ngram_vocab_size_base=cfg.ngram_vocab_size_base,
                make_ngram_vocab_size_divisible_by=cfg.make_ngram_vocab_size_divisible_by,
                split_ngram_parts=128,
            ),
            ref.build_layer_multipliers(cfg.vocab_size, cfg.ngram_size, 0, cfg.seed),
            ngram_size=cfg.ngram_size,
            eos_token_id=cfg.eos_token_id,
        )
    )

    layout = ref.build_head_layout(
        ngram_size=cfg.ngram_size,
        heads_per_ngram=cfg.heads_per_ngram,
        ple_embed_dim=cfg.ple_embed_dim,
        ngram_vocab_size_base=cfg.ngram_vocab_size_base,
        make_ngram_vocab_size_divisible_by=cfg.make_ngram_vocab_size_divisible_by,
        split_ngram_parts=128,
    )
    mult = ref.build_layer_multipliers(cfg.vocab_size, cfg.ngram_size, 0, cfg.seed)

    for split in (2, 4, 6):
        first, second = tokens[:split], tokens[split:]
        ctx = first[-cfg.ngram_size + 1 :]
        part_a = ref.flatten_ids(
            ref.ngram_ids(first, layout, mult, ngram_size=cfg.ngram_size, eos_token_id=cfg.eos_token_id)
        )
        part_b = ref.flatten_ids(
            ref.ngram_ids(
                second, layout, mult, ngram_size=cfg.ngram_size, eos_token_id=cfg.eos_token_id, cached_context=ctx
            )
        )
        check(f"chunked at {split} matches single shot", part_a + part_b, whole)


def case_packed() -> None:
    print("\n[4] n-gram ids under token packing")
    cfg = small_config()
    # Two packed sequences: [10,11] then [20,21,22]
    compare_ids(cfg, [10, 11, 20, 21, 22], seq_idx=[0, 0, 1, 1, 1], label="packed two seqs")


# ------------------------------------------------------------------ case 5


def case_real_shards() -> None:
    print("\n[5] real 128-shard geometry")
    layout = ref.build_head_layout()
    check("total_rows == 160003086", layout.total_rows, 160003086)
    check("padded_rows == 160003584", layout.padded_rows, 160003584)
    check("rows_per_shard == 1250028", layout.rows_per_shard, 1250028)
    check("shards*rows_per_shard == padded", layout.shards * layout.rows_per_shard, layout.padded_rows)
    check("pad_tail == 498", layout.pad_tail_rows, 498)
    check("last real row maps into shard 127", ref.locate_row(layout, 160003085)[0], 127)
    check("last padded row maps into shard 127", ref.locate_row(layout, 160003583)[0], 127)


def main() -> int:
    print("transformers-backed differential test for PLE-01")
    case_layer_multipliers()
    case_head_layout()
    case_plain_sequence()
    case_packed()
    case_chunked_continuity()
    case_real_shards()

    print("\n=== summary ===")
    if FAILURES:
        print(f"  {len(FAILURES)} FAILED:")
        for name in FAILURES:
            print(f"    - {name}")
        return 1
    print("  all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
