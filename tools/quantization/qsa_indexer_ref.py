"""Q4-03: QSA indexer reference, driven by the model's own helpers.

The indexer decides which compressed key groups a query may attend to. It is
Qwen4's third new structure and the only one with no counterpart in the runtime
at all -- `grep indexer` over the tree returns nothing -- so unlike MOE-01 there is
no existing implementation to validate against. The reference therefore drives
`prepare_compression_groups` and `select_compression_indices` from the model's own
module, and everything the CUDA path must reproduce comes from their output.

Six facts here are not the obvious reading of the formulas, and each is a place
where a plausible implementation silently produces different indices:

  Scores are per *group*, not per token. `q` is scored against keys that have
  already been averaged over `compress_ratio` tokens, and the score combines the
  four index heads with a ReLU sum rather than a softmax. ReLU is deliberate:
  negative similarities contribute nothing, which is what makes the selection
  sparse. The divisor is sqrt(index_head_dim = 128), not sqrt(head_dim = 256).

  The compressed key is the group's *mean*, normalized and then rotated, and its
  rotation uses the group's *first* position. Rotating before averaging, or using
  the mean position, both change the numbers.

  `indexer_budget` counts tokens but the top-k runs over groups, so a budget of
  2048 with ratio 4 selects 2048/4 = 512 groups1. This is D-020's correction: the
  budget is the visible set, never the cache length.

  The tail is selected *outside* the budget. With `include_tail=True` up to
  `group_size - 1` extra tokens join the selection, so the visible set is 2051
  rather than 2048. Treating the budget as exact would drop the newest tokens,
  which is precisely the ones a decode step needs.

  Ranks become physical KV indices through
  `searchsorted(attention_mask, ranks, right=True) - 1 + attention_mask[0, 0]`.
  The `right=True` and the trailing `-1` together define the boundary, and the
  `mask[0,0]` term is the negative prefix that packed masks reserve; dropping it
  shifts every index for packed input and does nothing for unpadded input, which
  is the worst kind of bug to discover late.

  Incomplete groups are excluded. A group is visible only when
  `first_group <= candidate < complete_groups`, so the group the current token is
  in is not a candidate -- it is the tail instead.
"""

from __future__ import annotations

import math

import numpy as np

# From config.json.
INDEX_N_HEADS = 4
INDEX_KV_HEADS = 1
INDEX_HEAD_DIM = 128
BUDGET = 2048
COMPRESS_RATIO = 4
HIDDEN = 2048
HEAD_DIM = 256          # the main attention head, not the indexer's
RMS_EPS = 1e-6

# The main attention geometry, kept separate on purpose: H8/KV1 describes the
# attention's grouping, and 4 heads / 1 kv head describes the indexer's. They are
# different numbers about different modules and mixing them up would size every
# buffer wrong.
ATTENTION_HEADS = 16
ATTENTION_KV_HEADS = 2
HEADS_PER_GROUP = 8     # H8


class IndexerError(RuntimeError):
    pass


# ---------------------------------------------------------------- primitives


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float = RMS_EPS) -> np.ndarray:
    """Plain RMSNorm with the `1 + weight` scaling, as the model's norm applies it.

    Not grouped: the indexer's norms are over `index_head_dim = 128`, one vector
    per head. Grouping them like the hyper-connection norm would be a different
    operation.
    """
    x = np.asarray(x, dtype=np.float64)
    scaled = x / np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + eps)
    return scaled * (1.0 + np.asarray(weight, dtype=np.float64))


def rotate_half(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    half = x.shape[-1] // 2
    return np.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def apply_rotary(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """RoPE on the leading `cos.shape[-1]` channels; the rest pass through unchanged."""
    x = np.asarray(x, dtype=np.float64)
    rotary = cos.shape[-1]
    rope, keep = x[..., :rotary], x[..., rotary:]
    rotated = rope * cos + rotate_half(rope) * sin
    return np.concatenate([rotated, keep], axis=-1) if keep.shape[-1] else rotated


def index_scores(query: np.ndarray, keys: np.ndarray) -> np.ndarray:
    """`relu(q @ k^T).sum(heads) / sqrt(index_head_dim)`.

    Three choices here that the name "score" does not imply: ReLU rather than
    softmax, a sum over heads rather than a mean, and the indexer's head dim
    rather than the attention's. Each changes the ranking of groups, so each is
    asserted separately in the tests.
    """
    query = np.asarray(query, dtype=np.float64)
    keys = np.asarray(keys, dtype=np.float64)
    if query.shape[-1] != INDEX_HEAD_DIM:
        raise IndexerError(f"query head dim {query.shape[-1]} != {INDEX_HEAD_DIM}")
    if keys.shape[-1] != INDEX_HEAD_DIM:
        raise IndexerError(f"key head dim {keys.shape[-1]} != {INDEX_HEAD_DIM}")
    # query is [batch, heads, queries, dim] and keys is [batch, groups, dim].
    # The product is [batch, heads, queries, groups]; summing over the head axis
    # gives [batch, queries, groups]. Keeping the query axis is what makes the
    # output 3-D rather than 2-D: a single query still has to come back as
    # [batch, 1, groups] so the caller can index it.
    if query.ndim != 4 or keys.ndim != 3:
        raise IndexerError(
            f"expected query [B,H,S,D] and keys [B,G,D], got {query.shape} and {keys.shape}"
        )
    products = np.einsum("bhsd,bgd->bhsg", query, keys)
    return np.maximum(products, 0.0).sum(axis=-3) / math.sqrt(INDEX_HEAD_DIM)


def compressed_key(keys: np.ndarray, cos: np.ndarray, sin: np.ndarray,
                   norm_weight: np.ndarray) -> np.ndarray:
    """Mean over the group, then norm, then rotate at the group's *first* position."""
    mean = np.asarray(keys, dtype=np.float64).mean(axis=-2)
    return apply_rotary(rms_norm(mean, norm_weight), cos, sin)


def visible_groups(query_counts: int, group_size: int = COMPRESS_RATIO) -> tuple[int, int]:
    """The half-open range of candidate groups for a query with this token count.

    The current, incomplete group is excluded: it is the tail, not a candidate.
    """
    complete = query_counts // group_size
    return 0, complete


def group_budget(budget: int = BUDGET, group_size: int = COMPRESS_RATIO) -> int:
    """The top-k runs over groups, so the token budget is divided by the ratio."""
    if budget % group_size:
        raise IndexerError(f"budget {budget} is not a multiple of {group_size}")
    return budget // group_size


def tail_tokens(complete_groups: int, group_size: int = COMPRESS_RATIO) -> int:
    """Up to `group_size - 1` tokens outside the budget, per the include_tail rule."""
    return min(group_size - 1, complete_groups * group_size)


def visible_tokens(budget: int = BUDGET, group_size: int = COMPRESS_RATIO) -> int:
    """The budget plus the tail. 2051 with the shipped config, not 2048."""
    return budget + group_size - 1


# ---------------------------------------------------------------- index mapping


def rank_to_kv(rank: np.ndarray, cumulative_mask: np.ndarray) -> np.ndarray:
    """`searchsorted(mask, rank, right=True) - 1 + mask[0,0]`.

    `right=True` places a rank equal to a mask entry after it, so the trailing
    `-1` lands on the last position whose count is still below the rank. The
    `mask[0,0]` term offsets past the negative prefix a packed mask reserves; for
    an unpadded mask it is zero and the term does nothing.
    """
    mask = np.asarray(cumulative_mask, dtype=np.int64).reshape(-1)
    rank = np.asarray(rank, dtype=np.int64).reshape(-1)
    if mask.ndim != 1:
        raise IndexerError("cumulative mask must be one-dimensional")
    position = np.searchsorted(mask, rank, side="right") - 1
    return position + int(mask[0])


def build_selection_mask(indices: np.ndarray, kv_length: int) -> np.ndarray:
    """A boolean [queries, kv_length] mask from selected indices, treating -1 as absent."""
    indices = np.asarray(indices, dtype=np.int64)
    queries = indices.shape[0]
    mask = np.zeros((queries, kv_length), dtype=bool)
    for query in range(queries):
        for index in indices[query]:
            if index < 0:
                continue
            if index >= kv_length:
                raise IndexerError(f"selected index {index} outside kv length {kv_length}")
            mask[query, index] = True
    return mask


def mask_is_causal(mask: np.ndarray, query_counts: np.ndarray) -> bool:
    """Every selected index must be at or before the query's own position.

    Causality is enforced upstream by the indexer, so this is the property a
    reimplementation has to preserve rather than derive.
    """
    for query, count in enumerate(np.asarray(query_counts)):
        allowed = int(count)
        if mask[query, allowed:].any():
            return False
    return True


# ---------------------------------------------------------------- geometry checks


def indexer_projection_width() -> int:
    """`(n_heads + kv_heads) * head_dim`, the width of `index_qk_proj`."""
    return (INDEX_N_HEADS + INDEX_KV_HEADS) * INDEX_HEAD_DIM


def indexer_pack_bytes_per_layer() -> int:
    """BF16 bytes for the indexer's projections and norms, per full-attention layer."""
    weights = INDEX_N_HEADS * INDEX_HEAD_DIM + INDEX_KV_HEADS * INDEX_HEAD_DIM
    projection = HIDDEN * indexer_projection_width()
    norms = 2 * INDEX_HEAD_DIM
    return (projection + norms + weights) * 2


def qsa_kv_bytes_per_token(int8: bool = False) -> int:
    """KV per token for the main attention: kv_heads * head_dim * 2 (K and V)."""
    elements = ATTENTION_KV_HEADS * HEAD_DIM * 2
    return elements * 1 if int8 else elements * 2
