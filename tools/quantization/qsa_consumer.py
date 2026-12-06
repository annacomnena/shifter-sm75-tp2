"""QSA indexer consumer: scoring groups and selecting what attention may see.

The storage half is built; this is the half that decides which keys a query reads.
Every step here was recorded in Q4-03 and each one is re-derived from the model's
helpers rather than from my notes, because six of them contradict the obvious
reading and a wrong one produces a plausible selection rather than an error.

The pipeline, in the order the model applies it:

  scores = relu(q @ k^T).sum(heads) / sqrt(index_head_dim)

  Complete groups are the only candidates. A group that is not yet full is not
  visible; it is the tail instead.

  `group_budget = budget // group_size` -- the budget counts tokens but the top-k
  runs over groups, so 2048 selects 512.

  Selected groups expand to `group_size` consecutive ranks each, and the list is
  padded to `budget` with -1 so shapes are uniform.

  The tail is appended outside the budget: up to `group_size - 1` extra ranks, so
  the visible set is 2051 rather than 2048.

  Ranks become KV indices through `searchsorted(mask, rank, right=True) - 1 + mask[0]`.

  Packed sequences are separated by a jump of more than one in the cumulative
  counts, and each sequence's first visible group is derived from that jump -- a
  group spanning a boundary would mix two documents.

The packed case is the one that cannot be approximated: `sequence_starts` uses a
cummax over `increments > 1`, and skipping it makes every sequence after the first
see the previous document's groups.
"""

from __future__ import annotations

import math

import numpy as np

INDEX_HEAD_DIM = 128
INDEX_HEADS = 4
INDEX_KV_HEADS = 1
COMPRESS_RATIO = 4
BUDGET = 2048
GROUP_BUDGET = BUDGET // COMPRESS_RATIO          # 512


class IndexerError(RuntimeError):
    pass


def scores_from(query: np.ndarray, keys: np.ndarray) -> np.ndarray:
    """`relu(q @ k^T).sum(heads) / sqrt(index_head_dim)`.

    query is [heads, queries, dim] and keys is [groups, dim]; the result is
    [queries, groups]. ReLU then a sum over heads, not a softmax and not a mean --
    the ReLU is what makes most groups score exactly zero, which is the sparsity
    the indexer exists to exploit.
    """
    query = np.asarray(query, dtype=np.float64)
    keys = np.asarray(keys, dtype=np.float64)
    if query.ndim != 3 or keys.ndim != 2:
        raise IndexerError(f"expected query [H,Q,D] and keys [G,D], got {query.shape}, {keys.shape}")
    if query.shape[-1] != INDEX_HEAD_DIM or keys.shape[-1] != INDEX_HEAD_DIM:
        raise IndexerError(f"both must be {INDEX_HEAD_DIM}-wide, got {query.shape[-1]}, {keys.shape[-1]}")
    if query.shape[0] != INDEX_HEADS:
        raise IndexerError(f"expected {INDEX_HEADS} index heads, got {query.shape[0]}")
    products = np.einsum("hqd,gd->hqg", query, keys)
    return np.maximum(products, 0.0).sum(axis=0) / math.sqrt(INDEX_HEAD_DIM)


def cumulative_mask_from_counts(counts: list[int]) -> np.ndarray:
    """The cumulative valid-token counts the model passes as `attention_mask`.

    The mask runs along the *token* axis: it has one entry per position plus a
    leading element holding the prefix, so a sequence of N tokens is N+1 long. It
    is not indexed by query -- `select_compression_indices` takes the last Q+1
    entries of it, where Q is the number of queries, and those are the counts the
    queries are being asked about.

    A count that jumps by more than one starts a new packed sequence; the mask
    itself does not mark the boundary, only the size of the jump does.
    """
    counts = np.asarray(counts, dtype=np.int64)
    if counts.ndim != 1 or counts.size == 0:
        raise IndexerError("counts must be a non-empty vector")
    if np.any(np.diff(counts, prepend=0) < 0):
        raise IndexerError("cumulative counts must not decrease")
    return counts


def query_counts_from_mask(mask: np.ndarray, queries: int) -> np.ndarray:
    """Per-query valid counts, with zero where the query added no new token.

    `counts = mask[-(queries + 1):]` -- the queries correspond to the mask's last
    `queries + 1` entries, not to the whole vector. Taking the whole vector is what
    makes a sequence look like it has one query per token.

    `masked_fill(increments == 0, 0)` matters: a query that appends nothing (a pad
    position) would otherwise inherit the previous count and appear to see tokens
    it does not.
    """
    mask = np.asarray(mask)
    if mask.ndim == 2:
        mask = mask[-1]
    if queries < 1:
        raise IndexerError("queries must be positive")
    if mask.size < queries + 1:
        raise IndexerError(
            f"mask has {mask.size} entries, need at least {queries + 1} for "
            f"{queries} queries"
        )
    counts = mask[-(queries + 1):]
    increments = np.diff(counts)
    return np.where(increments == 0, 0, counts[1:])


def counts_increments(mask: np.ndarray, queries: int) -> np.ndarray:
    """The raw increments, before zeroing, because a packed jump is visible only here."""
    mask = np.asarray(mask)
    if mask.ndim == 2:
        mask = mask[-1]
    window = mask[-(queries + 1):]
    return np.diff(window)


def sequence_starts(mask: np.ndarray, queries: int) -> np.ndarray:
    """Where each packed sequence's visible range begins.

    `where(increments > 1, query_counts - 1, 0).cummax(dim=1)[0]`: a jump marks a
    new sequence and the cummax carries it forward, so later queries keep the
    boundary their document started at. Dropping the cummax resets every query to
    its own jump and lets sequences see each other.
    """
    counts = query_counts_from_mask(mask, queries)
    increments = counts_increments(mask, queries)
    candidates = np.where(increments > 1, counts - 1, 0)
    return np.maximum.accumulate(candidates)


def first_group(mask: np.ndarray, queries: int,
                group_size: int = COMPRESS_RATIO) -> np.ndarray:
    return sequence_starts(mask, queries) // group_size


def complete_groups(mask: np.ndarray, queries: int,
                    group_size: int = COMPRESS_RATIO) -> np.ndarray:
    return query_counts_from_mask(mask, queries) // group_size


def candidate_groups(mask: np.ndarray, queries: int, group_count: int,
                     group_size: int = COMPRESS_RATIO) -> np.ndarray:
    """The groups a query may select: complete ones, after its sequence's start."""
    low = first_group(mask, queries, group_size)
    high = complete_groups(mask, queries, group_size)
    candidates = np.arange(group_count)
    return (candidates >= low[..., None]) & (candidates < high[..., None])


def mask_scores(scores: np.ndarray, mask: np.ndarray,
                group_size: int = COMPRESS_RATIO) -> np.ndarray:
    """Set non-candidate groups to -inf so the top-k cannot choose them."""
    scores = np.asarray(scores, dtype=np.float64)
    queries = scores.shape[0] if scores.ndim > 1 else 1
    valid = candidate_groups(mask, queries, scores.shape[-1], group_size)
    return np.where(valid, scores, -np.inf)


def topk_groups(scores: np.ndarray, group_budget: int) -> np.ndarray:
    """Indices of the highest-scoring groups, with -1 where there are too few.

    Ties resolve by lowest index, matching a stable sort; `argsort` on the negated
    scores is stable and gives the same choice.
    """
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 1:
        raise IndexerError(f"one query at a time, got {scores.shape}")
    count = scores.shape[0]
    wanted = min(group_budget, count)
    # -inf entries are never selectable; sort them last explicitly rather than
    # relying on -inf arithmetic comparisons.
    finite = np.flatnonzero(np.isfinite(scores))
    if finite.size == 0:
        return np.full(group_budget, -1, dtype=np.int64)
    order = finite[np.argsort(-scores[finite], kind="stable")]
    chosen = order[:wanted]
    indices = np.full(group_budget, -1, dtype=np.int64)
    indices[:chosen.size] = chosen
    return indices


def expand_groups(groups: np.ndarray, group_size: int = COMPRESS_RATIO,
                  budget: int = BUDGET) -> np.ndarray:
    """Each selected group expands to `group_size` consecutive ranks, padded to budget."""
    groups = np.asarray(groups, dtype=np.int64)
    offsets = np.arange(group_size, dtype=np.int64)
    expanded = groups[..., None] * group_size + offsets
    # A -1 group must stay -1 rather than becoming -1 + offset.
    expanded = np.where(groups[..., None] == -1, -1, expanded)
    ranks = expanded.reshape(-1)
    if ranks.size < budget:
        ranks = np.concatenate([ranks, np.full(budget - ranks.size, -1, dtype=np.int64)])
    return ranks


def tail_ranks(mask: np.ndarray, queries: int,
               group_size: int = COMPRESS_RATIO) -> np.ndarray:
    """The incomplete group's ranks, outside the budget, -1 past the valid count.

    The tail holds at most `group_size - 1` ranks: the group's first slot is
    already one of its completed predecessors, so including it would duplicate a
    position attention already sees.
    """
    mask = np.asarray(mask)
    if mask.ndim == 2:
        mask = mask[-1]
    query_count = int(query_counts_from_mask(mask, queries)[-1])
    complete = complete_groups(mask, queries, group_size)
    offsets = np.arange(group_size - 1, dtype=np.int64)
    tail = int(complete[-1]) * group_size + offsets
    return np.where(tail >= query_count, -1, tail)


def ranks_to_kv(ranks: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """`searchsorted(mask, rank, right=True) - 1 + mask[0]`, with -1 preserved.

    The `+ mask[0]` term is the negative prefix of a packed mask; omitting it is
    invisible for an unpadded single sequence and wrong for anything else.
    """
    ranks = np.asarray(ranks, dtype=np.int64)
    mask = np.asarray(mask)
    if mask.ndim == 2:
        mask = mask[-1]
    mask_flat = mask.reshape(-1)
    prefix = int(mask_flat[0])
    positions = np.searchsorted(mask_flat, ranks, side="right") - 1 + prefix
    return np.where(ranks == -1, -1, positions)


def select(scores: np.ndarray, mask: np.ndarray, budget: int = BUDGET,
           group_size: int = COMPRESS_RATIO, include_tail: bool = True) -> np.ndarray:
    """The whole selection for one query: groups, ranks, tail, KV indices."""
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim == 1:
        scores = scores[None, :]
    masked = mask_scores(scores, mask, group_size)[-1]
    groups = topk_groups(masked, budget // group_size)
    ranks = expand_groups(groups, group_size, budget)
    if include_tail:
        ranks = np.concatenate([ranks, tail_ranks(mask, scores.shape[0], group_size)])
    return ranks_to_kv(ranks, mask)


def visible_tokens(budget: int = BUDGET, group_size: int = COMPRESS_RATIO,
                   include_tail: bool = True) -> int:
    """How many positions attention may read: 2051 with the tail, 2048 without."""
    return budget + (group_size - 1 if include_tail else 0)


def selection_is_causal(indices: np.ndarray, visible: int) -> bool:
    """Every selected KV index must lie before the query's own position."""
    indices = np.asarray(indices)
    return bool(np.all(indices[indices >= 0] < visible))


def cache_bytes_per_key(layers: int = 10) -> int:
    """One indexer key, unquantised, across the full-attention layers."""
    return INDEX_KV_HEADS * INDEX_HEAD_DIM * 1 * layers * 2


def gather_visible(cache: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Sparse gather of visible rows from a KV cache.

    This is the whole of what a sparse attention kernel does differently: it reads
    rows `indices[r]` instead of rows `column_begin + r`. Everything downstream --
    the dot product, the softmax, the value accumulation -- is unchanged, so the
    arithmetic is provably identical whenever the selection is a dense prefix.
    """
    cache = np.asarray(cache)
    indices = np.asarray(indices)
    if indices.ndim != 1:
        raise IndexerError(f"a selection is one-dimensional, got {indices.shape}")
    present = indices[indices >= 0]
    if present.size and int(present.max()) >= cache.shape[0]:
        raise IndexerError(
            f"selection reaches {int(present.max())} but the cache holds {cache.shape[0]}")
    rows = cache[indices]
    # A -1 must read as zero rather than numpy's last row; that is the absent marker.
    rows[indices < 0] = 0
    return rows


def sparse_attention(query: np.ndarray, cache: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Attention over a selection, one query row, scaled dot product.

    Shaped [visible, dim] for the gathered cache and [queries, dim] for the query, so
    the same function serves the dense and the sparse case by varying `indices`.
    """
    keys = gather_visible(cache, indices)
    query = np.asarray(query, dtype=np.float64)
    keys = np.asarray(keys, dtype=np.float64)
    scale = 1.0 / np.sqrt(query.shape[-1])
    logits = query @ keys.T * scale
    logits = np.where(np.any(keys != 0, axis=-1), logits, -np.inf)
    peak = logits.max(axis=-1, keepdims=True)
    peak = np.where(np.isfinite(peak), peak, 0.0)
    exp = np.exp(logits - peak)
    total = exp.sum(axis=-1, keepdims=True)
    total = np.where(total > 0, total, 1.0)
    return exp / total @ keys
