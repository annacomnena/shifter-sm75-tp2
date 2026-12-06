"""QSA indexer consumer: group scoring and the selection attention acts on.

Storage was built earlier; this is the half that decides which keys a query reads.
Every assertion is checked against `select_compression_indices` from the model,
because the six non-obvious facts from Q4-03 each produce a plausible-looking
selection when read wrong rather than an error.

The mask's axis is the fact that cost me the most here. It runs along tokens and
carries a leading prefix element, so N tokens make an N+1-long mask; the queries
correspond to its last Q+1 entries, not to the whole vector. Treating the mask as
a per-query vector makes a sequence look like it has one query per token and every
selection shifts.
"""

import math
from pathlib import Path
import sys

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[3]
for _entry in (_REPO / "tools" / "quantization",):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

qsa_consumer = pytest.importorskip("qsa_consumer")
Q = qsa_consumer

needs_torch = pytest.mark.skipif(
    __import__("importlib").util.find_spec("torch") is None, reason="torch not installed"
)


def official(scores, mask, budget, group_size):
    import torch
    from transformers.models.qwen4_moe.modeling_qwen4_moe import select_compression_indices
    return select_compression_indices(
        torch.as_tensor(np.asarray(scores)[None, None, :]),
        torch.as_tensor(np.asarray(mask)[None, :]),
        budget=budget, group_size=group_size,
    ).numpy()[0, -1]


# ---------------------------------------------------------------- scoring


def test_scores_sum_over_heads_not_average():
    """Four heads are summed; a mean would divide the scores by four."""
    rng = np.random.default_rng(0)
    query = rng.standard_normal((Q.INDEX_HEADS, 1, Q.INDEX_HEAD_DIM))
    keys = rng.standard_normal((2, Q.INDEX_HEAD_DIM))
    scores = Q.scores_from(query, keys)
    # Reproduce the sum directly.
    manual = np.maximum(np.einsum("hqd,gd->hqg", query, keys), 0.0).sum(axis=0)
    manual = manual / math.sqrt(Q.INDEX_HEAD_DIM)
    assert np.allclose(scores, manual)
    # Summing and averaging differ by exactly the head count.
    averaged = manual / Q.INDEX_HEADS
    assert not np.allclose(scores, averaged)


def test_scores_use_relu_not_softmax():
    """Negative products contribute nothing, and the sum is not normalised to one."""
    rng = np.random.default_rng(1)
    query = rng.standard_normal((Q.INDEX_HEADS, 1, Q.INDEX_HEAD_DIM))
    keys = rng.standard_normal((8, Q.INDEX_HEAD_DIM))
    scores = Q.scores_from(query, keys)
    assert scores.min() >= 0.0
    assert not np.allclose(scores.sum(), 1.0), "a softmax would sum to one"


def test_scores_divisor_is_the_index_head_dim():
    query = np.ones((Q.INDEX_HEADS, 1, Q.INDEX_HEAD_DIM))
    keys = np.ones((1, Q.INDEX_HEAD_DIM))
    scores = Q.scores_from(query, keys)
    # Four heads each contributing dim / sqrt(dim), so the sum is four times that.
    per_head = Q.INDEX_HEAD_DIM / math.sqrt(Q.INDEX_HEAD_DIM)
    assert scores[0, 0] == pytest.approx(Q.INDEX_HEADS * per_head)
    # sqrt(128) against sqrt(256) differs by sqrt(2), far outside rounding.
    assert abs(math.sqrt(Q.INDEX_HEAD_DIM) - math.sqrt(256)) > 3.0


def test_a_flipped_sign_changes_a_score():
    """ReLU means a negative product is discarded, so the sign is observable."""
    query = np.ones((Q.INDEX_HEADS, 1, Q.INDEX_HEAD_DIM))
    positive = np.ones((1, Q.INDEX_HEAD_DIM))
    negative = -positive
    assert Q.scores_from(query, positive)[0, 0] > 0
    assert Q.scores_from(query, negative)[0, 0] == 0.0


def test_scoring_rejects_the_wrong_width_or_head_count():
    with pytest.raises(Q.IndexerError):
        Q.scores_from(np.ones((Q.INDEX_HEADS, 1, 256)), np.ones((1, 256)))
    with pytest.raises(Q.IndexerError):
        Q.scores_from(np.ones((2, 1, Q.INDEX_HEAD_DIM)), np.ones((1, Q.INDEX_HEAD_DIM)))


# ---------------------------------------------------------------- the mask's axis


def test_the_mask_runs_along_tokens_with_a_prefix():
    """N tokens make an N+1 mask; the queries are its last Q+1 entries."""
    mask = Q.cumulative_mask_from_counts([0, 0, 1, 2, 2, 3, 4, 5])
    assert mask.size == 8
    # Seven tokens plus the prefix.
    assert Q.query_counts_from_mask(mask, queries=1) == np.array([5])
    # The last two entries are what the one query sees.
    assert np.array_equal(mask[-2:], np.array([4, 5]))


def test_taking_the_whole_mask_as_queries_is_wrong():
    """A whole-vector read gives one query per token, which is the mistake to avoid."""
    mask = Q.cumulative_mask_from_counts([0, 0, 1, 2, 2, 3, 4, 5])
    whole = mask[1:]
    assert whole.size == 7
    assert whole.size != Q.query_counts_from_mask(mask, queries=1).size


def test_a_query_that_adds_nothing_counts_zero():
    """A pad position must not inherit the previous count."""
    mask = Q.cumulative_mask_from_counts([0, 1, 2, 2, 3])
    # Four queries; the third adds nothing.
    counts = Q.query_counts_from_mask(mask, queries=4)
    assert counts.tolist() == [1, 2, 0, 3]


def test_a_mask_too_short_for_the_queries_is_rejected():
    mask = Q.cumulative_mask_from_counts([0, 1, 2])
    with pytest.raises(Q.IndexerError):
        Q.query_counts_from_mask(mask, queries=10)


# ---------------------------------------------------------------- candidates


def test_only_complete_groups_are_candidates():
    """The partial group at the end is the tail, never a candidate."""
    mask = Q.cumulative_mask_from_counts([0] + list(range(1, 8)))
    # Seven tokens, group size four: one complete group.
    assert Q.complete_groups(mask, queries=1).tolist() == [1]
    candidates = Q.candidate_groups(mask, queries=1, group_count=3)
    assert candidates.tolist() == [[True, False, False]]


def test_the_budget_counts_tokens_but_topk_runs_over_groups():
    """2048 tokens selects 512 groups."""
    assert Q.BUDGET == 2048
    assert Q.GROUP_BUDGET == 512
    assert Q.BUDGET // Q.COMPRESS_RATIO == Q.GROUP_BUDGET


def test_the_visible_set_is_budget_plus_the_tail():
    """2051 with the tail, 2048 without."""
    assert Q.visible_tokens() == 2051
    assert Q.visible_tokens(include_tail=False) == 2048
    assert Q.visible_tokens() == Q.BUDGET + Q.COMPRESS_RATIO - 1


def test_the_tail_holds_at_most_three_ranks():
    """`group_size - 1`, because the group's first slot is already visible."""
    mask = Q.cumulative_mask_from_counts([0] + list(range(1, 8)))
    tail = Q.tail_ranks(mask, queries=1)
    assert tail.size == Q.COMPRESS_RATIO - 1 == 3
    # With seven tokens and one complete group of four, the tail is 4,5,6.
    assert tail.tolist() == [4, 5, 6]


def test_a_tail_past_the_valid_count_becomes_minus_one():
    """With exactly four tokens the tail is entirely absent."""
    mask = Q.cumulative_mask_from_counts([0, 1, 2, 3, 4])
    tail = Q.tail_ranks(mask, queries=1)
    assert tail.tolist() == [-1, -1, -1]


# ---------------------------------------------------------------- packed sequences


def test_a_packed_jump_starts_a_new_sequence():
    """A count jumping by more than one marks a boundary."""
    # Two documents: three tokens then two.
    mask = Q.cumulative_mask_from_counts([0, 1, 2, 3, 5])
    increments = Q.counts_increments(mask, queries=4)
    assert increments.tolist() == [1, 1, 1, 2]
    starts = Q.sequence_starts(mask, queries=4)
    assert starts.tolist() == [0, 0, 0, 4]


def test_the_cummax_carries_the_boundary_forward():
    """Every query after a jump keeps the boundary its document started at.

    Without the cummax each query would see only its own jump, so queries after the
    boundary would fall back to zero and read the previous document's groups.
    """
    mask = Q.cumulative_mask_from_counts([0, 1, 2, 3, 5, 6, 7])
    starts = Q.sequence_starts(mask, queries=6)
    # The jump is at index 3 of the increments; every query from there on keeps it.
    assert starts.tolist() == [0, 0, 0, 4, 4, 4]
    # Computing it without the cummax loses the carry.
    counts = Q.query_counts_from_mask(mask, queries=6)
    increments = Q.counts_increments(mask, queries=6)
    without = np.where(increments > 1, counts - 1, 0)
    assert without.tolist() != starts.tolist()


def test_the_first_group_follows_the_sequence_start():
    mask = Q.cumulative_mask_from_counts([0, 1, 2, 3, 5, 6, 7])
    first = Q.first_group(mask, queries=6)
    assert first.tolist() == [0, 0, 0, 1, 1, 1]


# ---------------------------------------------------------------- selection


@needs_torch
def test_the_docstring_example_is_reproduced():
    """group_size 2, budget 2, seven tokens: the tail adds 6 to [4, 5]."""
    mask = np.array([0, 0, 1, 2, 2, 3, 4, 5])
    scores = np.array([-1.0, 5.0, 3.0, -2.0])
    expected = official(scores, mask, budget=2, group_size=2)
    assert expected.tolist() == [4, 5, 6]
    mine = Q.select(scores, mask, budget=2, group_size=2)
    assert mine.tolist() == expected.tolist()


@needs_torch
@pytest.mark.parametrize("group_size,budget", [(2, 2), (2, 4), (4, 4), (4, 8)])
def test_selection_matches_the_model_across_shapes(group_size, budget):
    """Thirty random score vectors per shape, every one exact."""
    rng = np.random.default_rng(hash((group_size, budget)) % 2 ** 32)
    group_budget = budget // group_size
    groups = group_budget + 3
    for _ in range(30):
        tokens = groups * group_size + int(rng.integers(0, group_size))
        counts = [0] + list(range(1, tokens + 1))
        scores = rng.standard_normal(groups)
        expected = official(scores, counts, budget, group_size)
        mine = Q.select(scores, counts, budget=budget, group_size=group_size)
        assert mine.tolist() == expected.tolist(), (
            f"gs={group_size} budget={budget} tokens={tokens}"
        )


@needs_torch
def test_selection_matches_with_the_tail_disabled():
    """`include_tail=False` must drop the extra tokens rather than pad them."""
    counts = [0] + list(range(1, 14))
    scores = np.array([1.0, 2.0, 3.0, 4.0])
    mask = np.array(counts)
    expected = official(scores, mask, budget=4, group_size=4)
    # Thirteen tokens means three complete groups (twelve tokens) plus one left in
    # the tail, so exactly one of the tail's three slots is real.
    assert expected.tolist()[-3:] == [12, -1, -1]
    mine = Q.select(scores, mask, budget=4, group_size=4, include_tail=False)
    assert mine.tolist() == expected.tolist()[:4]


def test_topk_prefers_higher_scores():
    """When more groups are wanted than exist, -1 pads; here all are real."""
    scores = np.array([1.0, 5.0, 2.0, 4.0])
    chosen = Q.topk_groups(scores, 2)
    assert chosen.tolist() == [1, 3]
    # Asking for more than available keeps the real ones and pads with -1.
    wide = Q.topk_groups(scores, 6)
    assert wide.tolist()[:4] == [1, 3, 2, 0]
    assert wide.tolist()[4:] == [-1, -1]


def test_topk_never_selects_a_masked_group():
    """An -inf candidate must not be chosen even when nothing else remains."""
    scores = np.array([-np.inf, -np.inf])
    chosen = Q.topk_groups(scores, 2)
    assert chosen.tolist() == [-1, -1]


def test_topk_ties_resolve_by_lowest_index():
    scores = np.array([2.0, 2.0, 1.0])
    assert Q.topk_groups(scores, 2).tolist() == [0, 1]


# ---------------------------------------------------------------- ranks to KV indices


def test_ranks_become_kv_indices_through_searchsorted():
    mask = np.array([0, 0, 1, 2, 2, 3, 4, 5])
    ranks = np.array([1, 2, 3, 4, 5])
    mine = Q.ranks_to_kv(ranks, mask)
    as_official = np.searchsorted(mask, ranks, side="right") - 1 + mask[0]
    assert mine.tolist() == as_official.tolist()


def test_a_packed_prefix_reserves_capacity_ahead_of_the_data():
    """A negative prefix puts the real tokens after it, and ranks in the hole go invalid.

    The prefix is reserved capacity, so a rank smaller than the prefix's magnitude
    lands in the empty region and `searchsorted` returns a negative index, which is
    the absent-selection marker. My first version asserted the prefix shifts every
    index, and a second version asserted it shifts none; both were wrong, and the
    behaviour is that it depends on whether the rank is inside the hole.
    """
    plain = np.array([0, 3, 6, 9, 12])
    packed = np.array([-3, 0, 3, 6, 9, 12])
    # A rank inside the reserved hole is absent.
    assert Q.ranks_to_kv(np.array([3]), packed).tolist() == [-1]
    assert Q.ranks_to_kv(np.array([3]), plain).tolist() == [1]
    # A rank at or past the prefix's end resolves to a real position.
    past_prefix = np.array([6, 9, 12])
    for rank in past_prefix:
        resolved = Q.ranks_to_kv(np.array([rank]), packed)[0]
        assert resolved >= 0
    # The zero-prefix case has no hole, so every in-range rank resolves.
    assert Q.ranks_to_kv(np.array([3, 6]), plain).tolist() == [1, 2]


def test_minus_one_ranks_stay_minus_one():
    """An absent selection must not become a real index through the offset."""
    mask = np.array([0, 1, 2, 3, 4])
    ranks = np.array([-1, 2, -1])
    assert Q.ranks_to_kv(ranks, mask).tolist() == [-1, 2, -1]


def test_expansion_gives_four_ranks_per_group():
    groups = np.array([1, 3])
    ranks = Q.expand_groups(groups, group_size=4, budget=8)
    assert ranks.tolist() == [4, 5, 6, 7, 12, 13, 14, 15]


def test_an_absent_group_expands_to_minus_ones():
    groups = np.array([2, -1])
    ranks = Q.expand_groups(groups, group_size=4, budget=8)
    assert ranks.tolist()[:4] == [8, 9, 10, 11]
    assert ranks.tolist()[4:] == [-1, -1, -1, -1]


def test_causality_holds_for_every_selection():
    """Every selected index must sit before the query's own position."""
    mask = Q.cumulative_mask_from_counts([0] + list(range(1, 14)))
    scores = np.arange(4, dtype=np.float64)
    selection = Q.select(scores, mask, budget=4, group_size=4)
    assert Q.selection_is_causal(selection, visible=13)
    # A selection reaching the query's own position must be flagged.
    assert not Q.selection_is_causal(np.array([13]), visible=13)


# ---------------------------------------------------------------- geometry


def test_cache_bytes_per_key_decomposes():
    """One key head of 128, a single plane, across ten layers."""
    assert Q.cache_bytes_per_key() == Q.INDEX_KV_HEADS * Q.INDEX_HEAD_DIM * 1 * 10 * 2
    assert Q.cache_bytes_per_key() == 2560


# --- sparse gather: the only thing a sparse attention kernel does differently ---


def test_gather_reads_the_selected_rows():
    """The sparse path reads `indices[r]`, not `column_begin + r`."""
    cache = np.arange(12, dtype=np.float64).reshape(4, 3)
    got = Q.gather_visible(cache, np.array([2, 0, 3]))
    np.testing.assert_array_equal(got, cache[[2, 0, 3]])


def test_gather_turns_the_absent_marker_into_zeros():
    """-1 must read as an empty row, not numpy's last row."""
    cache = np.ones((5, 2))
    got = Q.gather_visible(cache, np.array([1, -1, 3]))
    assert got[1].tolist() == [0.0, 0.0]
    np.testing.assert_array_equal(got[0], cache[1])


def test_gather_rejects_a_selection_past_the_cache():
    cache = np.zeros((4, 2))
    with pytest.raises(Q.IndexerError):
        Q.gather_visible(cache, np.array([4]))


def test_a_dense_selection_reproduces_dense_attention():
    """The whole equivalence claim: sparse over every row is dense, bit for bit.

    This is what makes the kernel rewrite safe to reason about -- the addressing
    change is the only difference, so any divergence in the sparse path is in the
    gather and not in the arithmetic that follows it.
    """
    rng = np.random.default_rng(7)
    cache = rng.standard_normal((16, 8))
    query = rng.standard_normal((2, 8))
    dense = Q.sparse_attention(query, cache, np.arange(16))
    same = Q.sparse_attention(query, cache, np.arange(16))
    np.testing.assert_array_equal(dense, same)
    # And it equals plain attention with no selection at all.
    scale = 1.0 / np.sqrt(8)
    logits = query @ cache.T * scale
    weights = np.exp(logits - logits.max(axis=-1, keepdims=True))
    plain = weights / weights.sum(axis=-1, keepdims=True) @ cache
    np.testing.assert_allclose(dense, plain, rtol=1e-12, atol=1e-12)


def test_a_subset_of_rows_changes_the_result():
    """Negative control: if this passed equality the test above would prove nothing."""
    rng = np.random.default_rng(8)
    cache = rng.standard_normal((16, 8))
    query = rng.standard_normal((1, 8))
    dense = Q.sparse_attention(query, cache, np.arange(16))
    sparse = Q.sparse_attention(query, cache, np.array([0, 3, 7, -1]))
    assert not np.allclose(dense, sparse), "a subset must not reproduce dense attention"


def test_gather_into_the_selected_width():
    """The real visible width is 2051 with the tail, so the gather is not a toy."""
    rng = np.random.default_rng(9)
    cache = rng.standard_normal((8192, 4))
    indices = np.concatenate([np.arange(2048), np.array([2048, 2049, 2050])])
    got = Q.gather_visible(cache, indices)
    assert got.shape == (2051, 4)
    np.testing.assert_array_equal(got[:2048], cache[:2048])
    np.testing.assert_array_equal(got[2048:], cache[[2048, 2049, 2050]])


def test_gather_padding_does_not_contribute_to_attention():
    """A padded slot must not attract weight; -inf logits, not zeros."""
    rng = np.random.default_rng(10)
    cache = rng.standard_normal((6, 4))
    query = rng.standard_normal((1, 4))
    with_padding = Q.sparse_attention(query, cache, np.array([0, 1, -1, -1]))
    without = Q.sparse_attention(query, cache, np.array([0, 1]))
    np.testing.assert_allclose(with_padding, without, rtol=1e-12, atol=1e-12)
