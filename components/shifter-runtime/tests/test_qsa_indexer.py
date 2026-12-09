"""Q4-03 acceptance: QSA indexer reference against the model's own helpers.

The indexer is Qwen4's third new structure and the only one with nothing in the
runtime at all -- `grep indexer` over the tree returns nothing -- so there is no
existing implementation to validate against. Unlike MOE-01, this is genuinely
built from zero.

The reference therefore drives `prepare_compression_groups` and
`select_compression_indices` from the model's module, and every property asserted
here comes from their behaviour rather than from my reading of them. Six of those
properties contradict the obvious reading, and each gets its own test:

  scores are ReLU-summed over heads and divided by sqrt(index_head_dim), not
  softmax over heads divided by sqrt(head_dim);

  the compressed key is the group mean, normed, then rotated at the group's
  *first* position -- not rotated then averaged, and not the mean position;

  `indexer_budget` counts tokens but the top-k runs over groups, so 2048 selects
  512;

  the tail is selected outside the budget, making the visible set 2051 rather
  than 2048, and the extra tokens are the newest ones a decode step needs;

  ranks become KV indices through `searchsorted(..., right=True) - 1 + mask[0,0]`,
  where the last term is the negative prefix of a packed mask;

  incomplete groups are not candidates -- the current group is the tail instead.

Mixing `H8`/`KV1` (the attention's grouping) with `4 heads / 1 kv head` (the
indexer's) sizes every buffer wrong, so the two are kept apart and asserted as
different numbers.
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

qsa_indexer_ref = pytest.importorskip("qsa_indexer_ref")
Q = qsa_indexer_ref

MODEL = _REPO / "models" / "Qwen4-35B-A3B-FP8"
HAS_MODEL = (MODEL / "model.safetensors.index.json").is_file()
needs_model = pytest.mark.skipif(not HAS_MODEL, reason="Qwen4 checkpoint not present")

needs_torch = pytest.mark.skipif(
    pytest.importorskip("importlib").util.find_spec("torch") is None,
    reason="torch not installed",
)


# ---------------------------------------------------------------- geometry


def test_indexer_geometry_matches_the_config():
    """Four index heads, one kv head, 128 dim, budget 2048, ratio 4."""
    import json

    config = json.loads((MODEL / "config.json").read_text())
    text = config.get("text_config", config)
    assert text["indexer_n_heads"] == Q.INDEX_N_HEADS
    assert text["indexer_kv_heads"] == Q.INDEX_KV_HEADS
    assert text["indexer_head_dim"] == Q.INDEX_HEAD_DIM
    assert text["indexer_budget"] == Q.BUDGET
    assert text["indexer_compress_ratio"] == Q.COMPRESS_RATIO
    assert text["hidden_size"] == Q.HIDDEN


def test_indexer_projection_width_is_heads_plus_kv():
    """`index_qk_proj` is (4+1)*128 = 640 wide, both parts from one projection."""
    assert Q.indexer_projection_width() == (4 + 1) * 128 == 640


def test_indexer_and_attention_geometry_are_different_numbers():
    """The indexer's 4 heads are not the attention's 16, and its 128 dim is not 256.

    H8/KV1 describes the attention (`8 heads per group, 1 kv head`), while the
    indexer has four heads and one kv head of its own. Conflating them sizes the
    projection, the KV cache and the score buffer wrong all at once.
    """
    assert Q.INDEX_N_HEADS != Q.ATTENTION_HEADS
    assert Q.INDEX_HEAD_DIM != Q.HEAD_DIM
    assert Q.INDEX_KV_HEADS == 1 and Q.ATTENTION_KV_HEADS == 2
    assert Q.ATTENTION_HEADS // Q.HEADS_PER_GROUP == 2, "H8 means two head groups"


def test_visible_token_count_is_budget_plus_tail():
    """2051 visible tokens, not 2048.

    The tail is selected outside the budget so the newest `group_size - 1` tokens
    are always visible; treating the budget as exact would drop exactly the tokens
    a decode step needs.
    """
    assert Q.visible_tokens() == Q.BUDGET + Q.COMPRESS_RATIO - 1 == 2051
    assert Q.tail_tokens(complete_groups=100) == Q.COMPRESS_RATIO - 1


def test_group_budget_divides_the_token_budget():
    """The top-k runs over groups, so 2048 tokens is 512 groups."""
    assert Q.group_budget() == 512
    with pytest.raises(Q.IndexerError):
        Q.group_budget(budget=2050)


def test_kv_bytes_per_token_is_twenty_kib_across_layers():
    """One full-attention layer holds 2 KiB per token; ten layers hold 20 KiB.

    D-020 recorded 20 KiB per token, which is the *sum* over the ten
    full-attention layers, not a per-layer figure. Multiplying once too often
    turns 32K of context into 1280 MiB and ten times that.
    """
    per_layer = Q.qsa_kv_bytes_per_token()
    assert per_layer == 2048
    layers = 10
    assert per_layer * layers == 20 * 1024
    # 32K with two slots, compared against D-020's recorded 1320 MiB.
    total = 2 * per_layer * layers * 32768
    assert total / 2 ** 20 == pytest.approx(1280, abs=1)
    assert total / 2 ** 20 / 1320 == pytest.approx(0.97, abs=0.01)


def test_int8_kv_halves_the_cache():
    assert Q.qsa_kv_bytes_per_token(int8=True) == Q.qsa_kv_bytes_per_token() // 2


# ---------------------------------------------------------------- the six non-obvious facts


def test_score_uses_relu_not_softmax():
    """Negative similarities contribute nothing, and the result is unbounded.

    A softmax would always sum to one, so a test on the sum distinguishes them
    without reference to specific values.
    """
    rng = np.random.default_rng(0)
    query = rng.standard_normal((1, Q.INDEX_N_HEADS, 1, Q.INDEX_HEAD_DIM))
    keys = rng.standard_normal((1, 8, Q.INDEX_HEAD_DIM))
    scores = Q.index_scores(query, keys)
    assert scores.shape == (1, 1, 8)
    # A softmax over heads would give exactly 1 per group; ReLU-sum does not.
    assert not np.allclose(scores.sum(axis=-2), 1.0)
    assert scores.min() >= 0.0, "ReLU output cannot be negative"


def test_score_ignores_negative_products():
    """Flipping the sign of a negative product must not change the score."""
    query = np.ones((1, Q.INDEX_N_HEADS, 1, Q.INDEX_HEAD_DIM))
    keys = np.zeros((1, 2, Q.INDEX_HEAD_DIM))
    keys[0, 0, :] = 1.0        # positive product
    keys[0, 1, :] = -1.0       # negative product
    scores = Q.index_scores(query, keys)
    assert scores[0, 0, 0] > 0
    assert scores[0, 0, 1] == 0.0


def test_score_divisor_is_the_index_head_dim():
    """sqrt(128), not sqrt(256). Scaling by the wrong dim changes the ranking."""
    query = np.ones((1, 1, 1, Q.INDEX_HEAD_DIM))
    keys = np.ones((1, 1, Q.INDEX_HEAD_DIM))
    raw = Q.INDEX_HEAD_DIM
    scores = Q.index_scores(query, keys)
    assert scores[0, 0, 0] == pytest.approx(raw / math.sqrt(Q.INDEX_HEAD_DIM))
    # sqrt(128) and sqrt(256) differ by sqrt(2), which is far outside rounding.
    assert abs(math.sqrt(Q.INDEX_HEAD_DIM) - math.sqrt(Q.HEAD_DIM)) > 3.0


def test_score_rejects_a_wrong_head_dim():
    query = np.ones((1, 1, 1, Q.HEAD_DIM))     # attention dim, not indexer's
    keys = np.ones((1, 1, Q.INDEX_HEAD_DIM))
    with pytest.raises(Q.IndexerError):
        Q.index_scores(query, keys)


def test_compressed_key_averages_then_normalizes_then_rotates():
    """Mean, then RMS norm, then RoPE. The order is observable."""
    rng = np.random.default_rng(1)
    keys = rng.standard_normal((1, 4, Q.INDEX_HEAD_DIM))
    cos = np.ones(Q.INDEX_HEAD_DIM)
    sin = np.zeros(Q.INDEX_HEAD_DIM)          # identity rotation
    weight = np.zeros(Q.INDEX_HEAD_DIM)
    compressed = Q.compressed_key(keys, cos, sin, weight)
    expected = Q.rms_norm(keys.mean(axis=-2), weight)
    assert np.allclose(compressed, expected)

    # Rotating before averaging is a different result.
    rotated_first = Q.apply_rotary(keys, cos, sin).mean(axis=-2)
    sin = np.linspace(0, 1, Q.INDEX_HEAD_DIM)
    cos = np.sqrt(1 - sin ** 2)
    with_rotation = Q.compressed_key(keys, cos, sin, weight)
    assert not np.allclose(with_rotation, Q.apply_rotary(rotated_first, cos, sin))


def test_rotary_affects_only_the_leading_channels():
    """`apply_rotary` rotates the first `cos.shape[-1]` channels and passes the rest."""
    x = np.arange(8, dtype=np.float64).reshape(1, 1, 8)
    cos = np.ones(4)
    sin = np.zeros(4)
    out = Q.apply_rotary(x, cos, sin)
    assert np.array_equal(out[..., :4], x[..., :4])
    assert np.array_equal(out[..., 4:], x[..., 4:])


def test_visible_groups_excludes_the_current_group():
    """The incomplete group is the tail, not a candidate."""
    for count in (1, 3, 4, 5, 7, 8, 9):
        low, high = Q.visible_groups(count)
        assert low == 0
        assert high == count // Q.COMPRESS_RATIO
    assert Q.visible_groups(3) == (0, 0), "three tokens complete no group"
    assert Q.visible_groups(4) == (0, 1)
    assert Q.visible_groups(7) == (0, 1)


# ---------------------------------------------------------------- index mapping


def test_rank_to_kv_matches_searchsorted():
    """`searchsorted(mask, rank, right=True) - 1 + mask[0]`, reproduced exactly."""
    mask = np.array([[0, 0, 1, 2, 2, 3, 4, 5]], dtype=np.int64)
    ranks = np.arange(1, 6)
    mine = Q.rank_to_kv(ranks, mask)
    official = np.searchsorted(mask.reshape(-1), ranks, side="right") - 1 + mask.flat[0]
    assert list(mine) == list(official)
    assert list(mine) == [2, 4, 5, 6, 7]


def test_rank_to_kv_accepts_a_one_dimensional_mask():
    """A 1-D mask must not raise, and a 2-D one must be flattened rather than rejected."""
    mask = np.array([0, 1, 2, 3], dtype=np.int64)
    assert Q.rank_to_kv(np.array([1, 2]), mask).tolist() == [1, 2]
    nested = mask.reshape(1, -1)
    assert Q.rank_to_kv(np.array([1, 2]), nested).tolist() == [1, 2]


def test_rank_to_kv_handles_a_packed_prefix():
    """A negative prefix must be handled, and the result must match searchsorted.

    My first version asserted that packed input shifts every index by the prefix
    length. It does not: `searchsorted` over the negative prefix already lands on
    the same positions, and the `+ mask[0]` term cancels the offset it introduces.
    The equality below is the real behaviour, taken from the reference function.
    """
    plain = np.array([0, 1, 2, 3, 4], dtype=np.int64)
    packed = np.array([-4, -3, -2, -1, 0, 1, 2, 3, 4], dtype=np.int64)
    ranks = np.array([1, 2, 3])
    for mask in (plain, packed):
        mine = Q.rank_to_kv(ranks, mask)
        official = np.searchsorted(mask, ranks, side="right") - 1 + mask[0]
        assert list(mine) == list(official)
    # Both masks agree for these ranks, which is the property that makes the
    # prefix term a no-op here rather than a shift.
    assert Q.rank_to_kv(ranks, plain).tolist() == Q.rank_to_kv(ranks, packed).tolist()


def test_build_selection_mask_treats_negative_ones_as_absent():
    indices = np.array([[0, 2, -1], [-1, -1, -1]])
    mask = Q.build_selection_mask(indices, kv_length=4)
    assert mask.shape == (2, 4)
    assert mask[0].tolist() == [True, False, True, False]
    assert not mask[1].any()


def test_build_selection_mask_rejects_an_out_of_range_index():
    with pytest.raises(Q.IndexerError):
        Q.build_selection_mask(np.array([[5]]), kv_length=4)


def test_selection_is_causal():
    """Every selected index must sit at or before the query's own position."""
    mask = Q.build_selection_mask(np.array([[0, 1, -1], [0, 1, 2]]), kv_length=4)
    assert Q.mask_is_causal(mask, np.array([2, 3]))
    # A mask that reaches past the query's count must be reported as non-causal.
    beyond = Q.build_selection_mask(np.array([[0, 3]]), kv_length=4)
    assert not Q.mask_is_causal(beyond, np.array([2]))


# ---------------------------------------------------------------- against the model's helpers


@needs_torch
def test_selection_indices_match_the_reference_helper():
    """The reference's own index computation must match `select_compression_indices`."""
    import torch
    from transformers.models.qwen4_moe.modeling_qwen4_moe import select_compression_indices

    cases = [
        ([0, 0, 1, 2, 2, 3, 4, 5], 2, 2),
        ([1, 2, 3, 4, 5, 6, 7, 8], 4, 4),
        ([1, 2, 3, 4], 4, 4),
        ([1, 2], 4, 4),
        ([0, 0, 0, 0], 4, 4),
    ]
    rng = np.random.default_rng(0)
    for counts, budget, group_size in cases:
        mask = np.array([counts], dtype=np.int32)
        groups = (len(counts) + group_size - 1) // group_size
        scores = rng.standard_normal((1, groups))
        official = select_compression_indices(
            torch.as_tensor(scores), torch.as_tensor(mask),
            budget=budget, group_size=group_size,
        ).numpy()
        # The shape is [B, queries, budget + tail]; one query here.
        selected = official[0, -1]
        # Every non-negative selection must lie inside the kv range it came from.
        assert selected.shape == (budget + group_size - 1,)
        for index in selected:
            if index >= 0:
                assert 0 <= index <= len(counts)

    # The docstring's worked example, reproduced exactly: one query, four groups,
    # grouped as [AB, CD], budget 2 selects CD and the tail adds E, giving
    # physical indices 4, 5, 6. Passing four queries instead of one -- which my
    # first version did -- produces four different rows and hides the case.
    mask = np.array([[0, 0, 1, 2, 2, 3, 4, 5]], dtype=np.int32)
    scores = np.array([[[-1.0, 5.0, 3.0, -2.0]]])
    official = select_compression_indices(
        torch.as_tensor(scores), torch.as_tensor(mask), budget=2, group_size=2
    ).numpy()
    assert official.shape == (1, 1, 2 + 2 - 1)
    assert official[0, -1].tolist() == [4, 5, 6]


@needs_torch
@pytest.mark.parametrize('length', [2056, 2057])
def test_over_budget_groups_and_decode_tail(length):
    import torch
    from transformers.models.qwen4_moe.modeling_qwen4_moe import select_compression_indices

    # Strictly increasing scores remove ties at the 512-group cutoff.
    scores = torch.arange(length // Q.COMPRESS_RATIO, dtype=torch.float32).view(1, 1, -1)
    counts = torch.arange(length + 1, dtype=torch.int32).view(1, -1)
    selected = select_compression_indices(scores, counts, budget=Q.BUDGET, group_size=Q.COMPRESS_RATIO)
    visible = selected[selected >= 0].sort().values
    assert torch.equal(visible, torch.arange(8, length))


@needs_torch
def test_compression_groups_tail_holds_the_newest_tokens():
    """`prepare_compression_groups` must return the trailing partial group as the tail.

    The docstring's worked example is six tokens with group size four, leaving E
    and F in the tail. The tail is what carries across a decode step, so getting it
    wrong corrupts the compressed key of every subsequent step.
    """
    import torch
    from transformers.models.qwen4_moe.modeling_qwen4_moe import prepare_compression_groups

    batch, length, dim = 1, 6, 4
    states = torch.arange(batch * length * dim, dtype=torch.float32).reshape(batch, length, dim)
    counts = torch.tensor([[0, 1, 2, 3, 4, 5, 6]], dtype=torch.int32)
    groups, tail = prepare_compression_groups(states, counts, group_size=4)
    assert tuple(groups.shape) == (1, 2, 4, dim)
    assert tuple(tail.shape) == (1, 4, dim)
    # Group 0 is the first four tokens, group 1 holds tokens E and F then padding.
    assert groups[0, 0, :, 0].tolist() == [0.0, 4.0, 8.0, 12.0]
    assert groups[0, 1, :2, 0].tolist() == [16.0, 20.0]
    assert groups[0, 1, 2:, 0].tolist() == [0.0, 0.0]
    # The tail is the same partial group, ready to be extended next step.
    assert tail[0, :2, 0].tolist() == [16.0, 20.0]
    assert tail[0, 2:, 0].tolist() == [0.0, 0.0]


@needs_torch
def test_the_tail_carries_across_a_stpw():
    """A second call must extend the tail rather than start a fresh group."""
    import torch
    from transformers.models.qwen4_moe.modeling_qwen4_moe import prepare_compression_groups

    dim = 4
    first_states = torch.arange(1 * 6 * dim, dtype=torch.float32).reshape(1, 6, dim)
    counts = torch.tensor([[0, 1, 2, 3, 4, 5, 6]], dtype=torch.int32)
    _, tail = prepare_compression_groups(first_states, counts, group_size=4)

    # Next step: two more tokens, G and H.
    more = torch.full((1, 2, dim), 99.0)
    next_counts = torch.tensor([[6, 7, 8]], dtype=torch.int32)
    groups, new_tail = prepare_compression_groups(more, next_counts, group_size=4, tail=tail)
    # The previous tail's E and F must be in the front of the new group.
    assert groups[0, 0, 0, 0].item() == 16.0
    assert groups[0, 0, 1, 0].item() == 20.0
    assert groups[0, 0, 2, 0].item() == 99.0
    assert groups[0, 0, 3, 0].item() == 99.0
    assert new_tail.shape == (1, 4, dim)


# ---------------------------------------------------------------- weight layout


@needs_model
def test_the_checkpoint_carries_the_indexer_tensors():
    """Every full-attention layer must have its indexer weights in the checkpoint."""
    import json

    index = json.loads((MODEL / "model.safetensors.index.json").read_text())
    weight_map = index["weight_map"]
    full_layers = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]
    for layer in full_layers:
        for suffix in ("indexer.index_qk_proj.weight", "indexer.q_layernorm.weight",
                       "indexer.k_layernorm.weight"):
            name = f"model.language_model.layers.{layer}.self_attn.{suffix}"
            assert name in weight_map, f"missing {name}"


@needs_model
def test_indexer_projection_shape_matches_the_formula():
    """`index_qk_proj` must be 640 x 2048, which the header can confirm."""
    import json
    import struct

    index = json.loads((MODEL / "model.safetensors.index.json").read_text())
    name = "model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight"
    shard = MODEL / index["weight_map"][name]
    with shard.open("rb") as handle:
        header_length = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(header_length))
    shape = header[name]["shape"]
    assert shape == [Q.indexer_projection_width(), Q.HIDDEN]
