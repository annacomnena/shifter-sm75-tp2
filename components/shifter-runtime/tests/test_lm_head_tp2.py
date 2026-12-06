"""EMB-02 acceptance: TP2 LM head and reference sampling.

The plan's acceptance line is "全词表 logits/采样正确、padding mask、W8A8 质量".
Three things change what this task is:

  The head is BF16, not int8. `lm_head` is in the checkpoint's
  `modules_to_not_convert`, so FP8 skipped it. The project note asking whether
  `int8-channel-h512`'s row slice carries the channel scale was a question about a
  format the head never uses, and the answer is that there is no channel scale to
  carry.

  The vocabulary divides evenly: 248320 by 2 and by 128. A TP2 split therefore
  needs no padding and the two halves are both exactly 124160 rows. The general
  padding path is still written down and tested, because a vocabulary that did not
  divide would otherwise produce logits for tokens a rank does not own.

  Sampling must run over the *assembled* logits. A per-rank softmax normalises
  each half separately, which is a different distribution; the max and the
  denominator have to be shared across both ranks. The test asserts that sampling
  from the concatenation equals sampling from a single-rank full matrix for the
  same draw, which is the property a serving path relies on when it avoids
  materialising the full matrix.
"""

import json
from pathlib import Path
import sys

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[3]
for _entry in (_REPO / "tools" / "quantization",):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

lm_head_tp2 = pytest.importorskip("lm_head_tp2")
L = lm_head_tp2

MODEL = _REPO / "models" / "Qwen4-35B-A3B-FP8"
HAS_MODEL = (MODEL / "model.safetensors.index.json").is_file()
needs_model = pytest.mark.skipif(not HAS_MODEL, reason="Qwen4 checkpoint not present")


# ---------------------------------------------------------------- the format question


@needs_model
def test_the_head_is_bf16_not_int8():
    """`lm_head` is in modules_to_not_convert, so it is plain BF16 in the checkpoint.

    The note that a TP2 split needs to confirm whether `int8-channel-h512`'s row
    slice carries its channel scale describes a format this tensor does not use.
    Reading the tensor's dtype and its presence in the exclusion list settles it
    with evidence rather than by consulting the note again.
    """
    import struct

    config = json.loads((MODEL / "config.json").read_text())
    excluded = config["quantization_config"]["modules_to_not_convert"]
    assert "lm_head" in excluded

    index = json.loads((MODEL / "model.safetensors.index.json").read_text())
    name = "lm_head.weight"
    assert name in index["weight_map"]
    shard = MODEL / index["weight_map"][name]
    with shard.open("rb") as handle:
        header_length = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(header_length))
    meta = header[name]
    assert meta["dtype"] == "BF16"
    assert meta["shape"] == [L.VOCAB, L.HIDDEN]


@needs_model
def test_the_head_has_no_channel_scale_tensor():
    """No `lm_head.weight_scale_inv`, which a channel-quantized head would carry."""
    index = json.loads((MODEL / "model.safetensors.index.json").read_text())
    names = [name for name in index["weight_map"] if "lm_head" in name]
    assert names == ["lm_head.weight"], f"unexpected extra head tensors: {names}"


def test_bits_per_weight_is_sixteen():
    assert L.BITS_PER_WEIGHT == 16


# ---------------------------------------------------------------- geometry


def test_partition_tiles_the_vocabulary():
    """The two row ranges must cover the vocabulary exactly."""
    L.check_partition()
    ranges = L.partition()
    assert ranges == [(0, 124160), (124160, 248320)]
    assert ranges[0][1] == ranges[1][0], "the halves must be adjacent"


def test_the_vocabulary_divides_by_two_and_by_128():
    """No padding is needed, so the tail has no special case."""
    assert L.VOCAB % 2 == 0
    assert L.VOCAB % 128 == 0
    assert L.vocab_divides(2) and L.vocab_divides(128)
    assert L.padded_vocab(2) == L.VOCAB


def test_a_vocabulary_that_does_not_divide_is_padded():
    """The general path: a vocabulary off the boundary must round up.

    Using 248320 hides this entirely, so a synthetic vocabulary exercises the
    branch that would otherwise be untested and silently wrong.
    """
    assert L.padded_vocab(tp=3, align=1, vocab=10) == 12
    assert L.padded_vocab(tp=2, align=1, vocab=11) == 12
    assert L.padded_vocab(tp=2, align=1, vocab=12) == 12


def test_pad_mask_marks_only_real_tokens():
    """For the shipped vocabulary every slot is real, so the mask is all True."""
    mask = L.pad_mask()
    assert mask.shape == (L.VOCAB,)
    assert mask.all()
    # With a synthetic short vocabulary the tail must be masked off.
    short = L.pad_mask(vocab=10, align=16)
    assert short.shape == (16,)
    assert short[:10].all() and not short[10:].any()


def test_pad_mask_can_never_be_sampled():
    """Padding logits become -inf, so their probability is exactly zero."""
    logits = np.zeros((1, 16))
    masked = L.apply_pad_mask(logits, vocab=10, align=16)
    probabilities = np.exp(L.log_softmax(masked))
    assert probabilities[0, 10:].sum() == 0.0
    assert np.isfinite(masked[0, :10]).all()


def test_pad_mask_rejects_a_width_mismatch():
    with pytest.raises(L.HeadError):
        L.apply_pad_mask(np.zeros((1, 8)), vocab=10, align=16)


def test_head_and_rank_sizes_match_the_checkpoint():
    """0.947 GiB total and 0.474 GiB per rank, which is what WP-01 modelled."""
    assert L.head_bytes() == 1_017_118_720
    assert L.head_bytes() / L.GIB == pytest.approx(0.947, abs=0.001)
    assert L.rank_bytes() == L.head_bytes() // 2
    assert L.rank_bytes() / L.GIB == pytest.approx(0.474, abs=0.001)
    assert L.rank_bytes() * 2 == L.head_bytes()


def test_peak_separates_weight_from_logits():
    """The weight is per rank and persistent; the logits are transient."""
    for tokens in (1, 128, 2048):
        peak = L.peak_bytes(tokens)
        assert peak["weight"] == L.rank_bytes()
        assert peak["logits"] == tokens * L.ROWS_PER_RANK * 2
        assert peak["total"] == peak["weight"] + peak["logits"]
    # At decode the logits are negligible; the weight dominates.
    assert L.peak_bytes(1)["logits"] < L.peak_bytes(1)["weight"] / 1000


# ---------------------------------------------------------------- logits


def _toy(vocab: int = 4096, hidden: int = 64, tokens: int = 3, seed: int = 0):
    rng = np.random.default_rng(seed)
    weight = rng.standard_normal((vocab, hidden)) * 0.02
    hidden_states = rng.standard_normal((tokens, hidden)) * 0.5
    return hidden_states, weight, vocab, hidden


@pytest.fixture
def toy(monkeypatch):
    """A small model with the same partition semantics as the real one."""
    def install(vocab=4096, hidden=64):
        monkeypatch.setattr(L, "VOCAB", vocab)
        monkeypatch.setattr(L, "HIDDEN", hidden)
        monkeypatch.setattr(L, "ROWS_PER_RANK", vocab // L.TP)
    yield install
    # monkeypatch restores the module constants automatically on teardown.


def test_partitioned_logits_equal_the_full_matrix(toy):
    """Concatenating the two ranks' outputs must reproduce the full product."""
    toy()
    hidden_states, weight, _, _ = _toy()
    parts = [L.local_logits(hidden_states, weight, rank) for rank in range(L.TP)]
    joined = np.concatenate(parts, axis=-1)
    full = hidden_states @ weight.T
    assert joined.shape == full.shape
    assert np.allclose(joined, full, atol=1e-12)


def test_each_rank_owns_a_contiguous_vocabulary_range(toy):
    """Rank 1's logits must be the second half, not an interleaved slice."""
    toy()
    hidden_states, weight, _, _ = _toy()
    first = L.local_logits(hidden_states, weight, 0)
    second = L.local_logits(hidden_states, weight, 1)
    assert np.allclose(first, hidden_states @ weight[:L.ROWS_PER_RANK].T)
    assert np.allclose(second, hidden_states @ weight[L.ROWS_PER_RANK:].T)


def test_local_logits_reject_a_wrong_width(toy):
    toy()
    hidden_states, weight, _, _ = _toy()
    with pytest.raises(L.HeadError):
        L.local_logits(hidden_states[:, :-1], weight, 0)


# ---------------------------------------------------------------- sampling


def test_greedy_agrees_between_assembled_and_full(toy):
    toy()
    hidden_states, weight, _, _ = _toy()
    full = L.full_logits(hidden_states, weight)
    joined = np.concatenate(
        [L.local_logits(hidden_states, weight, rank) for rank in range(L.TP)], axis=-1
    )
    assert np.array_equal(L.greedy(full), L.greedy(joined))


def test_log_softmax_normalises_over_the_whole_vocabulary(toy):
    """Each rank alone cannot normalise; the assembled matrix must sum to one."""
    toy()
    hidden_states, weight, _, _ = _toy()
    full = L.full_logits(hidden_states, weight)
    assert np.allclose(np.exp(L.log_softmax(full)).sum(axis=-1), 1.0)
    # A per-rank softmax would sum to one *per half*, which is a different
    # distribution and would bias sampling toward whichever half is warmer.
    for rank in range(L.TP):
        partial = L.local_logits(hidden_states, weight, rank)
        assert np.allclose(np.exp(L.log_softmax(partial)).sum(axis=-1), 1.0)
    first_half = L.local_logits(hidden_states, weight, 0)
    per_rank_weight = np.exp(L.log_softmax(first_half))[0, 0] * 0.5
    whole = np.exp(L.log_softmax(full))[0, 0]
    assert abs(per_rank_weight - whole) > 1e-9, (
        "per-rank and whole-vocabulary probabilities must differ; if they "
        "coincided the test would not distinguish the two normalisations"
    )


def test_sampling_is_reproducible_for_a_fixed_draw(toy):
    """Identical draws must give identical tokens, from both paths."""
    toy()
    hidden_states, weight, _, _ = _toy()
    left = L.sample_from_ranks(hidden_states, weight, np.random.default_rng(7),
                               temperature=0.9)
    right = L.sample(
        L.full_logits(hidden_states, weight), np.random.default_rng(7), temperature=0.9
    )
    assert np.array_equal(left, right)


def test_zero_temperature_is_greedy(toy):
    toy()
    hidden_states, weight, _, _ = _toy()
    full = L.full_logits(hidden_states, weight)
    assert np.array_equal(L.sample(full, np.random.default_rng(1), temperature=0.0),
                          L.greedy(full))


def test_top_k_restricts_the_support(toy):
    """Every sampled index must be inside the top-k set."""
    toy()
    hidden_states, weight, _, _ = _toy()
    full = L.full_logits(hidden_states, weight)
    k = 5
    for seed in range(20):
        token = L.sample(full, np.random.default_rng(seed), temperature=1.0, top_k=k)
        for row, chosen in enumerate(token):
            threshold = np.partition(full[row], -k)[-k]
            assert full[row, chosen] >= threshold


def test_apply_pad_mask_requires_the_assembled_width(toy):
    """A rank's half must be rejected rather than silently masked.

    A rank's slice is `padded/tp` wide, and the padding belongs to the last rank
    only, so masking has to happen after collection. Silently accepting a partial
    slice would either mask real tokens on the first rank or leave pad slots
    sampleable on the last, depending on which half was passed.
    """
    toy()
    hidden_states, weight, _, _ = _toy()
    half = L.local_logits(hidden_states, weight, 0)
    with pytest.raises(L.HeadError) as error:
        L.apply_pad_mask(half, vocab=10, align=16)
    assert "assembled" in str(error.value)


def test_sampling_never_returns_a_padded_index():
    """With a padded vocabulary the sampler must stay inside the real tokens."""
    logits = np.zeros((1, 16))
    masked = L.apply_pad_mask(logits, vocab=10, align=16)
    for seed in range(10):
        token = L.sample(masked, np.random.default_rng(seed), temperature=1.0)
        assert (token < 10).all(), "a padded slot was sampled"
    # The padded half carries exactly zero probability.
    assert np.exp(L.log_softmax(masked))[0, 10:].sum() == 0.0


# ---------------------------------------------------------------- config


@needs_model
def test_the_head_is_not_tied_to_the_embedding():
    """`tie_word_embeddings` is False, so the head is its own tensor.

    Tying would change the memory accounting: the head would not be a separate
    0.947 GiB but a slice of the embedding, and WP-01's budget line would be
    double-counted.
    """
    config = json.loads((MODEL / "config.json").read_text())
    text = config.get("text_config", config)
    assert text.get("tie_word_embeddings", config.get("tie_word_embeddings")) is False
    assert text["vocab_size"] == L.VOCAB
    assert text["eos_token_id"] == L.EOS_TOKEN_ID
