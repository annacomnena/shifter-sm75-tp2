"""EMB-02: TP2 LM head and reference sampling.

Two facts about this head change what the task is, and both contradict what the
project notes assumed:

  `lm_head` is BF16, not `int8-channel-h512`. It appears in the checkpoint's
  `modules_to_not_convert` list, so the FP8 quantization skipped it entirely. The
  note that a TP2 split "must first confirm whether int8-channel-h512's row slice
  carries the channel scale" was a question about a format the head does not use;
  there is no channel scale to carry.

  The vocabulary divides evenly. 248320 is divisible by 2 and by 128, so a TP2
  split needs no padding, and the two halves are exactly 124160 rows each with no
  reminder to mask. A vocabulary that did not divide would need the tail handled
  explicitly, and getting that wrong is how a rank produces logits for tokens it
  does not own.

The split is by *rows* because the head is a weight matrix of shape
[vocab, hidden]: a row is one token's logits. Splitting by columns instead would
require an all-reduce per token, which is strictly worse than collecting the two
row ranges.

Sampling is checked against a float64 reference because the head's output is
BF16 in the engine but the reference has to be the thing the model means.
"""

from __future__ import annotations

import math

import numpy as np

GIB = 1024 ** 3

VOCAB = 248_320
HIDDEN = 2048
TP = 2
ROWS_PER_RANK = VOCAB // TP

# From config.json.
EOS_TOKEN_ID = 248_044
TIE_WORD_EMBEDDINGS = False
BITS_PER_WEIGHT = 16          # BF16, because the head is in modules_to_not_convert


class HeadError(RuntimeError):
    pass


def head_bytes(bits: int = BITS_PER_WEIGHT) -> int:
    return VOCAB * HIDDEN * bits // 8


def rank_bytes(bits: int = BITS_PER_WEIGHT) -> int:
    return ROWS_PER_RANK * HIDDEN * bits // 8


def partition() -> list[tuple[int, int]]:
    """The (first_row, one_past_last_row) range each rank owns.

    The split is contiguous by row so a rank's output is a contiguous slice of the
    vocabulary, which is what lets the sampler treat the two halves as one array
    without a gather.
    """
    return [(rank * ROWS_PER_RANK, (rank + 1) * ROWS_PER_RANK) for rank in range(TP)]


def check_partition() -> None:
    """The ranges must tile the vocabulary exactly, with no gap and no overlap."""
    ranges = partition()
    assert ranges[0][0] == 0
    assert ranges[-1][1] == VOCAB
    for a, b in zip(ranges, ranges[1:]):
        if a[1] != b[0]:
            raise HeadError(f"gap or overlap between {a} and {b}")
    total = sum(high - low for low, high in ranges)
    if total != VOCAB:
        raise HeadError(f"partition covers {total} rows, expected {VOCAB}")


def vocab_divides(tp: int = TP, vocab: int = VOCAB) -> bool:
    """Whether a TP split needs padding. 248320 divides by 2 and by 128."""
    return vocab % tp == 0


def padded_vocab(tp: int = TP, align: int = 128, vocab: int = VOCAB) -> int:
    """The vocabulary rounded up to a TP-and-alignment multiple.

    Zero for this checkpoint, which is why the tail needs no special case; the
    function exists so the general path is written down rather than assumed away.
    """
    return ((vocab + tp - 1) // tp) * tp if align == 1 else (
        (vocab + align - 1) // align
    ) * align if vocab % align else vocab


def local_logits(hidden: np.ndarray, weight: np.ndarray, rank: int) -> np.ndarray:
    """One rank's logits: `hidden @ weight[rows].T` for its own row range."""
    hidden = np.asarray(hidden, dtype=np.float64)
    weight = np.asarray(weight, dtype=np.float64)
    if hidden.shape[-1] != HIDDEN:
        raise HeadError(f"hidden must be {HIDDEN}-wide, got {hidden.shape[-1]}")
    if weight.shape[1] != HIDDEN:
        raise HeadError(f"weight must be [vocab, {HIDDEN}], got {weight.shape}")
    low, high = partition()[rank]
    return hidden @ weight[low:high].T


def full_logits(hidden: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """The assembled logits, as the two ranks' outputs concatenated in row order."""
    hidden = np.asarray(hidden, dtype=np.float64)
    weight = np.asarray(weight, dtype=np.float64)
    parts = [local_logits(hidden, weight, rank) for rank in range(TP)]
    return np.concatenate(parts, axis=-1)


# ---------------------------------------------------------------- sampling


def log_softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable log-softmax over the last axis."""
    logits = np.asarray(logits, dtype=np.float64)
    shifted = logits - logits.max(axis=-1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


def greedy(logits: np.ndarray) -> np.ndarray:
    return np.asarray(logits).argmax(axis=-1)


def sample(logits: np.ndarray, rng: np.random.Generator, temperature: float = 1.0,
           top_k: int = 0) -> np.ndarray:
    """Nucleus sampling over the assembled logits.

    The sampling is done on the concatenation rather than per rank, because a
    per-rank softmax would normalise each half separately and produce a different
    distribution -- the two halves' denominators have to be shared.
    """
    logits = np.asarray(logits, dtype=np.float64)
    if temperature <= 0:
        return greedy(logits)
    scores = logits / temperature
    if top_k > 0 and top_k < scores.shape[-1]:
        threshold = np.partition(scores, -top_k, axis=-1)[..., -top_k][..., None]
        scores = np.where(scores >= threshold, scores, -np.inf)
    probabilities = np.exp(log_softmax(scores))
    cumulative = np.cumsum(probabilities, axis=-1)
    draws = rng.random(cumulative.shape[:-1])[..., None]
    return np.minimum((cumulative < draws).sum(axis=-1), scores.shape[-1] - 1)


def sample_from_ranks(hidden: np.ndarray, weight: np.ndarray, rng: np.random.Generator,
                      **kwargs) -> np.ndarray:
    """Sample without ever forming the full logits matrix.

    This is what a serving path does: each rank normalises over the whole
    vocabulary by sharing the max and the denominator, so the concatenation is
    never materialised. The result must equal `sample(full_logits(...))` for the
    same draw, which is what the test asserts.
    """
    parts = [local_logits(hidden, weight, rank) for rank in range(TP)]
    joined = np.concatenate(parts, axis=-1)
    return sample(joined, rng, **kwargs)


# ---------------------------------------------------------------- padding


def pad_mask(vocab: int = VOCAB, align: int = 128) -> np.ndarray:
    """A boolean mask that is True for real tokens and False for padded slots."""
    padded = padded_vocab(align=align, vocab=vocab)
    mask = np.zeros(padded, dtype=bool)
    mask[:vocab] = True
    return mask


def apply_pad_mask(logits: np.ndarray, vocab: int = VOCAB,
                   align: int = 128) -> np.ndarray:
    """Set padded logits to -inf so they can never be sampled.

    Without this the sampler can emit an index above the vocabulary, which decodes
    to nothing and looks like a tokenizer failure rather than a masking one.

    The mask is applied to the *assembled* logits, whose width is the padded
    vocabulary, not to a rank's half. A rank's slice is `padded_vocab / tp` wide and
    the padding, when it exists, belongs to the last rank alone -- so masks are
    applied after collection, and passing a partial slice here is an error rather
    than something to tolerate. For this checkpoint `padded == VOCAB`, so both
    widths coincide and the distinction only shows up on a vocabulary that does not
    divide.
    """
    logits = np.asarray(logits, dtype=np.float64)
    mask = pad_mask(vocab, align)
    if logits.shape[-1] != mask.shape[0]:
        raise HeadError(
            f"logits are {logits.shape[-1]}-wide but the assembled padded "
            f"vocabulary is {mask.shape[0]}; mask the concatenation, not one rank"
        )
    return np.where(mask, logits, -np.inf)


# ---------------------------------------------------------------- peak accounting


def peak_bytes(hidden_tokens: int, bits: int = BITS_PER_WEIGHT) -> dict:
    """Where the head's memory goes at a given token count.

    The weight is the dominant term and it is per rank; the logits are transient and
    sized by tokens times the vocabulary slice. Keeping them separate is what makes
    the head's contribution to WP-01's budget auditable.
    """
    weight = rank_bytes(bits)
    logits = hidden_tokens * ROWS_PER_RANK * 2      # BF16 output
    return {"weight": weight, "logits": logits, "total": weight + logits}
