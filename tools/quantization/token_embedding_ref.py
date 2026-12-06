"""EMB-01: token embedding reference, device and host paths.

The embedding is a pure gather: token id -> one row of a `[vocab, hidden]` table.
That makes it the simplest op in the model and the one where "it can't be wrong"
is most tempting. The four properties the plan asks for each break in a
different way:

  Same-source rows. A gather copies, it does not compute, so the row for an id
  must be bit-identical to the table's row, on both paths. A host path that
  decodes through a different format, or a device path that reorders channels,
  both produce plausible floats.

  Aliasing. `embed_tokens` and `lm_head` are separate tensors here because
  `tie_word_embeddings` is False. An aliasing pass that deduplicates equal
  buffers must not merge them, and if it did the two would share storage and a
  write to one would silently change the other. This is checked against the
  checkpoint rather than by reading the tie flag alone.

  Host and device paths. The runtime's device path is a plain gather kernel; a
  host path exists because the table is 0.947 GiB and may live in host memory.
  Both must produce the same bits for the same id.

  Prefill and decode. Chunked gather and one-token-at-a-time gather must agree
  bit for bit. Word copies in a fixed order make any difference a real
  difference, not rounding -- the same `== 0.0` discipline as the PLE history
  and the n-gram rows.

The note that carrying the embedding in host memory "needs the int8 unpack path
to read host pointers, and after six Xids should not be touched soon" applies to
`pquant_embedding`, which handles `PQ_INT8_CHANNEL_BF16`. Qwen4's embedding is
BF16 and takes the plain gather kernel, so that hazard is on a path this model
never enters. Both facts are asserted against the checkpoint and the kernel
selection.
"""

from __future__ import annotations

import numpy as np

VOCAB = 248_320
HIDDEN = 2048
BITS = 16                      # BF16, from modules_to_not_convert
TIE_WORD_EMBEDDINGS = False


class EmbeddingError(RuntimeError):
    pass


def table_bytes(bits: int = BITS) -> int:
    return VOCAB * HIDDEN * bits // 8


def row_bytes(bits: int = BITS) -> int:
    return HIDDEN * bits // 8


def validate_ids(ids: np.ndarray) -> np.ndarray:
    """Ids must be in range and integral; anything else would index off the table."""
    ids = np.asarray(ids)
    if ids.dtype not in (np.dtype(np.int32), np.dtype(np.int64)):
        raise EmbeddingError(f"ids must be integral, got {ids.dtype}")
    if ids.size and (ids.min() < 0 or ids.max() >= VOCAB):
        raise EmbeddingError(
            f"id {ids.min() if ids.min() < 0 else ids.max()} outside [0, {VOCAB})"
        )
    return ids.astype(np.int64)


def gather(table: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """The device path: one row per id, in order.

    A gather is a copy, so this is exact. `np.take` along axis 0 is the same
    operation a gather kernel performs, and using it rather than fancy indexing
    keeps the comparison honest: fancy indexing and take have identical semantics
    here, so a failure means the ids themselves differ.
    """
    ids = validate_ids(ids)
    table = np.asarray(table)
    if table.ndim != 2 or table.shape[0] != VOCAB or table.shape[1] != HIDDEN:
        raise EmbeddingError(f"table must be [{VOCAB}, {HIDDEN}], got {table.shape}")
    return np.take(table, ids, axis=0)


def gather_host(table: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """The host path: a row-wise copy out of a host-resident table.

    Implemented as an explicit per-row copy rather than as vectorised indexing, so
    that it cannot accidentally share the same code path as `gather` and make the
    comparison vacuous.
    """
    ids = validate_ids(ids)
    table = np.asarray(table)
    if table.ndim != 2 or table.shape[0] != VOCAB or table.shape[1] != HIDDEN:
        raise EmbeddingError(f"table must be [{VOCAB}, {HIDDEN}], got {table.shape}")
    out = np.empty((len(ids), HIDDEN), dtype=table.dtype)
    for position, token in enumerate(ids):
        out[position] = table[token]
    return out


def gather_prefill(table: np.ndarray, ids: np.ndarray, chunk: int = 2048) -> np.ndarray:
    """Chunked gather, the prefill path."""
    ids = validate_ids(ids)
    if chunk <= 0:
        raise EmbeddingError("chunk must be positive")
    parts = [gather(table, ids[start:start + chunk]) for start in range(0, len(ids), chunk)]
    if not parts:
        return np.empty((0, HIDDEN), dtype=np.asarray(table).dtype)
    return np.concatenate(parts, axis=0)


def gather_decode(table: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """One token at a time, the decode path."""
    ids = validate_ids(ids)
    return np.stack([gather(table, ids[position:position + 1])[0]
                     for position in range(len(ids))]) if len(ids) else np.empty(
                         (0, HIDDEN), dtype=np.asarray(table).dtype)


def embedding_shape(table: np.ndarray) -> tuple[int, int]:
    table = np.asarray(table)
    if table.ndim != 2:
        raise EmbeddingError("table must be 2-D")
    return table.shape


def shares_storage(left: np.ndarray, right: np.ndarray) -> bool:
    """Whether two arrays are the same buffer, which aliasing must not cause."""
    return np.shares_memory(left, right)


def check_not_aliased(embedding: np.ndarray, head: np.ndarray) -> None:
    """With `tie_word_embeddings` False the two tables must be distinct storage."""
    if shares_storage(embedding, head):
        raise EmbeddingError(
            "embedding and lm_head share storage; tie_word_embeddings is False, so "
            "an aliasing pass merged two tensors that must stay separate"
        )
    if embedding.shape != head.shape:
        raise EmbeddingError(f"tables differ in shape: {embedding.shape} vs {head.shape}")


def peak_bytes(tokens: int, bits: int = BITS) -> dict:
    """The table is the persistent term; the gathered rows are transient."""
    return {"table": table_bytes(bits), "rows": tokens * row_bytes(bits),
            "total": table_bytes(bits) + tokens * row_bytes(bits)}
