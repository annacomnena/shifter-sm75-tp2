"""EMB-01 acceptance: token embedding on device and host.

The plan's acceptance line is "同源 row、alias、Host/Device 路径、Prefill/Decode 对拍".
An embedding is a gather, which is the operation where "it can't be wrong" is most
tempting and where every real failure still produces plausible floats:

  A gather copies, so the row for an id must be bit-identical to the table's row.
  `== 0.0` rather than a tolerance, for the same reason the PLE history and the
  n-gram rows use it: a word copy in a fixed order cannot differ by rounding.

  aliasing must not merge the embedding with the LM head. `tie_word_embeddings` is
  False, so they are separate tensors, and a deduplication pass that merged them
  would make a write to one silently change the other.

  The host and device paths must agree bit for bit. The host path is written as an
  explicit per-row copy rather than as vectorised indexing, so it cannot share
  code with the device path and make the comparison vacuous.

  Prefill and decode must agree bit for bit, including across chunk boundaries
  that do not divide the sequence evenly.

The hazard recorded as "carrying the embedding in host memory needs the int8
unpack path to read host pointers; after six Xids do not touch it soon" is about
`pquant_embedding`, which serves `PQ_INT8_CHANNEL_BF16`. Qwen4's embedding is
BF16 and selects the plain gather kernel, so that hazard sits on a path this model
never enters. Both halves of that claim are asserted against real evidence below:
the checkpoint's dtype and the kernel selection code.
"""

import json
from pathlib import Path
import re
import sys

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[3]
for _entry in (_REPO / "tools" / "quantization",):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

token_embedding_ref = pytest.importorskip("token_embedding_ref")
E = token_embedding_ref

MODEL = _REPO / "models" / "Qwen4-35B-A3B-FP8"
HAS_MODEL = (MODEL / "model.safetensors.index.json").is_file()
needs_model = pytest.mark.skipif(not HAS_MODEL, reason="Qwen4 checkpoint not present")

EMBEDDING_CU = (_REPO / "components" / "shifter-runtime" / "src" / "shifter" /
                "kernels" / "cuda" / "embedding" / "embedding.cu")


# ---------------------------------------------------------------- geometry


def test_table_is_one_gib_of_bf16():
    """0.947 GiB, the same figure WP-01 budgeted."""
    assert E.table_bytes() == 1_017_118_720
    assert E.table_bytes() / 2 ** 30 == pytest.approx(0.947, abs=0.001)
    assert E.row_bytes() == 4096, "one row of 2048 BF16 values"


def test_peaks_separate_table_from_gathered_rows():
    """The table is persistent; the rows are transient and small."""
    for tokens in (1, 128, 2048):
        peak = E.peak_bytes(tokens)
        assert peak["table"] == E.table_bytes()
        assert peak["rows"] == tokens * E.row_bytes()
        assert peak["total"] == peak["table"] + peak["rows"]
    # 2048 gathered rows are 8 MiB, four orders below the table.
    assert E.peak_bytes(2048)["rows"] / 2 ** 20 == 8.0
    assert E.peak_bytes(2048)["rows"] < E.table_bytes() / 100


# ---------------------------------------------------------------- the format hazard


@needs_model
def test_the_embedding_is_bf16_not_int8():
    """`embed_tokens` is in modules_to_not_convert, so no int8 unpack path is entered.

    This is what makes the recorded six-Xid hazard irrelevant to Qwen4: the
    dangerous code is `pquant_embedding`, which serves `PQ_INT8_CHANNEL_BF16`, and
    a BF16 table selects the plain gather kernel instead.
    """
    import struct

    config = json.loads((MODEL / "config.json").read_text())
    excluded = config["quantization_config"]["modules_to_not_convert"]
    assert "model.language_model.embed_tokens" in excluded

    index = json.loads((MODEL / "model.safetensors.index.json").read_text())
    name = "model.language_model.embed_tokens.weight"
    assert name in index["weight_map"]
    shard = MODEL / index["weight_map"][name]
    with shard.open("rb") as handle:
        header_length = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(header_length))
    meta = header[name]
    assert meta["dtype"] == "BF16"
    assert meta["shape"] == [E.VOCAB, E.HIDDEN]


def test_the_int8_path_is_a_separate_branch():
    """`embedding.cu` routes int8 to `pquant_embedding` and BF16 to a plain gather.

    Reading this rather than trusting memory, because the hazard's blast radius
    depends on which branch a BF16 table takes.
    """
    source = EMBEDDING_CU.read_text()
    assert "PQ_INT8_CHANNEL_BF16" in source
    assert "detail::pquant_embedding" in source
    # The BF16 case must call the gather launch, not the int8 dispatch.
    bf16_branch = source[source.index("case QType::BF16"):
                         source.index("case QType::BF16") + 1200]
    assert "launch_bf16_scalar" in bf16_branch or "select_bf16" in bf16_branch
    assert "pquant_embedding" not in bf16_branch


def test_the_selection_is_narrowed_before_the_switch():
    """The int8 dispatch happens before the qtype switch, so BF16 cannot reach it."""
    source = EMBEDDING_CU.read_text()
    int8_dispatch = source.index("detail::pquant_embedding")
    qtype_switch = source.index("switch (table.qtype)")
    assert int8_dispatch < qtype_switch, (
        "if the int8 dispatch moved after the switch it would become reachable "
        "from a BF16 path"
    )


# ---------------------------------------------------------------- same-source rows


def _table(rows: int = E.VOCAB, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.standard_normal((rows, E.HIDDEN)).astype(np.float32)


def test_gather_returns_the_table_row_bit_for_bit():
    """A gather is a copy, so the comparison is exact."""
    table = _table()
    for token in (0, 1, 12_345, E.VOCAB - 1):
        out = E.gather(table, np.array([token], dtype=np.int32))
        assert out.shape == (1, E.HIDDEN)
        assert np.array_equal(out[0], table[token]), f"row {token} differs"


def test_gather_of_a_long_sequence_is_exact_throughout():
    table = _table()
    ids = np.array([0, E.VOCAB - 1, 7, 7, 0, 100_000, E.VOCAB - 2], dtype=np.int32)
    out = E.gather(table, ids)
    for position, token in enumerate(ids):
        assert np.array_equal(out[position], table[token])


def test_repeated_ids_produce_repeated_rows():
    """Duplicated ids must copy the same row twice, not deduplicate."""
    table = _table()
    out = E.gather(table, np.array([5, 5, 5], dtype=np.int32))
    assert np.array_equal(out[0], out[1]) and np.array_equal(out[1], out[2])


# ---------------------------------------------------------------- aliasing


def test_embedding_and_head_must_not_share_storage():
    """`tie_word_embeddings` is False, so aliasing must leave them separate."""
    embedding = _table(seed=0)
    head = _table(seed=1)
    E.check_not_aliased(embedding, head)
    assert not E.shares_storage(embedding, head)


def test_an_aliased_pair_is_rejected():
    """If an aliasing pass merged them, the check must fail loudly."""
    embedding = _table(seed=0)
    head = embedding                  # the same buffer, which is what tie would do
    with pytest.raises(E.EmbeddingError) as error:
        E.check_not_aliased(embedding, head)
    assert "share storage" in str(error.value)
    assert E.shares_storage(embedding, head)


def test_a_view_counts_as_aliased():
    """A slice shares storage, so a dedup that produced a view is still a bug."""
    embedding = _table(seed=0)
    view = embedding[: E.VOCAB // 2]
    assert E.shares_storage(embedding, view)


@needs_model
def test_the_checkpoint_holds_two_distinct_tables():
    """Both tensors exist as separate buffers, which confirms the tie flag.

    They happen to live in the same shard file, so comparing shard names proves
    nothing -- my first version did that and failed. Two tensors in one safetensors
    file are still separate buffers, distinguished by their data_offsets ranges, so
    that is what the assertion checks. A tied model would carry only one tensor and
    the head would have no entry at all.
    """
    import struct

    config = json.loads((MODEL / "config.json").read_text())
    text = config.get("text_config", config)
    assert text.get("tie_word_embeddings", config.get("tie_word_embeddings")) is False

    index = json.loads((MODEL / "model.safetensors.index.json").read_text())
    weight_map = index["weight_map"]
    embedding_name = "model.language_model.embed_tokens.weight"
    head_name = "lm_head.weight"
    assert embedding_name in weight_map
    assert head_name in weight_map

    headers = {}
    for name in (embedding_name, head_name):
        shard = MODEL / weight_map[name]
        with shard.open("rb") as handle:
            header_length = struct.unpack("<Q", handle.read(8))[0]
            headers[name] = json.loads(handle.read(header_length))
    # Anchors are file-absolute in safetensors, so comparing them across the two
    # entries is meaningful even though both live in the same file.
    embedding_span = headers[embedding_name][embedding_name]["data_offsets"]
    head_span = headers[head_name][head_name]["data_offsets"]
    assert embedding_span != head_span
    assert embedding_span[1] <= head_span[0] or head_span[1] <= embedding_span[0], (
        "the two tables' byte ranges overlap, which would mean shared storage"
    )
    embedding_bytes = embedding_span[1] - embedding_span[0]
    head_bytes = head_span[1] - head_span[0]
    assert embedding_bytes == head_bytes == E.table_bytes()


# ---------------------------------------------------------------- host vs device


def test_host_and_device_paths_agree_exactly():
    """The host path is an explicit per-row copy, so agreement must be exact."""
    table = _table()
    ids = np.array([0, 17, 4_242, E.VOCAB - 1, 3, E.VOCAB // 2], dtype=np.int32)
    device = E.gather(table, ids)
    host = E.gather_host(table, ids)
    assert device.shape == host.shape
    assert np.array_equal(device, host), "host and device paths disagree"


def test_host_path_does_not_alias_the_table():
    """The output must be a copy, so writing to it must not touch the table."""
    table = _table()
    ids = np.array([9], dtype=np.int32)
    out = E.gather_host(table, ids)
    out[0, 0] = 12345.0
    assert table[9, 0] != 12345.0, "host gather returned a view instead of a copy"
    device_out = E.gather(table, ids)
    device_out[0, 0] = 54321.0
    assert table[9, 0] != 54321.0, "device gather returned a view instead of a copy"


# ---------------------------------------------------------------- prefill vs decode


def test_prefill_and_decode_agree_exactly():
    table = _table()
    ids = np.arange(20, dtype=np.int32) * 101
    assert np.array_equal(E.gather_prefill(table, ids, chunk=7),
                          E.gather_decode(table, ids))


def test_chunk_boundaries_do_not_change_the_result():
    """Every chunk size must produce identical rows, including uneven splits."""
    table = _table()
    ids = np.arange(13, dtype=np.int32) * 7
    baseline = E.gather(table, ids)
    for chunk in (1, 2, 3, 5, 7, 13, 100):
        assert np.array_equal(E.gather_prefill(table, ids, chunk=chunk), baseline), \
            f"chunk={chunk} differs"


def test_prefill_chunking_uses_zero_difference():
    """`== 0.0`, not a tolerance: a word copy cannot differ by rounding.

    The same discipline as the PLE nine-column history and the n-gram rows. Any
    non-zero difference means the rows were assembled differently, not that the
    arithmetic drifted.
    """
    table = _table()
    ids = np.array([3, 1, 4, 1, 5], dtype=np.int32)
    difference = E.gather_prefill(table, ids, chunk=2) - E.gather(table, ids)
    assert np.abs(difference).max() == 0.0


def test_empty_sequence_returns_an_empty_result():
    table = _table()
    empty = np.empty(0, dtype=np.int32)
    assert E.gather(table, empty).shape == (0, E.HIDDEN)
    assert E.gather_prefill(table, empty).shape == (0, E.HIDDEN)
    assert E.gather_decode(table, empty).shape == (0, E.HIDDEN)


# ---------------------------------------------------------------- validation


def test_out_of_range_ids_are_rejected():
    table = _table()
    with pytest.raises(E.EmbeddingError):
        E.gather(table, np.array([E.VOCAB]))
    with pytest.raises(E.EmbeddingError):
        E.gather(table, np.array([-1]))


def test_float_ids_are_rejected():
    table = _table()
    with pytest.raises(E.EmbeddingError):
        E.gather(table, np.array([1.5]))


def test_a_short_table_is_rejected():
    """A table with the wrong vocabulary would silently gather the wrong rows."""
    table = _table(rows=E.VOCAB - 1)
    with pytest.raises(E.EmbeddingError):
        E.gather(table, np.array([0]))


def test_a_non_positive_chunk_is_rejected():
    table = _table()
    with pytest.raises(E.EmbeddingError):
        E.gather_prefill(table, np.array([0]), chunk=0)
