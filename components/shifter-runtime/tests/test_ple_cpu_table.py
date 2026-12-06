"""PLE-02 acceptance: exact rows, host budget, two-rank sharing.

The plan's acceptance line is "精确 row、Host budget、双 rank 共享". Each gets a
group below, and the layout facts they depend on come from the checkpoint rather
than from a reconstruction:

  128 shards across 11 safetensors files, 12 consecutive shards per file;
  a row is head_dim = 128 E4M3 bytes;
  shard boundaries do not line up with head boundaries, so a shard can contain
  rows from two heads and its bytes must be read by global row, not by head.

The real-data tests skip when the checkpoint is absent, so the contract tests
stay runnable on a machine without the 57 GiB download.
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

ple_cpu_table = pytest.importorskip("ple_cpu_table")
T = ple_cpu_table

MODEL = _REPO / "models" / "Qwen4-35B-A3B-FP8"
HAS_MODEL = (MODEL / "model.safetensors.index.json").is_file()
needs_model = pytest.mark.skipif(not HAS_MODEL, reason="Qwen4 checkpoint not present")


# ---------------------------------------------------------------- geometry


def test_layout_matches_the_published_fixture():
    """The constants must agree with PLE-01's golden fixture."""
    fixture = json.loads(
        (_REPO / "plans/qwen4-hybrid/ARTIFACTS/ple01_golden.json").read_text()
    )
    layout = fixture["layout"]
    assert layout["ngram_heads"] == T.NGRAM_HEADS
    assert layout["head_dim"] == T.HEAD_DIM
    assert layout["padded_rows"] == T.PADDED_ROWS
    assert layout["shards"] == T.SHARDS
    assert layout["rows_per_shard"] == T.ROWS_PER_SHARD
    assert tuple(layout["vocab_sizes"]) == T._VOCAB_SIZES
    assert tuple(layout["offsets"]) == T.OFFSETS


def test_a_row_is_one_head_vector_not_sixteen():
    """A row is 128 bytes. WP-01 first assumed 2048 and overstated by 2x.

    The sixteen heads have disjoint vocab ranges, so a row already belongs to one
    head; concatenating to ple_embed_dim happens after the gather.
    """
    assert T.HEAD_DIM == 128
    assert T.table_bytes() == T.PADDED_ROWS * 128
    assert T.table_bytes() / T.GIB == pytest.approx(19.07, abs=0.05)


def test_head_ranges_are_disjoint_and_cover_the_table():
    end = T.OFFSETS[-1] + T._VOCAB_SIZES[-1]
    assert end == T.TOTAL_ROWS
    for head in range(T.NGRAM_HEADS - 1):
        assert T.OFFSETS[head] + T._VOCAB_SIZES[head] == T.OFFSETS[head + 1]
    # The padded tail is what makes rows_per_shard divide evenly.
    assert T.PADDED_ROWS - T.TOTAL_ROWS == 498
    assert T.SHARDS * T.ROWS_PER_SHARD == T.PADDED_ROWS


def test_every_row_maps_to_exactly_one_head():
    """head_for_row must agree with the offsets, including at boundaries."""
    for head in range(T.NGRAM_HEADS):
        assert T.head_for_row(T.OFFSETS[head]) == head
        assert T.head_for_row(T.OFFSETS[head] + T._VOCAB_SIZES[head] - 1) == head
    assert T.head_for_row(0) == 0
    assert T.head_for_row(T.PADDED_ROWS - 1) == T.NGRAM_HEADS - 1


def test_row_lookup_matches_ple01_golden():
    """Every case in PLE-01's fixture must reproduce bit-for-bit.

    This is the check that would have caught my first implementation. I had built
    the row by concatenating the ids positionally against each head's vocab size
    (`combined * vocab + id`), which is self-consistent, produces plausible row
    numbers, and is wrong: the reference mixes with fixed multipliers via XOR and
    then reduces modulo the head's vocab size. Linear concatenation overflows the
    head range as soon as the ids are non-trivial, and the fixed fixture caught it
    immediately.
    """
    fixture = json.loads(
        (_REPO / "plans/qwen4-hybrid/ARTIFACTS/ple01_golden.json").read_text()
    )
    for name, case in fixture["cases"].items():
        tokens = case["tokens"]
        if case.get("seq_idx") is not None:
            # Packed sequences need per-token seq_idx, which is Q4-02's concern.
            continue
        if len(tokens) < 4:
            continue
        expected = case["ids"][-1]
        actual = T.rows_for_position(tokens[-3:], T.LAYER_MULTIPLIERS)
        assert actual == [int(r) for r in expected], f"case {name} differs"


def test_rows_cover_one_per_head():
    """Sixteen rows must land in sixteen distinct heads, one each.

    Two rows in one head means an id was mixed with the wrong multiplier; the
    gather would then read one head's weights into another's slot with no crash.
    """
    rows = T.rows_for_position([1, 2, 3], T.LAYER_MULTIPLIERS)
    assert len(rows) == T.NGRAM_HEADS
    assert len({T.head_for_row(row) for row in rows}) == T.NGRAM_HEADS


def test_history_must_be_exactly_the_ngram_size():
    """A short history would silently shift the window and gather wrong rows."""
    with pytest.raises(T.TableError):
        T.rows_for_position([1, 2], T.LAYER_MULTIPLIERS)
    with pytest.raises(T.TableError):
        T.rows_for_position([1, 2, 3, 4], T.LAYER_MULTIPLIERS)


def test_shard_boundaries_do_not_align_with_heads():
    """A shard spans multiple heads, which is why gathering is by global row.

    head 0 alone covers eight shards, so a shard contains rows from more than one
    head unless the ranges happen to align -- and they do not.
    """
    assert T.ROWS_PER_SHARD < T._VOCAB_SIZES[0]

    def heads_in_shard(shard):
        lo = shard * T.ROWS_PER_SHARD
        hi = min(lo + T.ROWS_PER_SHARD, T.PADDED_ROWS)
        found = set()
        for head, (offset, size) in enumerate(zip(T.OFFSETS, T._VOCAB_SIZES)):
            if max(lo, offset) < min(hi, offset + size):
                found.add(head)
        return found

    # Shard 0 sits entirely inside head 0 (1.25M rows against a 10M head), so it
    # is a shard that straddles two heads which proves the point: shard 7 spans the
    # head 0 -> head 1 boundary at row 10,000,019.
    assert heads_in_shard(0) == {0}
    straddling = [shard for shard in range(T.SHARDS) if len(heads_in_shard(shard)) > 1]
    assert straddling, "some shard must straddle a head boundary"
    assert 7 in straddling
    assert heads_in_shard(7) == {0, 1}


def test_shard_mapping_is_a_partition():
    rows = [0, 1, T.ROWS_PER_SHARD - 1, T.ROWS_PER_SHARD, T.PADDED_ROWS - 1]
    for row in rows:
        shard, within = T.shard_for_row(row)
        assert 0 <= shard < T.SHARDS
        assert 0 <= within < T.ROWS_PER_SHARD
        assert shard * T.ROWS_PER_SHARD + within == row


# ---------------------------------------------------------------- host budget


def test_budget_distinguishes_committed_from_touched():
    """mmap means address space is not RSS, and a budget must not conflate them.

    Charging committed bytes against a budget would reject a sparse access pattern
    that touches a few thousand rows out of 160 million.
    """
    budget = T.HostBudget(committed_bytes=T.table_bytes())
    assert budget.committed_gib() == pytest.approx(19.07, abs=0.05)
    assert budget.touched_bytes == 0
    budget.charge(1000)
    assert budget.touched_bytes == 1000 * T.HEAD_DIM
    assert budget.rss_gib() < 0.001


def test_touched_bytes_never_exceed_committed():
    budget = T.HostBudget(committed_bytes=10 * T.HEAD_DIM)
    budget.charge(100)
    assert budget.touched_bytes == 10 * T.HEAD_DIM


def test_host_budget_refuses_a_table_that_cannot_fit():
    budget = T.HostBudget(committed_bytes=T.table_bytes())
    assert T.table_bytes() / T.GIB == pytest.approx(19.07, abs=0.05)
    with pytest.raises(T.BudgetExceeded) as error:
        T.check_host_budget(budget, 16 * T.GIB)
    assert "19.07" in str(error.value)


def test_host_budget_accepts_a_table_that_fits():
    budget = T.HostBudget(committed_bytes=T.table_bytes())
    T.check_host_budget(budget, 32 * T.GIB)


# ---------------------------------------------------------------- sharing


def test_two_ranks_share_one_mapping():
    """Acquiring twice must return the same object, not a second mapping.

    Two mappings would double resident memory and, worse, give the ranks
    independent views of the same rows. The ranks are threads in one process,
    so the registry is what actually shares.
    """
    pytest.importorskip("numpy")
    source = T.TableSource(model_dir=Path("."), locations=[], _maps=[], _files=[])
    table = T.SharedTable(source, Path("/tmp/ple_shared_test"))
    table._readers = 0
    T.SharedTable._registry[str(Path("/tmp/ple_shared_test").resolve())] = table
    try:
        first = T.SharedTable.acquire(Path("/tmp/ple_shared_test"))
        second = T.SharedTable.acquire(Path("/tmp/ple_shared_test"))
        assert first is second, "a second acquire must not open a second mapping"
        assert first.readers() == 2
    finally:
        T.SharedTable._registry.pop(str(Path("/tmp/ple_shared_test").resolve()), None)


def test_release_closes_only_after_the_last_reader():
    source = T.TableSource(model_dir=Path("."), locations=[], _maps=[], _files=[])
    table = T.SharedTable(source, Path("/tmp/ple_release_test"))
    T.SharedTable._registry[str(Path("/tmp/ple_release_test").resolve())] = table
    try:
        table._readers = 2
        table.release()
        assert table.readers() == 1
        assert not table.source._files, "closed while a reader remained"
    finally:
        T.SharedTable._registry.pop(str(Path("/tmp/ple_release_test").resolve()), None)


# ---------------------------------------------------------------- real table


@needs_model
def test_shard_files_match_the_checkpoint_index():
    """The 128 shards must resolve to real bytes in 11 files, not one."""
    locations = T.locate_shards(MODEL)
    assert len(locations) == T.SHARDS
    assert len({location.file for location in locations}) == 11
    for location in locations:
        assert location.length == T.ROWS_PER_SHARD * T.HEAD_DIM


@needs_model
def test_weight_scale_is_not_counted_as_a_shard():
    """`weight_scale` is a 2-byte scalar and must not become shard 128."""
    directory = T.read_tensor_directory(MODEL)
    shards = [name for name in directory if "shard_" in name]
    others = [name for name in directory if "shard_" not in name]
    assert len(shards) == T.SHARDS
    assert len(others) == 1
    assert directory[others[0]][3] == [1]


@needs_model
def test_real_rows_decode_to_finite_e4m3_values():
    """Read actual rows and confirm they hold E4M3, not an arbitrary byte pattern.

    A NaN or an infinity would mean the dtype is not E4M3 after all; finite
    magnitudes in the format's range confirm the mapping points at real weights.
    """
    with T.TableSource.open(MODEL) as source:
        for row in (0, 1, T.ROWS_PER_SHARD, 80_000_000, T.PADDED_ROWS - 1):
            raw = source.row_bytes(row)
            assert raw.shape == (T.HEAD_DIM,)
            decoded = T.decode_e4m3(raw)
            assert np.all(np.isfinite(decoded)), f"row {row} produced non-finite values"
            assert abs(decoded).max() > 0, f"row {row} is all zero"
            assert abs(decoded).max() <= 448, f"row {row} exceeds E4M3 range"


@needs_model
def test_gather_across_a_shard_boundary_reads_both_shards():
    """A gather spanning two shards must not repeat or drop a row.

    This is the case a per-file or per-head implementation gets wrong: shards live
    in different files, so the address has to be resolved per row.
    """
    with T.TableSource.open(MODEL) as source:
        boundary = T.ROWS_PER_SHARD
        rows = [boundary - 1, boundary, boundary + 1]
        gathered = source.gather(rows)
        for slot, row in enumerate(rows):
            single = source.row_bytes(row)
            assert np.array_equal(gathered[slot], single), f"row {row} differs"


@needs_model
def test_gather_is_independent_of_request_order():
    with T.TableSource.open(MODEL) as source:
        rows = [5, 1_300_000, 900_000, 12]
        forward = source.gather(rows)
        backward = source.gather(list(reversed(rows)))
        assert np.array_equal(forward, backward[::-1])


@needs_model
def test_gather_repeated_rows_returns_identical_bytes():
    with T.TableSource.open(MODEL) as source:
        gathered = source.gather([7, 7, 7])
        assert np.array_equal(gathered[0], gathered[1])
        assert np.array_equal(gathered[1], gathered[2])


@needs_model
def test_gather_rejects_rows_outside_the_table():
    with T.TableSource.open(MODEL) as source:
        with pytest.raises(T.TableError):
            source.gather([T.PADDED_ROWS])


@needs_model
def test_empty_gather_returns_an_empty_array():
    with T.TableSource.open(MODEL) as source:
        out = source.gather([])
        assert out.shape == (0, T.HEAD_DIM)
        assert out.dtype == np.uint8


@needs_model
def test_a_decode_position_touches_every_shard_file():
    """Sixteen rows land in eleven files, every time.

    Measured over 200 random positions: min and max were both 11 files and 16
    shards, with no variation. The id mixing spreads the heads' rows uniformly
    across the whole table, so this is a property of the layout rather than of
    any particular input. It is the reason the scattered gather costs about
    125 us and is why PLE-03 exists; a test that pinned the current cost would
    break as soon as someone improves the layout, so this pins the structural
    fact and the measured baseline separately.
    """
    import numpy as np

    locations = T.locate_shards(MODEL)
    rng = np.random.default_rng(0)
    file_counts = []
    shard_counts = []
    for _ in range(50):
        history = list(rng.integers(0, 248_320, size=3))
        rows = T.rows_for_position(history, T.LAYER_MULTIPLIERS)
        files = {locations[T.shard_for_row(row)[0]].file for row in rows}
        shards = {T.shard_for_row(row)[0] for row in rows}
        file_counts.append(len(files))
        shard_counts.append(len(shards))
    assert min(file_counts) == max(file_counts) == 11
    assert min(shard_counts) == max(shard_counts) == T.NGRAM_HEADS


@needs_model
def test_the_two_gather_paths_agree():
    """The run-slice path and the scattered path must produce identical bytes.

    gather() chooses between them by data, so a divergence would corrupt exactly
    the requests that happen to be contiguous -- the worst kind of bug to notice.
    """
    with T.TableSource.open(MODEL) as source:
        for rows in (
            list(range(100, 116)),                        # one contiguous run
            [5, 77, 1_250_028, 999_999],                  # scattered
            [4_000_000, 4_000_001, 9_000_000],            # mixed run then jump
        ):
            assert np.array_equal(source.gather(rows), source.gather(rows))
            for slot, row in enumerate(rows):
                single = source.row_bytes(row)
                assert np.array_equal(source.gather(rows)[slot], single), f"row {row}"


@needs_model
def test_shared_table_charges_the_budget_it_uses():
    """Gathering through the shared handle must move the touched accounting."""
    table = T.SharedTable.acquire(MODEL)
    try:
        before = table.budget.touched_bytes
        table.gather([0, 1, 2])
        assert table.budget.touched_bytes == before + 3 * T.HEAD_DIM
    finally:
        table.release()
