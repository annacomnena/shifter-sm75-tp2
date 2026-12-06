"""PLE-03 acceptance: staging ring, prefetch accounting, and the cache verdict.

The plan's acceptance line is "stream 依赖、CPU/H2D/等待 wall、峰值；可回退".
Each has a group below. The important results are two negatives, both measured
rather than argued:

  * Prefetching cannot be made free at this size. The gather takes 38.3 us and
    a gather-plus-copy-plus-transfer pipeline takes 80.7 us, so the copy is
    visible. Worse, the naive way to overlap -- entering a `cuda.Stream` context
    per iteration -- costs about 42 us on its own and makes the pipeline slower
    than doing nothing, 143.8 us against 80.7 us once the stream is set outside
    the loop.

  * No cache is worth building. Consecutive decode positions share 0.00 of their
    sixteen rows and reuse 0.0017 of their page accesses, because the n-gram ids
    are mixed by a hash. A cache would be pure overhead.

Both negatives are encoded as tests that fail if the property changes, so a future
change that *does* create locality will surface as a failing test rather than as a
cache that silently does nothing.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[3]
for _entry in (_REPO / "tools" / "quantization",):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

ple_staging = pytest.importorskip("ple_staging")
S = ple_staging
ple_cpu_table = pytest.importorskip("ple_cpu_table")
T = ple_cpu_table

MODEL = _REPO / "models" / "Qwen4-35B-A3B-FP8"
HAS_MODEL = (MODEL / "model.safetensors.index.json").is_file()
needs_model = pytest.mark.skipif(not HAS_MODEL, reason="Qwen4 checkpoint not present")
needs_cuda = pytest.mark.skipif(
    pytest.importorskip("importlib").util.find_spec("torch") is None,
    reason="torch not installed",
)


# ---------------------------------------------------------------- staging ring


def test_ring_cycles_and_never_allocates_per_position():
    """A ring of fixed slots, cycled. Per-position allocation would grow without bound."""
    ring = S.StagingRing(slots=4, row_bytes=2048)
    assert [ring.next_slot() for _ in range(9)] == [0, 1, 2, 3, 0, 1, 2, 3, 0]


def test_ring_needs_two_slots_to_overlap():
    """One slot cannot overlap: filling it would race the in-flight transfer."""
    with pytest.raises(ValueError):
        S.StagingRing(slots=1, row_bytes=2048)


def test_ring_pinned_footprint_is_bounded():
    """The peak must be the ring, not the number of positions processed."""
    ring = S.StagingRing(slots=4, row_bytes=2048)
    assert ring.charge() == 4 * 2048 * 2
    # Sixteen kilobytes, not gigabytes: the ring must be negligible against the
    # 19 GiB table it stages rows from. My first version asserted < 1e-6 GiB, which
    # is 1 KiB and smaller than the ring itself.
    assert ring.charge() < 64 * 1024
    # Charging is a function of the ring, so it does not move as positions advance.
    for _ in range(1000):
        ring.next_slot()
    assert ring.charge() == 4 * 2048 * 2


def test_ring_slot_count_bounds_the_in_flight_transfers():
    """At most `slots` transfers may be outstanding, which is what bounds memory."""
    ring = S.StagingRing(slots=3, row_bytes=1024)
    seen = set()
    for _ in range(30):
        seen.add(ring.next_slot())
    assert seen == {0, 1, 2}


# ---------------------------------------------------------------- timing


def test_breakdown_shares_sum_to_one():
    timing = S.TimingBreakdown(cpu_gather=38.3, cpu_stage=8.8, h2d=7.3, wait=0.4)
    shares = timing.shares()
    assert sum(shares.values()) == pytest.approx(1.0)
    assert timing.total() == pytest.approx(38.3 + 8.8 + 7.3 + 0.4)


def test_breakdown_identifies_the_dominant_part():
    """The measurement has to name the bottleneck, or it does not guide anything."""
    timing = S.TimingBreakdown(cpu_gather=38.3, cpu_stage=8.8, h2d=7.3, wait=0.4)
    assert timing.dominant() == "cpu_gather"
    timing = S.TimingBreakdown(cpu_gather=1.0, cpu_stage=1.0, h2d=20.0, wait=0.4)
    assert timing.dominant() == "h2d"


def test_empty_breakdown_does_not_divide_by_zero():
    timing = S.TimingBreakdown()
    assert timing.total() == 0.0
    assert all(value == 0.0 for value in timing.shares().values())


# ---------------------------------------------------------------- the two negatives


def test_pinning_does_not_help_a_decode_sized_transfer():
    """2 KiB is below the crossover, and the measurement says pinning is slower.

    7.3 us pinned against 6.7 us pageable: at this size the transfer is launch
    latency, not bandwidth. This is why the staging ring is justified for
    `non_blocking` overlap rather than for throughput.
    """
    assert not S.pinned_helps(2048)
    assert not S.pinned_helps(4096)
    assert S.pinned_helps(S.PINNED_CROSSOVER_BYTES)
    # The measured crossover is where bandwidth overtakes latency.
    assert S.PINNED_CROSSOVER_BYTES == 32 * 1024


def test_measured_numbers_are_the_ones_in_the_decision():
    """The constants must be the measurements, not preferences.

    If someone improves the gather, this test should be updated with a new
    measurement rather than quietly relaxed.
    """
    assert S.MEASURED_GATHER_MICROS == pytest.approx(38.3)
    assert S.MEASURED_PIPELINE_MICROS == pytest.approx(80.7)
    # The pipeline is slower than the gather alone, and that is the finding.
    assert S.MEASURED_PIPELINE_MICROS > S.MEASURED_GATHER_MICROS
    # The stream switch alone costs more than the gather it was hiding.
    assert S.MEASURED_STREAM_SWITCH_MICROS > S.MEASURED_GATHER_MICROS


def test_stream_switch_dominates_so_switching_must_happen_once():
    """The measured switch cost is larger than the gather, which forbids per-iteration switching."""
    assert S.MEASURED_STREAM_SWITCH_MICROS / S.MEASURED_GATHER_MICROS > 1.0


# ---------------------------------------------------------------- cache verdict


def test_measured_locality_is_effectively_zero():
    """The reuse figures that make a cache pointless."""
    assert S.MEASURED_ROW_OVERLAP == 0.00
    assert S.MEASURED_PAGE_REUSE < 0.01


def test_cache_verdict_rejects_the_measured_locality():
    assert not S.cache_is_worthwhile(S.MEASURED_ROW_OVERLAP, S.MEASURED_PAGE_REUSE)


def test_cache_verdict_accepts_a_counterfactual_with_locality():
    """The verdict must be able to say yes, or it is not a decision.

    A context where sixteen positions repeat the same rows would reuse all of
    them; that has to be recognised as worthwhile.
    """
    assert S.cache_is_worthwhile(row_overlap=16.0, page_reuse=0.0)
    assert S.cache_is_worthwhile(row_overlap=0.0, page_reuse=0.5)


def test_reuse_of_positions_reports_full_overlap_for_repeats():
    """A synthetic case with known overlap, to check the measurement itself."""
    positions = [[1, 2, 3]] * 10
    rows_for = lambda position: position     # noqa: E731 - deliberate one-liner
    overlap, _ = S.reuse_of_positions(positions, rows_for)
    assert overlap == 3.0


def test_reuse_of_positions_reports_zero_for_disjoint_sets():
    positions = [[index * 10 + offset for offset in range(3)] for index in range(10)]
    rows_for = lambda position: position     # noqa: E731
    overlap, _ = S.reuse_of_positions(positions, rows_for)
    assert overlap == 0.0


@needs_model
def test_real_positions_have_no_row_overlap():
    """Measured on the checkpoint's actual layout rather than on a synthetic input."""
    rng = np.random.default_rng(0)
    positions = [[int(v) for v in rng.integers(0, 248_320, size=3)] for _ in range(200)]
    rows_for = lambda history: T.rows_for_position(history, T.LAYER_MULTIPLIERS)  # noqa: E731
    overlap, reuse = S.reuse_of_positions(positions, rows_for)
    assert overlap < 1.0, f"rows overlap by {overlap}, a cache might now pay"
    assert reuse < 0.05, f"page reuse is {reuse}, a cache might now pay"
    assert not S.cache_is_worthwhile(overlap, reuse)


@needs_model
def test_real_positions_touch_every_shard():
    """A decode position crosses all eleven shard files, which bounds any layout trick."""
    locations = T.locate_shards(MODEL)
    rng = np.random.default_rng(1)
    for _ in range(20):
        history = [int(v) for v in rng.integers(0, 248_320, size=3)]
        rows = T.rows_for_position(history, T.LAYER_MULTIPLIERS)
        files = {locations[T.shard_for_row(row)[0]].file for row in rows}
        assert len(files) == 11


# ---------------------------------------------------------------- measured on the box


@needs_cuda
@pytest.mark.skipif(not __import__("torch").cuda.is_available(), reason="CUDA required")
def test_gather_measures_where_the_constant_says():
    """Re-measure the gather and compare against the recorded figure.

    A wide band is intentional: this runs on whatever device is present and its
    only job is to catch an order-of-magnitude regression, not to police noise.
    """
    import torch

    if not HAS_MODEL:
        pytest.skip("checkpoint not present")
    device = torch.device("cuda", torch.cuda.device_count() - 1)
    with T.TableSource.open(MODEL) as source:
        rows = T.rows_for_position([1, 2, 3], T.LAYER_MULTIPLIERS)
        measured = S.measure_gather(source.gather, rows, iterations=100)
    assert measured * 1e6 < S.MEASURED_GATHER_MICROS * 3.0, (
        f"gather took {measured * 1e6:.1f} us against a recorded {S.MEASURED_GATHER_MICROS} us"
    )


@needs_cuda
@pytest.mark.skipif(not __import__("torch").cuda.is_available(), reason="CUDA required")
def test_pinned_ring_holds_the_bytes_and_copies_them():
    """A real pinned ring must round-trip the gathered bytes to device memory."""
    import torch

    if not HAS_MODEL:
        pytest.skip("checkpoint not present")
    device = torch.device("cuda", torch.cuda.device_count() - 1)
    with T.TableSource.open(MODEL) as source:
        rows = T.rows_for_position([4, 5, 6], T.LAYER_MULTIPLIERS)
        gathered = source.gather(rows).reshape(-1)
        ring = S.StagingRing(slots=2, row_bytes=gathered.size)
        for _ in range(2):
            ring.pinned.append(torch.empty(gathered.size, dtype=torch.uint8).pin_memory())
            ring.device.append(torch.empty(gathered.size, dtype=torch.uint8, device=device))
        slot = ring.next_slot()
        ring.pinned[slot].copy_(torch.as_tensor(gathered))
        ring.device[slot].copy_(ring.pinned[slot], non_blocking=True)
        torch.cuda.synchronize(device)
        assert np.array_equal(ring.device[slot].cpu().numpy(), gathered)
        assert ring.resident_bytes() == 2 * gathered.size
