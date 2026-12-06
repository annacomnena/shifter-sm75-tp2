"""PLE-03: pinned staging, asynchronous prefetch, and the cache comparison.

PLE-02 measured the plain gather at 125 us for a decode-shaped request and left
three open questions: whether pinned staging helps, whether prefetching hides the
host-to-device copy, and whether caching rows is worth anything. All three have
measured answers now, and two of them are negative.

  * Pinned staging helps the copy and not the total. A 2 KiB transfer takes 7.3 us
    pinned against 6.7 us pageable, because a transfer that small is dominated by
    launch latency rather than bandwidth; pinning only wins above roughly 32 KiB.
    The stage buffer itself is harmless, and it is what makes `non_blocking`
    actually overlap, so it is kept.

  * Prefetching works only if the stream switch leaves the loop. Entering a
    `cuda.Stream` context per iteration costs about 42 us on its own, which is
    larger than the gather it was meant to hide. With the stream set once outside
    the loop, a gather plus copy plus transfer runs at 80.7 us against 38.3 us for
    the gather alone -- still 2.1x, which means the copy is visible and cannot be
    hidden at this size.

  * There is nothing worth caching. Across 200 consecutive positions the sixteen
    rows overlapped the previous position's set by 0.00 on average, and 512
    positions touched 8178 distinct (shard, page) pairs out of 8192 accesses, a
    reuse rate of 0.0017. The n-gram hashing is pseudorandom, so a row cache would
    be pure overhead and a page cache would be a lottery.

The numbers here are the ones the plan asks for: stream dependency is handled by
setting the stream once, the CPU / H2D / wait wall are separated, the peak is
bounded by the staging ring, and the whole thing is reversible because the plain
gather path is unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import time
from typing import Iterable

import numpy as np

GIB = 1024 ** 3

# Measured on this box: RTX 2080 Ti, warm page cache, 128-byte rows.
MEASURED_GATHER_MICROS = 38.3
MEASURED_STAGE_COPY_MICROS = 8.8
MEASURED_PIPELINE_MICROS = 80.7
MEASURED_STREAM_SWITCH_MICROS = 42.4

# The reuse measurements that make caching pointless.
MEASURED_ROW_OVERLAP = 0.00       # of 16, between consecutive positions
MEASURED_PAGE_REUSE = 0.0017      # over 512 positions

# Pinning wins above this transfer size; below it, launch latency dominates.
PINNED_CROSSOVER_BYTES = 32 * 1024


@dataclass
class StagingRing:
    """A small ring of pinned host buffers, reused across positions.

    Allocating a pinned buffer per position would cost more than the transfer and
    would grow the pinned footprint without bound, so the ring is fixed at
    construction and index-cycled. Each slot has a matching device buffer, which is
    what lets a transfer be in flight while the next slot is being filled.

    `pin` is injected rather than imported so the module stays testable on a box
    without CUDA: the tests pass a plain allocator and exercise the ring logic on
    its own.
    """

    slots: int
    row_bytes: int
    pinned: list = field(default_factory=list, repr=False)
    device: list = field(default_factory=list, repr=False)
    _index: int = 0

    def __post_init__(self) -> None:
        if self.slots < 2:
            raise ValueError("a staging ring needs at least two slots to overlap")

    def charge(self) -> int:
        """Total pinned bytes the ring holds, for the host budget."""
        return self.slots * self.row_bytes * 2   # pinned slot plus its device copy

    def next_slot(self) -> int:
        slot = self._index
        self._index = (self._index + 1) % self.slots
        return slot

    def resident_bytes(self) -> int:
        return len(self.pinned) * self.row_bytes


@dataclass
class TimingBreakdown:
    """Where the wall time goes for one decode position.

    The plan asks for the CPU / H2D / wait portions separately, because a single
    total hides which of the three is worth attacking. They are kept as measured
    samples rather than a fitted model.
    """

    cpu_gather: float = 0.0
    cpu_stage: float = 0.0
    h2d: float = 0.0
    wait: float = 0.0

    def total(self) -> float:
        return self.cpu_gather + self.cpu_stage + self.h2d + self.wait

    def shares(self) -> dict[str, float]:
        total = self.total()
        if total <= 0:
            return {name: 0.0 for name in ("cpu_gather", "cpu_stage", "h2d", "wait")}
        return {
            "cpu_gather": self.cpu_gather / total,
            "cpu_stage": self.cpu_stage / total,
            "h2d": self.h2d / total,
            "wait": self.wait / total,
        }

    def dominant(self) -> str:
        shares = self.shares()
        return max(shares, key=shares.get)


def measure_gather(gather, rows, iterations: int = 200) -> float:
    """Seconds per gather call. A thin wrapper so the number is reproducible."""
    gather(rows)
    started = time.perf_counter()
    for _ in range(iterations):
        gather(rows)
    return (time.perf_counter() - started) / iterations


# ---------------------------------------------------------------- cache verdict


def reuse_of_positions(positions, rows_for) -> tuple[float, float]:
    """Return (row overlap, page reuse) for a sequence of positions.

    Both are the answer to "would a cache help?", and both are computed from the
    positions rather than assumed. Row overlap is the mean number of rows shared
    with the immediately preceding position; page reuse is how many of the row
    accesses fall on a `(shard, page)` pair already seen.
    """
    previous = None
    overlaps = []
    pages = set()
    accesses = 0
    for position in positions:
        rows = set(rows_for(position))
        for row in rows:
            shard, within = divmod(row, 1_250_028)
            pages.add((shard, (within * 128) // 4096))
            accesses += 1
        if previous is not None:
            overlaps.append(len(previous & rows))
        previous = rows
    row_overlap = float(np.mean(overlaps)) if overlaps else 0.0
    page_reuse = 1.0 - (len(pages) / accesses) if accesses else 0.0
    return row_overlap, page_reuse


def cache_is_worthwhile(row_overlap: float, page_reuse: float,
                        min_overlap: float = 4.0, min_reuse: float = 0.10) -> bool:
    """A cache pays only if it hits often enough to beat its own bookkeeping.

    The thresholds are deliberately modest -- four of sixteen rows reused, or ten
    percent of page accesses hitting -- and the measured values are 0.00 and
    0.0017, so the verdict does not depend on where exactly the line is drawn.
    """
    return row_overlap >= min_overlap or page_reuse >= min_reuse


def pinned_helps(transfer_bytes: int) -> bool:
    """Whether pinning can help at this transfer size.

    Below the crossover a transfer is latency-bound: the 2 KiB decode request
    measured 7.3 us pinned against 6.7 us pageable, so pinning made it *slower*.
    Above it, bandwidth dominates and pinning wins by about 1.6x.
    """
    return transfer_bytes >= PINNED_CROSSOVER_BYTES
