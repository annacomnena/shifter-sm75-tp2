"""PLE-02: one CPU-resident n-gram table, mmap-backed, synchronous gather.

The plan asks for three things: exact rows, a host budget, and sharing
between the two ranks. The table is 19.07 GiB, which does not fit on the GPU
alongside the routed experts (WP-01 showed EP2 rank 0 at 12.70 GiB of 19.50
usable), so it lives on the host and every rank reads the same copy.

Two design points worth stating up front, because both are consequences of the
checkpoint's actual layout rather than of a chosen abstraction:

  * The 128 shards are *not* in one file. They are spread across 11 safetensors
    files, 12 consecutive shards each. A row's address is therefore
    (file, byte offset) and a gather has to resolve that before it can read.

  * A row is head_dim = 128 E4M3 bytes, not ple_embed_dim = 2048. The sixteen
    n-gram heads have disjoint vocab ranges, so each row already belongs to
    exactly one head; the "concatenation" that produces 2048 happens after the
    gather, not in the table. WP-01 caught a 2x overestimate from getting this
    backwards.

gather() is the operation the decode path will call each step, so its cost is
per-token and worth measuring rather than assuming: one row is 128 bytes, and
a request touches at most ngram_heads rows.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
import struct
import sys
from typing import Iterable, Sequence

import numpy as np

GIB = 1024 ** 3

# From PLE-01's golden fixture and the checkpoint's ngram_embedding tensors.
NGRAM_HEADS = 16
HEAD_DIM = 128
TOTAL_ROWS = 160_003_086
PADDED_ROWS = 160_003_584
SHARDS = 128
ROWS_PER_SHARD = 1_250_028
PLE_EMBED_DIM = 2048

# From PLE-01's golden fixture; required by the id mixing in rows_for_position.
LAYER_MULTIPLIERS = (23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071)

# Each distinct n-gram id maps to a row; the heads have disjoint ranges.
_VOCAB_SIZES = (
    10_000_019, 10_000_079, 10_000_103, 10_000_121, 10_000_139, 10_000_141,
    10_000_169, 10_000_189, 10_000_223, 10_000_229, 10_000_247, 10_000_253,
    10_000_261, 10_000_271, 10_000_303, 10_000_339,
)


class TableError(RuntimeError):
    """The table is missing, truncated, or laid out differently than expected."""


def _offsets() -> tuple[int, ...]:
    out, running = [], 0
    for size in _VOCAB_SIZES:
        out.append(running)
        running += size
    return tuple(out)


OFFSETS = _offsets()


def rows_for_position(
    history: Sequence[int],
    multipliers: Sequence[int],
    eos_token_id: int = 248_044,
    ngram_size: int = 3,
) -> list[int]:
    """The sixteen global rows a position needs.

    Delegates the id mixing to PLE-01's reference implementation rather than
    reimplementing it. My first version combined the ids positionally against
    the head vocab size (`combined * vocab + id`), which is self-consistent and
    wrong: the reference mixes with fixed multipliers via XOR and then reduces
    modulo each head's vocab size,

        mixed = t0*m[0] XOR t1*m[1] XOR ... XOR t_{k-1}*m[k-1]
        row   = mixed % vocab_size[head] + offset[head]

    so `row` is already a global row and there is no per-head index to build.
    Linear concatenation overflows the head range for any non-trivial id.
    """
    # PLE-01's reference lives one directory up (tools/, not tools/quantization).
    _tools = Path(__file__).resolve().parents[1]
    if str(_tools) not in sys.path:
        sys.path.insert(0, str(_tools))
    from qwen4_ngram_ref import build_head_layout, ngram_ids

    layout = build_head_layout(
        ngram_size=ngram_size,
        heads_per_ngram=NGRAM_HEADS // (ngram_size - 1),
        ple_embed_dim=PLE_EMBED_DIM,
        ple_layer_index=0,
    )
    tokens = list(history)
    if len(tokens) != ngram_size:
        raise TableError(
            f"history must hold exactly {ngram_size} tokens (the "
            f"{ngram_size - 1} context tokens plus the current one), got {len(tokens)}"
        )
    per_position = ngram_ids(
        tokens,
        layout,
        list(multipliers),
        ngram_size=ngram_size,
        eos_token_id=eos_token_id,
    )
    # The reference emits rows for every token it is given; only the last
    # position is the one being decoded, so take the final entry.
    rows = [int(row) for row in per_position[-1]]
    for row in rows:
        if not 0 <= row < PADDED_ROWS:
            raise TableError(f"reference produced row {row} outside [0, {PADDED_ROWS})")
    return rows


def head_for_row(row: int) -> int:
    """Which head owns a global row. Needed to know the row's byte length is uniform."""
    if not 0 <= row < PADDED_ROWS:
        raise TableError(f"row {row} outside [0, {PADDED_ROWS})")
    for head in range(NGRAM_HEADS - 1, -1, -1):
        if row >= OFFSETS[head]:
            return head
    raise TableError(f"row {row} matched no head")


def shard_for_row(row: int) -> tuple[int, int]:
    """Map a global row to (shard, row within shard)."""
    if not 0 <= row < PADDED_ROWS:
        raise TableError(f"row {row} outside [0, {PADDED_ROWS})")
    return row // ROWS_PER_SHARD, row % ROWS_PER_SHARD


@dataclass(frozen=True)
class ShardLocation:
    """Where a shard's bytes actually live."""

    shard: int
    file: str
    offset: int
    length: int


def read_tensor_directory(model_dir: Path) -> dict[str, tuple[str, int, int, list[int]]]:
    """Read each safetensors header once and return name -> (file, offset, len, shape)."""
    model_dir = Path(model_dir)
    index_path = model_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        raise TableError(f"missing {index_path}")
    weight_map = json.loads(index_path.read_text())["weight_map"]

    headers: dict[str, dict] = {}
    out: dict[str, tuple[str, int, int, list[int]]] = {}
    for name, shard_file in weight_map.items():
        if "ngram_embedding" not in name:
            continue
        if shard_file not in headers:
            path = model_dir / shard_file
            if not path.is_file():
                raise TableError(f"missing shard file {path}")
            with path.open("rb") as handle:
                size = struct.unpack("<Q", handle.read(8))[0]
                headers[shard_file] = json.loads(handle.read(size))
        meta = headers[shard_file][name]
        begin, end = meta["data_offsets"]
        out[name] = (shard_file, begin, end - begin, list(meta["shape"]))
    return out


def locate_shards(model_dir: Path) -> list[ShardLocation]:
    """Resolve all 128 shards to file and byte offset, and check the layout."""
    directory = read_tensor_directory(model_dir)
    locations: dict[int, ShardLocation] = {}
    for name, (shard_file, offset, length, shape) in directory.items():
        tail = name.rsplit("ngram_embedding.", 1)[-1]
        if not tail.startswith("shard_"):
            # `weight_scale` is a 2-byte scalar, not a shard.
            continue
        index = int(tail.split(".")[0].split("_")[1])
        if index in locations:
            raise TableError(f"duplicate shard {index}")
        if len(shape) != 2 or shape[1] != HEAD_DIM:
            raise TableError(f"shard {index} has shape {shape}, expected [rows, {HEAD_DIM}]")
        locations[index] = ShardLocation(index, shard_file, offset, length)

    missing = set(range(SHARDS)) - set(locations)
    if missing:
        raise TableError(f"missing shards {sorted(missing)[:8]}")
    expected = ROWS_PER_SHARD * HEAD_DIM
    for index, location in sorted(locations.items()):
        if index < SHARDS - 1 and location.length != expected:
            raise TableError(
                f"shard {index} is {location.length} bytes, expected {expected}"
            )
    return [locations[i] for i in range(SHARDS)]


def table_bytes() -> int:
    """The table's total size, computed from geometry rather than assumed."""
    return PADDED_ROWS * HEAD_DIM


@dataclass
class TableSource:
    """Mmap-backed, read-only view over the shard files.

    Nothing is copied at open time: `mmap` maps the pages and the operating system
    decides when to fault them in. That is what keeps the host budget honest --
    RSS grows as rows are touched rather than jumping by 19 GiB on startup.
    """

    model_dir: Path
    locations: list[ShardLocation]
    _maps: list[np.ndarray] = field(default_factory=list, repr=False)
    _files: list = field(default_factory=list, repr=False)
    _data_start: dict = field(default_factory=dict, repr=False)

    @classmethod
    def open(cls, model_dir: Path) -> "TableSource":
        model_dir = Path(model_dir)
        locations = locate_shards(model_dir)
        source = cls(model_dir=model_dir, locations=locations)
        files: dict[str, object] = {}
        maps: dict[str, np.ndarray] = {}
        data_starts: dict[str, int] = {}
        try:
            for location in locations:
                if location.file in files:
                    continue
                path = model_dir / location.file
                handle = path.open("rb")
                # The safetensors header length is the first 8 bytes, so the data
                # section begins at 8 + header_length. Read it with its own handle
                # rather than reusing the mmap's file object, so the offset cannot
                # be disturbed by a later read.
                with path.open("rb") as probe:
                    header_length = struct.unpack("<Q", probe.read(8))[0]
                data_starts[location.file] = 8 + header_length
                maps[location.file] = np.memmap(path, dtype=np.uint8, mode="r", offset=0)
                files[location.file] = handle
        except Exception:
            for handle in files.values():
                handle.close()
            raise
        source._files = list(files.values())
        source._data_start = data_starts
        source._maps = maps
        return source

    def close(self) -> None:
        for handle in self._files:
            handle.close()
        self._files.clear()
        for name in list(self._maps):
            del self._maps[name]
        self._maps.clear()

    def __enter__(self) -> "TableSource":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def address_of(self, row: int) -> tuple[str, int]:
        """Map a global row to (file, byte offset). Precomputable and reusable."""
        shard, within = shard_for_row(row)
        location = self.locations[shard]
        return location.file, self._data_start[location.file] + location.offset + within * HEAD_DIM

    def row_bytes(self, row: int) -> np.ndarray:
        """Copy one row out. A copy, not a view: mmap pages must not be held."""
        file, base = self.address_of(row)
        return np.asarray(self._maps[file][base : base + HEAD_DIM]).copy()

    def gather(self, rows: Iterable[int]) -> np.ndarray:
        """Gather many rows into one (n, HEAD_DIM) array of raw E4M3 bytes.

        Three paths, because the costs behave differently and neither extreme is
        right for the other:

          * One ascending run (contiguous prefill): a single slice, 13.2 us for
            1024 rows. Reading those rows one at a time costs 2637 us, so this
            path is worth detecting -- 202x.
          * Fully fragmented (decode: sixteen rows, one per head): one scalar slice
            per row, about 40 us. Grouping them by shard with a fancy index cost
            125.9 us for the same result, because numpy's argsort/unique/flatnonzero
            machinery was 84 us of pure overhead at that size.
          * Mixed: sort, coalesce runs, one slice per run.

        The scans are over the caller's list of ints rather than over numpy arrays
        because `int(index[slot])` extracts a numpy scalar per row at about 1.3 us,
        and building `values[1:]` allocates a temporary as large as the request.

        An earlier version of this method was replaced three times while tuning and
        left duplicate definitions in the file; the timing runs silently kept using
        the last one, which is why the numbers refused to move. There is now exactly
        one definition.
        """
        values = list(rows)
        count = len(values)
        if count == 0:
            return np.empty((0, HEAD_DIM), dtype=np.uint8)
        if min(values) < 0 or max(values) >= PADDED_ROWS:
            raise TableError(f"row outside [0, {PADDED_ROWS})")

        # Ascending run starting at the first slot: what a contiguous prefill asks for.
        ascending = count > 1
        for slot in range(1, count):
            if values[slot] != values[slot - 1] + 1:
                ascending = False
                break
        if ascending:
            first, last = values[0], values[-1]
            length = last - first + 1
            shard, within = shard_for_row(first)
            if length == count and last // ROWS_PER_SHARD == shard:
                file, base = self.address_of(first)
                block = self._maps[file][base : base + length * HEAD_DIM]
                return np.asarray(block).reshape(length, HEAD_DIM).copy()

        out = np.empty((count, HEAD_DIM), dtype=np.uint8)

        # Fully fragmented: one scalar slice per row. This is the decode case.
        fragmented = count > 1
        for slot in range(1, count):
            if values[slot] == values[slot - 1] + 1:
                fragmented = False
                break
        if fragmented:
            for slot, row in enumerate(values):
                file, base = self.address_of(row)
                out[slot] = self._maps[file][base : base + HEAD_DIM]
            return out

        # Mixed: sort, then coalesce runs and read each as one slice.
        index = np.fromiter(values, dtype=np.int64)
        order = np.argsort(index, kind="stable")
        position = 0
        while position < order.size:
            stop = position + 1
            while stop < order.size and index[order[stop]] == index[order[stop - 1]] + 1:
                stop += 1
            slots = order[position:stop]
            first = int(index[slots[0]])
            last = int(index[slots[-1]])
            shard, within = shard_for_row(first)
            if last // ROWS_PER_SHARD == shard:
                file, base = self.address_of(first)
                length = last - first + 1
                block = np.asarray(
                    self._maps[file][base : base + length * HEAD_DIM]
                ).reshape(length, HEAD_DIM)
                if bool(np.all(np.diff(slots) == 1)):
                    out[slots[0] : slots[0] + length] = block
                else:
                    out[slots] = block
            else:
                for slot in slots:
                    file, base = self.address_of(int(index[slot]))
                    out[slot] = self._maps[file][base : base + HEAD_DIM]
            position = stop
        return out


def decode_e4m3(raw: np.ndarray) -> np.ndarray:
    """Decode the E4M3 bytes that the table stores.

    Kept here rather than in a kernel because PLE-02 is about placement; the
    numeric path is Q4-02's concern. This exists so a test can confirm the table
    really holds values rather than a plausible byte pattern.
    """
    uint = raw.astype(np.uint8).view(np.uint8)
    sign = np.where((uint >> 7) & 1, -1.0, 1.0)
    exponent = ((uint >> 3) & 0x0F).astype(np.int32) - 7
    mantissa = (uint & 0x07).astype(np.float64)
    magnitude = (1.0 + mantissa / 8.0) * np.power(2.0, exponent)
    return (sign * magnitude).astype(np.float32)


@dataclass
class HostBudget:
    """What the table costs on the host, split by what is committed and what is resident."""

    committed_bytes: int
    touched_bytes: int = 0
    pinned_bytes: int = 0

    def charge(self, rows: int) -> None:
        self.touched_bytes = min(
            self.committed_bytes, self.touched_bytes + rows * HEAD_DIM
        )

    def rss_gib(self) -> float:
        return self.touched_bytes / GIB

    def committed_gib(self) -> float:
        return self.committed_bytes / GIB


class BudgetExceeded(RuntimeError):
    pass


def check_host_budget(budget: HostBudget, host_budget_bytes: int) -> None:
    """Refuse a table that does not fit the host budget.

    The plan's acceptance mentions a host budget explicitly. The interesting
    distinction is committed versus touched: mmap means the full 19 GiB is
    address space but only touched rows become resident, so a budget expressed in
    committed bytes is wrong for a sparse access pattern.
    """
    if budget.committed_bytes > host_budget_bytes:
        raise BudgetExceeded(
            f"PLE table commits {budget.committed_gib():.2f} GiB, exceeds host "
            f"budget {host_budget_bytes / GIB:.2f} GiB by "
            f"{(budget.committed_bytes - host_budget_bytes) / GIB:.2f} GiB"
        )


class SharedTable:
    """One table, shared by every rank in the process.

    The two ranks run as threads in one process (EP-02's NVLink handshake is
    built that way), so a module-level registry is what actually shares the
    mapping rather than a serialized handle. Opening twice would double the
    resident cost and, worse, produce two different views of the same rows.
    """

    _registry: dict[str, "SharedTable"] = {}

    def __init__(self, source: TableSource, model_dir: Path):
        self.source = source
        self.model_dir = Path(model_dir)
        self.budget = HostBudget(committed_bytes=table_bytes())
        self._readers = 0

    @classmethod
    def acquire(cls, model_dir: Path) -> "SharedTable":
        key = str(Path(model_dir).resolve())
        existing = cls._registry.get(key)
        if existing is not None:
            existing._readers += 1
            return existing
        source = TableSource.open(Path(model_dir))
        table = cls(source, Path(model_dir))
        table._readers = 1
        cls._registry[key] = table
        return table

    def release(self) -> None:
        self._readers -= 1
        if self._readers <= 0:
            self.source.close()
            self._registry.pop(str(self.model_dir.resolve()), None)

    def readers(self) -> int:
        return self._readers

    def gather(self, rows: Iterable[int]) -> np.ndarray:
        """Gather through the shared handle and charge the host budget it touches."""
        values = list(rows)
        self.budget.charge(len(values))
        return self.source.gather(values)
