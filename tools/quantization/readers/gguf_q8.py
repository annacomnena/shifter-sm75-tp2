#!/usr/bin/env python3
"""QT-01: GGUF reader and CPU reference decode.

Reads a real GGUF container (header, metadata, tensor directory) and
dequantises the block codecs to float32 on CPU. This is the front half of
the Q8 -> W4/W8 converter: the plan requires reading actual block codecs
rather than assuming a layout, so the formats implemented here are the
ones llama.cpp defines, verified against a file we generate ourselves.

GGUF structure (little-endian throughout):
  magic u32 "GGUF", version u32, n_tensors u64, n_kv u64
  n_kv metadata entries: key string, type u32, value
  n_tensors entries: name string, n_dims u32, dims u64[n_dims], type u32,
                     offset u64 (relative to the start of the data section)
  then alignment padding to `general.alignment` (default 32)
  then the tensor data section

Only what the converter needs is implemented: string/integer/float/bool
metadata, and the block codecs the Qwen checkpoints actually use.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import BinaryIO, Iterator


class GgufType(IntEnum):
    UINT8 = 0
    INT8 = 1
    UINT16 = 2
    INT16 = 3
    UINT32 = 4
    INT32 = 5
    FLOAT32 = 6
    BOOL = 7
    STRING = 8
    ARRAY = 9
    UINT64 = 10
    INT64 = 11
    FLOAT64 = 12


# llama.cpp ggml_type enum values that we can decode
class GgmlType(IntEnum):
    F32 = 0
    F16 = 1
    Q4_0 = 2
    Q4_1 = 3
    Q5_0 = 6
    Q5_1 = 7
    Q8_0 = 8
    Q8_1 = 9
    Q2_K = 10
    Q3_K = 11
    Q4_K = 12
    Q5_K = 13
    Q6_K = 14
    Q8_K = 15
    IQ2_XXS = 16
    BF16 = 30


GGML_NAMES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K",
    13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 30: "BF16",
}

# (block_elements, block_bytes) for every type we decode
BLOCK_GEOMETRY = {
    GgmlType.F32: (1, 4),
    GgmlType.F16: (1, 2),
    GgmlType.BF16: (1, 2),
    GgmlType.Q4_0: (32, 18),
    GgmlType.Q4_1: (32, 20),
    GgmlType.Q5_0: (32, 22),
    GgmlType.Q5_1: (32, 24),
    GgmlType.Q8_0: (32, 34),
    GgmlType.Q8_1: (32, 36),
}


def bits_per_weight(ggml_type: int) -> float:
    elements, nbytes = BLOCK_GEOMETRY[GgmlType(ggml_type)]
    return nbytes * 8 / elements


@dataclass
class TensorInfo:
    name: str
    shape: tuple[int, ...]
    ggml_type: int
    offset: int

    @property
    def n_elements(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n

    @property
    def type_name(self) -> str:
        return GGML_NAMES.get(self.ggml_type, f"unknown({self.ggml_type})")

    @property
    def bpw(self) -> float:
        return bits_per_weight(self.ggml_type)

    @property
    def nbytes(self) -> int:
        elements, nbytes = BLOCK_GEOMETRY[GgmlType(self.ggml_type)]
        if self.n_elements % elements:
            raise ValueError(f"{self.name}: {self.n_elements} elements is not a multiple of {elements}")
        return self.n_elements // elements * nbytes


@dataclass
class GgufFile:
    path: Path
    version: int
    metadata: dict[str, object] = field(default_factory=dict)
    tensors: list[TensorInfo] = field(default_factory=list)
    data_offset: int = 0
    alignment: int = 32

    def tensor(self, name: str) -> TensorInfo:
        for t in self.tensors:
            if t.name == name:
                return t
        raise KeyError(name)

    def summary(self) -> str:
        lines = [f"{self.path.name}: GGUF v{self.version}",
                 f"  tensors   {len(self.tensors)}",
                 f"  metadata  {len(self.metadata)}",
                 f"  alignment {self.alignment}",
                 f"  data at   {self.data_offset}"]
        by_type: dict[str, int] = {}
        total_bytes = 0
        for t in self.tensors:
            by_type[t.type_name] = by_type.get(t.type_name, 0) + 1
            total_bytes += t.nbytes
        lines.append(f"  payload   {total_bytes} B = {total_bytes / 2**30:.2f} GiB")
        for name, count in sorted(by_type.items(), key=lambda kv: -kv[1]):
            lines.append(f"    {name:10s} {count}")
        return "\n".join(lines)


# ------------------------------------------------------------------ metadata


def _read_string(f: BinaryIO) -> str:
    length = struct.unpack("<Q", f.read(8))[0]
    return f.read(length).decode("utf-8")


def _read_value(f: BinaryIO, vtype: int):
    if vtype == GgufType.UINT8:
        return struct.unpack("<B", f.read(1))[0]
    if vtype == GgufType.INT8:
        return struct.unpack("<b", f.read(1))[0]
    if vtype == GgufType.UINT16:
        return struct.unpack("<H", f.read(2))[0]
    if vtype == GgufType.INT16:
        return struct.unpack("<h", f.read(2))[0]
    if vtype == GgufType.UINT32:
        return struct.unpack("<I", f.read(4))[0]
    if vtype == GgufType.INT32:
        return struct.unpack("<i", f.read(4))[0]
    if vtype == GgufType.FLOAT32:
        return struct.unpack("<f", f.read(4))[0]
    if vtype == GgufType.BOOL:
        return bool(struct.unpack("<B", f.read(1))[0])
    if vtype == GgufType.STRING:
        return _read_string(f)
    if vtype == GgufType.UINT64:
        return struct.unpack("<Q", f.read(8))[0]
    if vtype == GgufType.INT64:
        return struct.unpack("<q", f.read(8))[0]
    if vtype == GgufType.FLOAT64:
        return struct.unpack("<d", f.read(8))[0]
    if vtype == GgufType.ARRAY:
        item_type = struct.unpack("<I", f.read(4))[0]
        count = struct.unpack("<Q", f.read(8))[0]
        return [_read_value(f, item_type) for _ in range(count)]
    raise ValueError(f"unsupported metadata type {vtype}")


def read_gguf_header(path: "str | Path") -> GgufFile:
    path = Path(path)
    with path.open("rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file (magic {magic!r})")
        version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        if version not in (2, 3):
            raise ValueError(f"{path}: unsupported GGUF version {version}")

        result = GgufFile(path=path, version=version)
        for _ in range(n_kv):
            key = _read_string(f)
            vtype = struct.unpack("<I", f.read(4))[0]
            result.metadata[key] = _read_value(f, vtype)

        alignment = result.metadata.get("general.alignment", 32)
        result.alignment = int(alignment)

        for _ in range(n_tensors):
            name = _read_string(f)
            n_dims = struct.unpack("<I", f.read(4))[0]
            dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(n_dims)]
            ggml_type = struct.unpack("<I", f.read(4))[0]
            offset = struct.unpack("<Q", f.read(8))[0]
            # GGUF stores dims innermost-first, the reverse of numpy's row-major
            # convention: a tensor written as (rows, cols) appears here as
            # [cols, rows]. Reverse so `shape` matches numpy and reshape works.
            result.tensors.append(TensorInfo(name, tuple(reversed(dims)), ggml_type, offset))

        header_end = f.tell()
        result.data_offset = (header_end + result.alignment - 1) // result.alignment * result.alignment
    return result


# ------------------------------------------------------------------ decoding


def _f16(raw: bytes) -> "object":
    import numpy as np

    return np.frombuffer(raw, dtype=np.float16).astype(np.float32)


def dequantize(gguf: GgufFile, info: TensorInfo) -> "object":
    """Decode a tensor to float32 numpy, on CPU."""
    import numpy as np

    elements, nbytes = BLOCK_GEOMETRY[GgmlType(info.ggml_type)]
    nblocks = info.n_elements // elements
    if info.n_elements % elements:
        raise ValueError(f"{info.name}: element count not a multiple of block size {elements}")

    with gguf.path.open("rb") as f:
        f.seek(gguf.data_offset + info.offset)
        raw = f.read(info.nbytes)
    if len(raw) != info.nbytes:
        raise ValueError(f"{info.name}: truncated payload")

    t = GgmlType(info.ggml_type)
    if t == GgmlType.F32:
        return np.frombuffer(raw, dtype=np.float32).reshape(info.shape).copy()
    if t == GgmlType.F16:
        return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(info.shape)
    if t == GgmlType.BF16:
        u = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
        return u.view(np.float32).reshape(info.shape)

    if t == GgmlType.Q8_0:
        # block_q8_0 { fp16 d; int8 qs[32]; }
        blocks = np.frombuffer(raw, dtype=np.uint8).reshape(nblocks, nbytes)
        d = blocks[:, :2].copy().view(np.float16).astype(np.float32).reshape(nblocks)
        qs = blocks[:, 2:].copy().view(np.int8).astype(np.float32)
        return (qs * d[:, None]).reshape(info.shape)

    if t == GgmlType.Q4_0:
        # block_q4_0 { fp16 d; uint8 qs[16]; }
        # The two nibbles are NOT interleaved. `qs[j] & 0x0F` is weight j and
        # `qs[j] >> 4` is weight j+16, so the low nibbles fill the first half
        # of the block and the high nibbles the second half. Verified against
  # gguf.quants.dequantize; an interleaved reading is wrong for all 32.
        blocks = np.frombuffer(raw, dtype=np.uint8).reshape(nblocks, nbytes)
        d = blocks[:, :2].copy().view(np.float16).astype(np.float32).reshape(nblocks)
        packed = blocks[:, 2:]
        out = np.empty((nblocks, 32), dtype=np.float32)
        out[:, :16] = (packed & 0x0F).astype(np.float32) - 8.0
        out[:, 16:] = (packed >> 4).astype(np.float32) - 8.0
        return (out * d[:, None]).reshape(info.shape)

    if t == GgmlType.Q5_0:
        # block_q5_0 { fp16 d; uint32 qh; uint8 qs[16]; }
        # Same half-split convention as Q4_0, plus a fifth bit per weight
        # packed into qh: bit j for weight j, bit j+16 for weight j+16.
        blocks = np.frombuffer(raw, dtype=np.uint8).reshape(nblocks, nbytes)
        d = blocks[:, :2].copy().view(np.float16).astype(np.float32).reshape(nblocks)
        qh = blocks[:, 2:6].copy().view(np.uint32).reshape(nblocks)
        packed = blocks[:, 6:]
        out = np.empty((nblocks, 32), dtype=np.float32)
        idx = np.arange(16, dtype=np.uint32)
        fifth_lo = (qh[:, None] >> idx) & 1              # (nblocks, 16) for weights 0..15
        fifth_hi = (qh[:, None] >> (idx + 16)) & 1       # (nblocks, 16) for weights 16..31
        lo5 = (packed & 0x0F).astype(np.uint32) | (fifth_lo << 4)
        hi5 = (packed >> 4).astype(np.uint32) | (fifth_hi << 4)
        out[:, :16] = lo5.astype(np.float32) - 16.0
        out[:, 16:] = hi5.astype(np.float32) - 16.0
        return (out * d[:, None]).reshape(info.shape)

    raise NotImplementedError(f"{info.name}: cannot decode {info.type_name} yet")


def iter_tensors(gguf: GgufFile, pattern: str | None = None) -> Iterator[TensorInfo]:
    for t in gguf.tensors:
        if pattern is None or pattern in t.name:
            yield t


def main() -> int:
    import sys

    path = Path(sys.argv[1])
    g = read_gguf_header(path)
    print(g.summary())
    print("\n=== metadata (first 20) ===")
    for i, (k, v) in enumerate(g.metadata.items()):
        if i >= 20:
            print(f"  ... {len(g.metadata) - 20} more")
            break
        text = str(v)
        print(f"  {k:44s} {text[:60]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
