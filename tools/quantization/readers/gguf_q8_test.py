#!/usr/bin/env python3
"""QT-01: fixture generator and differential test for the GGUF reader.

Two roles:

1. Build real GGUF files with known contents, using the official `gguf`
   writer, so the reader under test is parsing genuine containers rather
   than something hand-rolled.
2. Cross-check our decode against `gguf`'s own dequantiser, tensor by
   tensor, on identical bytes.

The second role matters most: if our decode and gguf's disagree, ours is
wrong. Everything here is CPU only and deterministic.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gguf_q8  # noqa: E402

FAILURES: list[str] = []


def check(name: str, got, want, tol: float = 0.0) -> None:
    if tol:
        ok = bool(np.allclose(got, want, rtol=0, atol=tol))
    else:
        ok = bool(np.array_equal(got, want))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    if not ok:
        if hasattr(got, "shape"):
            diff = np.abs(np.asarray(got, dtype=np.float64) - np.asarray(want, dtype=np.float64))
            print(f"        max|d| {diff.max():.6e}  shape got {got.shape} want {want.shape}")
        else:
            print(f"        got  {got}")
            print(f"        want {want}")
        FAILURES.append(name)


def build_fixture(path: Path, seed: int = 1234) -> dict[str, np.ndarray]:
    """Write a small GGUF holding one tensor of each decodable type."""
    import gguf

    rng = np.random.default_rng(seed)
    writer = gguf.GGUFWriter(str(path), "shifter-test")
    writer.add_uint32("general.alignment", 32)
    writer.add_string("general.name", "shifter-gguf-reader-fixture")
    writer.add_uint32("shifter.n_tensors_declared", 6)
    writer.add_float32("shifter.sentinel_float", 2.5)
    writer.add_bool("shifter.sentinel_bool", True)

    originals: dict[str, np.ndarray] = {}

    # F32 / F16 / BF16 as plain values, no quantisation involved
    f32 = rng.normal(size=(8, 16)).astype(np.float32)
    originals["t_f32"] = f32
    writer.add_tensor("t_f32", f32)

    f16 = rng.normal(size=(8, 16)).astype(np.float16)
    originals["t_f16"] = f16.astype(np.float32)
    writer.add_tensor("t_f16", f16)

    # The writer stores the array verbatim, so the payload has to BE bf16:
    # hand it a uint16 array holding the truncated high halves.
    f32 = (rng.normal(size=(8, 16)).astype(np.float32) * 0.02)
    bf16_bits = (f32.view(np.uint32) >> 16).astype(np.uint16)
    originals["t_bf16"] = (bf16_bits.astype(np.uint32) << 16).view(np.float32).copy()
    writer.add_tensor("t_bf16", bf16_bits, raw_dtype=gguf.GGMLQuantizationType.BF16)

    # block codecs: rows of 64 weights = 2 blocks of 32
    for name, qtype in (
        ("t_q8_0", gguf.GGMLQuantizationType.Q8_0),
        ("t_q4_0", gguf.GGMLQuantizationType.Q4_0),
        ("t_q5_0", gguf.GGMLQuantizationType.Q5_0),
    ):
        values = rng.normal(size=(4, 64)).astype(np.float32)
        packed = gguf.quants.quantize(values, qtype)
        originals[name] = values
        writer.add_tensor(name, packed, raw_dtype=qtype)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return originals


def main() -> int:
    import gguf
    import tempfile

    out_dir = Path(tempfile.gettempdir()) / "qt01"
    out_dir.mkdir(exist_ok=True)
    fixture = out_dir / "qt01_fixture.gguf"
    originals = build_fixture(fixture)
    print(f"fixture: {fixture}  ({fixture.stat().st_size} B)")

    print("\n[1] header parse")
    g = gguf_q8.read_gguf_header(fixture)
    print(f"  version {g.version}  tensors {len(g.tensors)}  metadata {len(g.metadata)}")
    print(f"  alignment {g.alignment}  data_offset {g.data_offset}")
    check("version", g.version, 3)
    check("alignment", g.alignment, 32)
    check("metadata general.name", g.metadata.get("general.name"), "shifter-gguf-reader-fixture")
    check("metadata sentinel_float", g.metadata.get("shifter.sentinel_float"), 2.5)
    check("metadata sentinel_bool", g.metadata.get("shifter.sentinel_bool"), True)

    print("\n[2] cross-check tensor directory against gguf reader")
    official = gguf.GGUFReader(str(fixture))

    def by_name(name: str):
        for t in official.tensors:
            if t.name == name:
                return t
        return None
    check("tensor count", len(g.tensors), len(official.tensors))
    for ours in g.tensors:
        theirs = by_name(ours.name)
        if theirs is None:
            FAILURES.append(f"{ours.name}: missing in official reader")
            print(f"  FAIL  {ours.name}: missing in official reader")
            continue
        # gguf reports shape reversed (it lists the innermost dim first), so
        # compare element counts and type rather than tuple order.
        check(f"{ours.name}: n_elements", ours.n_elements, int(theirs.n_elements))
        check(f"{ours.name}: ggml type", ours.ggml_type, int(theirs.tensor_type))

    print("\n[3] exact-value decode for unquantised types")
    for name in ("t_f32", "t_f16", "t_bf16"):
        info = g.tensor(name)
        decoded = gguf_q8.dequantize(g, info)
        # BF16 is stored truncated, so the authority is what gguf reads back,
        # not the pre-write array.
        if name == "t_bf16":
            want = np.asarray(gguf.quants.dequantize(by_name(name).data, by_name(name).tensor_type))
            want = want.reshape(decoded.shape).astype(np.float32)
        else:
            want = originals[name]
        check(f"{name} round-trip", decoded, want)

    print("\n[4] block codec decode vs gguf's own dequantiser")
    for name in ("t_q8_0", "t_q4_0", "t_q5_0"):
        info = g.tensor(name)
        ours = gguf_q8.dequantize(g, info)
        theirs_t = by_name(name)
        theirs = gguf.quants.dequantize(theirs_t.data, theirs_t.tensor_type)
        check(f"{name} vs gguf.dequantize", ours.reshape(-1), np.asarray(theirs).reshape(-1).astype(np.float32), tol=0.0)

    print("\n[5] bits-per-weight accounting")
    for name, expect in (("t_q8_0", 8.5), ("t_q4_0", 4.5), ("t_q5_0", 5.5), ("t_f32", 32.0), ("t_bf16", 16.0)):
        info = g.tensor(name)
        check(f"{name} bpw", info.bpw, expect, tol=1e-9)

    print("\n=== summary ===")
    if FAILURES:
        print(f"  {len(FAILURES)} FAILED")
        for f in FAILURES:
            print(f"    - {f}")
        return 1
    print("  all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
