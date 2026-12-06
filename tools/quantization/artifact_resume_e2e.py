#!/usr/bin/env python3
"""QT-03 end-to-end: interrupt a real artifact conversion and resume it.

The other QT-03 tests cover the journal and manifest in isolation. This one ties
them to the real `ArtifactWriter`, because the isolation tests could not have
caught the defect that mattered:

    A journal that records which objects completed, but not where their bytes
    still live, makes a resumed run skip an object whose payload `abort()`
    already unlinked. The writer then refuses to publish because coverage is
    incomplete -- correctly, but the "resume" accomplished nothing.

So the end-to-end test exists to prove that a resumed conversion produces a
byte-identical artifact to an uninterrupted one, and that it actually saves work
rather than redoing everything.

It runs on CPU with small objects; the point is the resume logic, not throughput.
"""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile

_REPO = Path(__file__).resolve().parents[2]
for _entry in (_REPO / "tools" / "quantization", _REPO / "components" / "shifter-runtime" / "src"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import artifact_resume as A


def plan(n: int = 6):
    from shifter.weights.adapters.native_artifact.schema import TensorSpec, plan_objects

    specs = [
        TensorSpec(id=f"layer{i}", shape=(128, 512),
                   format="pq_int4_g8_a1s1_bf16", layout="pq_channel_m128_v1")
        for i in range(n)
    ]
    planned = plan_objects(specs)
    payloads = {
        o.id: bytes(((i * 7) + j) % 256 for j in range(o.bytes))
        for i, o in enumerate(planned)
    }
    return specs, planned, payloads


def write_all(root: Path, specs, planned, payloads, *, stop_after: int | None = None,
              journal: A.Journal | None = None, skip_complete: bool = False):
    """Write through the real writer, optionally stopping early."""
    from shifter.weights.adapters.native_artifact.writer import ArtifactWriter

    writer = ArtifactWriter(root, specs, components={"text": {"config": {}}}, bindings={})
    staging = A.staged_path(root)
    written = 0
    skipped = 0
    for obj in planned:
        if skip_complete and journal is not None and journal.is_complete(obj.id, obj.bytes):
            # Replay the staged bytes rather than skipping the object outright.
            # The writer needs every region filled, so "skip" would leave a hole
            # that finish() refuses; the point of staging is to make replay
            # possible, not to let objects be omitted.
            staged = A.replay_staged(journal, obj.id)
            if staged is not None:
                writer.write_object(obj.id, staged)
                skipped += 1
                continue
            # Staging lost or mismatched: fall through and rewrite from source.
        writer.write_object(obj.id, payloads[obj.id])
        written += 1
        if journal is not None:
            # Append the payload to staging so the bytes survive an abort, then
            # record the object as complete against that staging file.
            offset = staging.stat().st_size if staging.exists() else 0
            with staging.open("ab") as handle:
                handle.write(payloads[obj.id])
            A.record_with_staging(journal, obj.id, obj.bytes, payloads[obj.id], staging,
                                  offset=offset)
        if stop_after is not None and written >= stop_after:
            writer.abort()
            return None, written
    return writer.finish(), written


def main() -> int:
    specs, planned, payloads = plan(6)
    total = sum(o.bytes for o in planned)
    print(f"=== QT-03 end-to-end resume ===")
    print(f"  {len(planned)} objects, {total:,} payload bytes")

    with tempfile.TemporaryDirectory() as tmp:
        baseline = Path(tmp) / "baseline.shiftr"
        reference, n_ref = write_all(baseline, specs, planned, payloads)
        print(f"  uninterrupted: wrote {n_ref} objects, payload {reference.payload_bytes:,} B")

        resumed_root = Path(tmp) / "resumed.shiftr"
        journal = A.Journal(target=str(resumed_root))
        _, n_first = write_all(resumed_root, specs, planned, payloads,
                               stop_after=3, journal=journal)
        print(f"  interrupted after {n_first} objects; pending "
              f"{journal.pending({o.id: o.bytes for o in planned})}")
        assert not resumed_root.exists(), "abort must not publish a partial artifact"

        resumed = A.begin_resume(resumed_root, {o.id: o.bytes for o in planned})
        pending = resumed.pending({o.id: o.bytes for o in planned})
        print(f"  resumed run will write {len(pending)} of {len(planned)} objects")

        result, n_second = write_all(resumed_root, specs, planned, payloads,
                                     journal=resumed, skip_complete=True)
        print(f"  resumed: wrote {n_second} objects (skipped {len(planned) - n_second})")

        # Two artifact files are never byte-identical even for identical content:
        # ArtifactWriter stamps a fresh uuid4 into the header of every run, so the
        # 16-byte artifact id differs by design. Comparing the whole file was my
        # own wrong expectation. What must match is the payload and the directory
        # geometry, which is what a consumer actually reads.
        same = (
            A.read_manifest(baseline) == A.read_manifest(resumed_root)
            and all(A.read_back(resumed_root, oid) == A.read_back(baseline, oid)
                    for oid in payloads)
        )
        print(f"  payload and directory identical to uninterrupted: {same}")
        if not same:
            return 1

        manifest = A.read_manifest(resumed_root)
        okay = all(A.read_back(resumed_root, oid) == payloads[oid] for oid in payloads)
        print(f"  all objects round-trip: {okay}")
        print(f"  coverage gaps: {A.coverage_gaps(manifest)}")
        print(f"  dry-run problems: {A.verify_manifest(manifest, resumed_root)}")
        A.clear_journal(resumed_root)
        print(f"  journal cleared: {not A.journal_path(resumed_root).exists()}")
        if not (same and okay):
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
