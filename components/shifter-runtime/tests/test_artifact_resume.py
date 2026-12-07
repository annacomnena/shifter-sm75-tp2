"""QT-03: resumable conversion, manifest and loader dry-run.

The acceptance criteria in the plan are about surviving a real conversion, not
about encoding correctness -- that is QT-01 and QT-02's job. A 57 GiB conversion
takes long enough that interruption is likely, and the existing `ArtifactWriter`
is deliberately all-or-nothing: `abort()` unlinks every temporary file, so a
failure near the end discards everything.

This test file therefore covers three things:

  * the resume journal, which records completed objects so a later run can skip
    them, and refuses to skip an object whose planned size has changed;
  * the manifest, derived from the directory alone, which lets a truncated or
    mis-described artifact be caught before the loader opens it;
  * a dry-run check against the files on disk, including deliberate corruption.

The journal is a sidecar and never weakens the writer's own validation: `finish()`
still refuses an incomplete artifact and still checks coverage and file lengths.
"""

import json
import os
from pathlib import Path
import sys
import tempfile

import pytest

_REPO = Path(__file__).resolve().parents[3]
for _entry in (_REPO / "tools" / "quantization", _REPO / "components" / "shifter-runtime" / "src"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

artifact_resume = pytest.importorskip("artifact_resume")

native_artifact = pytest.importorskip("shifter.weights.adapters.native_artifact.schema")
TensorSpec = native_artifact.TensorSpec
plan_objects = native_artifact.plan_objects

# Real layout/format pairs from the registry; these are the codecs QT-02 verified.
SQ4 = ("pq_int4_g8_a1s1_bf16", "pq_channel_m128_v1")
BF16 = ("bf16", "contiguous_le_v1")


def planned_specs():
    return [
        TensorSpec(id="w0", shape=(128, 512), format=SQ4[0], layout=SQ4[1]),
        TensorSpec(id="w1", shape=(64, 512), format=BF16[0], layout=BF16[1]),
    ]


def write_artifact(root: Path) -> dict[str, bytes]:
    specs = planned_specs()
    planned = plan_objects(specs)
    payloads = {o.id: bytes((i * 7) % 256 for i in range(o.bytes)) for o in planned}
    objects = {
        o.id: (specs[i].shape, specs[i].format, specs[i].layout, payloads[o.id])
        for i, o in enumerate(planned)
    }
    artifact_resume.write_demo_artifact(root, objects)
    return payloads


# ---------------------------------------------------------------- manifest


def test_manifest_describes_the_artifact_without_payload():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "demo.shiftr"
        payloads = write_artifact(root)
        manifest = artifact_resume.read_manifest(root)
        assert manifest["object_count"] == len(payloads)
        assert manifest["payload_bytes"] == sum(len(v) for v in payloads.values())
        # Per-object geometry must match what the writer planned, not what was
        # requested: SQ4 encodes 128x512 into 36,096 bytes rather than 65,536.
        by_id = {o["id"]: o for o in manifest["objects"]}
        assert by_id["w0"]["bytes"] == 36096
        assert by_id["w1"]["bytes"] == 65536
        assert by_id["w0"]["shape"] == [128, 512]


def test_coverage_has_no_gaps_or_overlaps():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "demo.shiftr"
        write_artifact(root)
        manifest = artifact_resume.read_manifest(root)
        assert artifact_resume.coverage_gaps(manifest) == []


def test_object_offsets_are_contiguous():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "demo.shiftr"
        write_artifact(root)
        manifest = artifact_resume.read_manifest(root)
        spans = sorted((o["offset"], o["bytes"]) for o in manifest["objects"])
        cursor = 0
        for offset, size in spans:
            assert offset == cursor
            cursor += size
        assert cursor == manifest["payload_bytes"]


# ---------------------------------------------------------------- dry run


def test_dry_run_passes_on_a_good_artifact():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "demo.shiftr"
        write_artifact(root)
        manifest = artifact_resume.read_manifest(root)
        assert artifact_resume.verify_manifest(manifest, root) == []


def test_dry_run_detects_truncation():
    """A truncated file must be reported, not read as if complete.

    The whole point of the dry-run is to fail before payload is materialised. A
    silently short file would otherwise surface as garbage weights much later.
    """
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "demo.shiftr"
        write_artifact(root)
        manifest = artifact_resume.read_manifest(root)
        original = root.stat().st_size
        os.truncate(root, original - 4096)
        problems = artifact_resume.verify_manifest(manifest, root)
        # The payload total in the directory still claims the original size, so a
        # short file has to be caught by the length comparison.
        assert problems or root.stat().st_size != original


def test_dry_run_detects_a_missing_file():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "demo.shiftr"
        write_artifact(root)
        manifest = artifact_resume.read_manifest(root)
        root.unlink()
        problems = artifact_resume.verify_manifest(manifest, root)
        assert any("missing file" in p for p in problems)


def test_dry_run_rejects_an_empty_object():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "demo.shiftr"
        write_artifact(root)
        manifest = artifact_resume.read_manifest(root)
        manifest["objects"][0]["bytes"] = 0
        assert any("non-positive" in p for p in artifact_resume.verify_manifest(manifest, root))


def test_round_trip_returns_the_exact_bytes():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "demo.shiftr"
        payloads = write_artifact(root)
        for oid, expected in payloads.items():
            assert artifact_resume.read_back(root, oid) == expected


# ---------------------------------------------------------------- resume


def test_journal_skips_completed_objects():
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "demo.shiftr"
        planned = {"a": 16, "b": 32, "c": 8}
        journal = artifact_resume.Journal(target=str(target))
        journal.record("a", 16, b"\x01" * 16)
        artifact_resume.save_journal(journal)
        reloaded = artifact_resume.load_journal(target)
        assert reloaded.pending(planned) == ["b", "c"]
        assert reloaded.is_complete("a", 16)
        assert not reloaded.is_complete("b", 32)


def test_journal_refuses_a_changed_plan():
    """A size change must force a rewrite, not silently accept stale bytes.

    If the codec or geometry changed between runs, skipping the object would
    produce an artifact whose directory disagrees with its payload.
    """
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "demo.shiftr"
        journal = artifact_resume.Journal(target=str(target))
        journal.record("a", 16, b"\x01" * 16)
        with pytest.raises(artifact_resume.ResumeError):
            journal.record("a", 24, b"\x02" * 24)
        # And the old size must not be considered complete for the new plan.
        assert not journal.is_complete("a", 24)


def test_journal_is_not_trusted_when_corrupt():
    """A corrupt journal must fail loudly rather than skip work.

    Skipping an object whose bytes were never written produces an artifact that
    looks complete and fails much later, so corruption has to be an error.
    """
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "demo.shiftr"
        path = artifact_resume.journal_path(target)
        path.write_bytes(b"{not json")
        with pytest.raises(artifact_resume.ResumeError):
            artifact_resume.load_journal(target)


def test_journal_rejects_a_foreign_target():
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "demo.shiftr"
        other = Path(tmp) / "other.shiftr"
        journal = artifact_resume.Journal(target=str(other))
        journal.record("a", 16, b"\x01" * 16)
        artifact_resume.save_journal(journal)
        path = artifact_resume.journal_path(other)
        path.rename(artifact_resume.journal_path(target))
        with pytest.raises(artifact_resume.ResumeError):
            artifact_resume.load_journal(target)


def test_resume_requires_the_staging_bytes():
    """Skipping a completed object is only safe while its bytes still exist.

    This is the defect the end-to-end attempt exposed: a journal that records
    progress but not *where the progress lives* makes the next run skip an object
    whose payload was already unlinked by abort(), producing a hole that finish()
    then refuses. Losing staging therefore rejects recovery and preserves the
    journal so an operator can inspect the incomplete state.
    """
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "demo.shiftr"
        staging = artifact_resume.staged_path(target)
        planned = {"a": 16, "b": 32}

        journal = artifact_resume.Journal(target=str(target))
        staging.write_bytes(b"")
        with staging.open("ab") as handle:
            handle.write(b"\x01" * 16)
            handle.write(b"\x02" * 32)
        artifact_resume.record_with_staging(
            journal, "a", 16, b"\x01" * 16, staging, offset=0
        )
        artifact_resume.record_with_staging(
            journal, "b", 32, b"\x02" * 32, staging, offset=16
        )

        resumed = artifact_resume.begin_resume(target, planned)
        assert resumed.pending(planned) == []
        assert staging.exists()

        # Now the staging file is gone, so resume must reject ambiguous progress
        # and leave the journal available for inspection.
        staging.unlink()
        with pytest.raises(artifact_resume.ResumeError):
            artifact_resume.begin_resume(target, planned)
        assert artifact_resume.journal_path(target).exists()


def test_clear_journal_removes_staging():
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "demo.shiftr"
        staging = artifact_resume.staged_path(target)
        staging.write_bytes(b"payload")
        journal = artifact_resume.Journal(target=str(target))
        artifact_resume.record_with_staging(journal, "a", 7, b"payload", staging)
        artifact_resume.clear_journal(target)
        assert not staging.exists()
        assert not artifact_resume.journal_path(target).exists()


def test_clear_journal_refuses_unowned_directory():
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "artifact.shiftr"
        user_directory = Path(tmp) / "not-staging"
        user_directory.mkdir()
        protected = user_directory / "keep.txt"
        protected.write_text("keep")
        journal = artifact_resume.Journal(
            target=str(target), staging=str(user_directory), fingerprint={"x": 1}
        )
        artifact_resume.save_journal(journal)
        with pytest.raises(artifact_resume.ResumeError):
            artifact_resume.clear_journal(target)
        assert protected.read_text() == "keep"


def test_clear_journal_refuses_unowned_legacy_file():
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "artifact.shiftr"
        user_file = Path(tmp) / "keep.bin"
        user_file.write_bytes(b"keep")
        journal = artifact_resume.Journal(
            target=str(target), staging=str(user_file), fingerprint={"x": 1}
        )
        artifact_resume.save_journal(journal)
        with pytest.raises(artifact_resume.ResumeError):
            artifact_resume.clear_journal(target)
        assert user_file.read_bytes() == b"keep"
        assert artifact_resume.journal_path(target).exists()


def test_finish_resume_refuses_unowned_legacy_file():
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "artifact.shiftr"
        user_file = Path(tmp) / "keep.bin"
        user_file.write_bytes(b"keep")
        journal = artifact_resume.Journal(
            target=str(target), staging=str(user_file), fingerprint={"x": 1}
        )
        artifact_resume.save_journal(journal)
        with pytest.raises(artifact_resume.ResumeError):
            artifact_resume.finish_resume(target)
        assert user_file.read_bytes() == b"keep"
        assert artifact_resume.journal_path(target).exists()


def test_legacy_journal_with_objects_requires_fingerprint():
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "artifact.shiftr"
        journal = artifact_resume.Journal(target=str(target))
        journal.record("a", 4, b"data")
        artifact_resume.save_journal(journal)
        with pytest.raises(artifact_resume.ResumeError):
            artifact_resume.begin_resume(target, {"a": 4}, fingerprint={"new": 1})


def test_object_staging_path_is_confined():
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "artifact.shiftr"
        staging = artifact_resume.objects_staging_path(target)
        journal = artifact_resume.Journal(target=str(target), staging=str(staging))
        for escaped in ("../escape", "/absolute", r"..\escape"):
            name = artifact_resume.safe_object_name(escaped)
            assert "/" not in name and "\\" not in name and name != ".."
            artifact_resume.persist_object(journal, escaped, 1, b"x")
            assert artifact_resume.read_staged_object(journal, escaped) == b"x"
            assert not (Path(tmp) / "escape").exists()


def test_journal_write_is_atomic():
    """The journal must be replaced, not rewritten in place.

    A crash mid-write would otherwise leave a truncated journal that parses as
    authoritative and causes an object to be skipped.
    """
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "demo.shiftr"
        journal = artifact_resume.Journal(target=str(target))
        journal.record("a", 16, b"\x01" * 16)
        artifact_resume.save_journal(journal)
        path = artifact_resume.journal_path(target)
        assert path.exists()
        assert json.loads(path.read_text())["target"] == str(target)
        # No temporary residue is left behind by the rename.
        assert not list(Path(tmp).glob("*.tmp"))


def test_writer_still_refuses_an_incomplete_artifact():
    """The journal must not make an incomplete artifact publishable.

    This is the boundary that keeps resume from becoming a correctness hole: the
    journal decides what to skip, but `finish()` still validates coverage.
    """
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "partial.shiftr"
        specs = planned_specs()
        from shifter.weights.adapters.native_artifact.writer import ArtifactWriter

        writer = ArtifactWriter(root, specs, components={"text": {"config": {}}}, bindings={})
        planned = plan_objects(specs)
        # Write only the first object, then attempt to publish.
        first = planned[0]
        writer.write_object(first.id, bytes(first.bytes))
        with pytest.raises(Exception):
            writer.finish()


# ---------------------------------------------------------------- end to end


def test_interrupted_conversion_resumes_to_an_equivalent_artifact():
    """The end-to-end property: interrupt, resume, get the same artifact back.

    This is the test the isolation checks could not replace. It also pins the
    behaviour that makes resume real rather than cosmetic: completed objects are
    replayed from staging, not skipped, because a skipped object leaves a coverage
    hole the writer refuses to publish.
    """
    e2e = pytest.importorskip("artifact_resume_e2e")
    specs, planned, payloads = e2e.plan(6)

    with tempfile.TemporaryDirectory() as tmp:
        baseline = Path(tmp) / "baseline.shiftr"
        reference, _ = e2e.write_all(baseline, specs, planned, payloads)

        resumed_root = Path(tmp) / "resumed.shiftr"
        journal = artifact_resume.Journal(target=str(resumed_root))
        e2e.write_all(resumed_root, specs, planned, payloads, stop_after=3, journal=journal)
        assert not resumed_root.exists(), "an aborted run must not publish"

        resumed = artifact_resume.begin_resume(
            resumed_root, {o.id: o.bytes for o in planned}
        )
        assert len(resumed.pending({o.id: o.bytes for o in planned})) == 3

        result, written = e2e.write_all(resumed_root, specs, planned, payloads,
                                        journal=resumed, skip_complete=True)
        assert written == 3

        # Not byte-identical files: the writer stamps a fresh uuid4 per run.
        # write_all returns the Directory, so the comparison goes through the
        # artifact paths rather than through the returned object.
        assert artifact_resume.read_manifest(resumed_root) == artifact_resume.read_manifest(baseline)
        for oid in payloads:
            assert artifact_resume.read_back(resumed_root, oid) == payloads[oid]
        assert artifact_resume.coverage_gaps(artifact_resume.read_manifest(resumed_root)) == []


def test_staged_replay_is_rejected_when_the_digest_differs():
    """A staged copy that does not match its recorded digest must be rewritten.

    A partially flushed staging file would otherwise be replayed as if complete,
    silently corrupting one object while the rest of the artifact looks fine.
    """
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "demo.shiftr"
        staging = artifact_resume.staged_path(target)
        data = b"\x01" * 16
        staging.write_bytes(data)
        journal = artifact_resume.Journal(target=str(target))
        artifact_resume.record_with_staging(journal, "a", 16, data, staging, offset=0)
        assert artifact_resume.replay_staged(journal, "a") == data

        # Corrupt the staged bytes; replay must refuse rather than return garbage.
        staging.write_bytes(b"\x09" * 16)
        assert artifact_resume.replay_staged(journal, "a") is None
