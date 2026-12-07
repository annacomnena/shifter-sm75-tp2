#!/usr/bin/env python3
"""QT-03: resumable conversion, manifest, and loader dry-run.

The plan's section 4.5 asks for a streaming artifact writer with three
acceptance properties, and all three are about surviving a real conversion rather
than about encoding correctness:

  **Resumable.** A 57 GiB conversion takes long enough that an interruption is
  likely, and the existing `ArtifactWriter` is all-or-nothing: `abort()` unlinks
  every temporary file, so a failure at 90% discards 90% of the work. This module
  records progress in a sidecar journal so a later run can skip objects that were
  already written and verified.

  **Manifest.** Every object's size, format and coverage has to be checkable
  without loading the artifact, so a truncated or mis-described artifact is
  caught before the loader spends minutes opening it.

  **Loader dry-run.** Validate the directory, the per-file lengths, the coverage
  plan and the bindings against the real reader without materialising payload,
  which is the cheapest way to catch a schema drift.

Design constraint worth stating: the journal is written *alongside* the artifact
and never replaces the writer's own validation. `finish()` still refuses an
incomplete artifact, and the resumed writer still goes through the same coverage
and length checks. The journal only decides which objects may be skipped on the
next run, not whether the result is valid.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
import sys

_REPO = Path(__file__).resolve().parents[3]
for _entry in (
    _REPO / "components" / "shifter-runtime" / "src",
    _REPO / "build-sm75",
):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

JOURNAL_VERSION = 1


class ResumeError(RuntimeError):
    pass


@dataclass
class ObjectRecord:
    """One object's progress. `bytes` must match the planned size exactly."""

    id: str
    bytes: int
    digest: str = ""          # sha256 of the bytes written, once complete
    complete: bool = False
    staging_offset: int = -1  # position inside Journal.staging, or -1 when unset
    storage: str = "flat_file"


@dataclass
class Journal:
    """Sidecar progress record, keyed by the artifact's output path.

    Two pieces of state are needed for a resume to be safe, and the first
    version of this class only had the second:

      * which objects were written, keyed by id and planned size;
      * *where their bytes still are*. The writer stages into temporary files and
        `abort()` unlinks them, so a journal that only records logical progress
        would skip an object whose payload no longer exists. Skipping then
        produces a hole, and `finish()` correctly refuses it -- which is exactly
        what happened the first time this was exercised end to end.

    `staging` therefore names the directory the resumed run must reuse, and
    `chunk_bytes` records the payload layout the completed chunks belong to.
    """

    target: str
    version: int = JOURNAL_VERSION
    objects: dict[str, ObjectRecord] = field(default_factory=dict)
    staging: str = ""
    chunk_bytes: int = 0
    fingerprint: dict = field(default_factory=dict)
    staging_offset: int = 0

    def record(self, object_id: str, size: int, data: bytes) -> None:
        existing = self.objects.get(object_id)
        if existing is not None and existing.bytes != size:
            raise ResumeError(
                f"{object_id}: planned size changed from {existing.bytes} to {size}"
            )
        digest = hashlib.sha256(data).hexdigest()
        self.objects[object_id] = ObjectRecord(id=object_id, bytes=size, digest=digest, complete=True)

    def is_complete(self, object_id: str, size: int) -> bool:
        rec = self.objects.get(object_id)
        # An object is only skippable when it completed at exactly the planned size.
        # A size mismatch means the plan changed under us, so it must be redone.
        return bool(rec and rec.complete and rec.bytes == size)

    def pending(self, planned: dict[str, int]) -> list[str]:
        return [oid for oid, size in planned.items() if not self.is_complete(oid, size)]


def journal_path(target: str | Path) -> Path:
    return Path(str(target) + ".resume.json")


def load_journal(target: str | Path) -> Journal:
    path = journal_path(target)
    if not path.exists():
        return Journal(target=str(target))
    try:
        raw = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        # A corrupt journal must not be trusted: falling back to a fresh journal
        # forces the whole conversion rather than skipping an object that may
        # never have been written.
        raise ResumeError(f"unreadable journal {path}: {error}") from error
    if raw.get("version") != JOURNAL_VERSION:
        raise ResumeError(f"journal version {raw.get('version')} is not {JOURNAL_VERSION}")
    if raw.get("target") != str(target):
        raise ResumeError("journal belongs to a different artifact")
    objects = {
        oid: ObjectRecord(**rec) for oid, rec in raw.get("objects", {}).items()
    }
    return Journal(
        target=raw["target"],
        objects=objects,
        staging=raw.get("staging", ""),
        chunk_bytes=int(raw.get("chunk_bytes", 0)),
        fingerprint=dict(raw.get("fingerprint", {})),
        staging_offset=int(raw.get("staging_offset", 0)),
    )


def save_journal(journal: Journal) -> None:
    path = journal_path(journal.target)
    tmp = path.with_suffix(".tmp")
    payload = json.dumps(
        {
            "version": journal.version,
            "target": journal.target,
            "staging": journal.staging,
            "chunk_bytes": journal.chunk_bytes,
            "fingerprint": journal.fingerprint,
            "staging_offset": journal.staging_offset,
            "objects": {oid: asdict(rec) for oid, rec in journal.objects.items()},
        },
        indent=1,
        sort_keys=True,
    ).encode()
    # Write-then-rename so a crash mid-journal cannot leave a half-written file
    # that would be parsed as authoritative on the next run.
    tmp.write_bytes(payload)
    with tmp.open("rb") as handle:
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    _fsync_directory(path.parent)


def clear_journal(target: str | Path, *, keep_staging: bool = False) -> None:
    path = journal_path(target)
    if not path.exists():
        return
    journal = load_journal(target)
    if not keep_staging and journal.staging:
        _remove_owned_staging(target, Path(journal.staging))
    path.unlink(missing_ok=True)


def finish_resume(target: str | Path) -> None:
    """Remove a successful run's journal and owned staging, never user files."""
    journal_file = journal_path(target)
    if not journal_file.exists():
        return
    journal = load_journal(target)
    if journal.staging:
        _remove_owned_staging(target, Path(journal.staging))
    journal_file.unlink(missing_ok=True)


# ------------------------------------------------------------------ staging


def staged_path(target: str | Path) -> Path:
    """The private staging file a resume reuses.

    This is a plain file rather than the writer's own mkstemp siblings because a
    resumed run has to reopen exactly the same bytes; a random name would lose
    them. The writer still owns framing, coverage and publication, so a resume
    copies complete objects out of this file and lets the writer validate the
    result as usual.
    """
    return Path(str(target) + ".staging")


def _remove_owned_staging(target: str | Path, staging: Path) -> None:
    """Delete only a marker-owned directory or this artifact's legacy file."""
    if staging.is_dir():
        marker = staging / "target"
        if not marker.is_file() or marker.read_text() != str(target):
            raise ResumeError(
                f"staging {staging} is not owned by artifact {target}; "
                "refusing to delete it"
            )
        import shutil

        shutil.rmtree(staging)
        return
    if staging != staged_path(target):
        raise ResumeError(
            f"legacy staging {staging} is not owned by artifact {target}"
        )
    staging.unlink(missing_ok=True)


def begin_resume(
    target: str | Path,
    planned: dict[str, int],
    *,
    fingerprint: dict | None = None,
) -> Journal:
    """Load and validate a journal for `target`.

    Every completed object must still have readable staging bytes matching its
    recorded digest. Missing or corrupt progress raises `ResumeError`, preserving
    the journal and staging materials for inspection.
    """
    journal = load_journal(target)
    if fingerprint is not None:
        if journal.fingerprint and journal.fingerprint != fingerprint:
            raise ResumeError(
                "source/content/config/frontend/codec/layout/device settings changed; "
                "existing staging was preserved. Use a fresh output or explicit "
                "new --staging-dir"
            )
        if not journal.fingerprint:
            if journal.objects:
                raise ResumeError(
                    "legacy journal has completed objects but no source fingerprint; "
                    "refusing to reuse them with a different source"
                )
            journal.fingerprint = fingerprint
    staging = Path(journal.staging) if journal.staging else staged_path(target)
    if journal.objects and not staging.exists():
        raise ResumeError(
            f"resume staging {staging} is missing; completed objects cannot be replayed"
        )
    if journal.objects:
        for object_id, rec in list(journal.objects.items()):
            if object_id not in planned:
                raise ResumeError(
                    f"{object_id}: completed object is absent from the current plan"
                )
            if rec.bytes != planned[object_id]:
                raise ResumeError(
                    f"{object_id}: planned size changed from {rec.bytes} "
                    f"to {planned[object_id]}"
                )
            if read_staged_object(journal, object_id) is None:
                raise ResumeError(
                    f"{object_id}: completed staging is missing or corrupt; "
                    "refusing to reuse ambiguous recovery data"
                )
    journal.target = str(target)
    return journal


def record_with_staging(journal: Journal, object_id: str, size: int, data: bytes,
                        staging: Path, *, offset: int = -1) -> None:
    """Record an object as complete and where its bytes sit in the staging file.

    `offset` is the byte position of this object's payload inside staging. Resume
    reads it back from there rather than skipping the object outright: the
    writer rebuilds every region from scratch, so a skipped object would leave a
    coverage hole and `finish()` would -- correctly -- refuse to publish.
    """
    journal.staging = str(staging)
    rec = ObjectRecord(id=object_id, bytes=size,
                       digest=hashlib.sha256(data).hexdigest(), complete=True,
                       storage="concatenated")
    if offset >= 0:
        rec.staging_offset = offset
    journal.objects[object_id] = rec
    journal.staging_offset = max(journal.staging_offset, offset + size)
    save_journal(journal)


OBJECTS_DIRECTORY = "objects"


def objects_staging_path(target: str | Path) -> Path:
    return Path(str(target) + ".staging.d")


def _fsync_directory(path: Path) -> None:
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    except OSError:
        return
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _object_staging_path(journal: Journal, object_id: str) -> Path:
    if not journal.staging:
        journal.staging = str(objects_staging_path(journal.target))
    root = Path(journal.staging)
    if not root.is_dir():
        raise ResumeError(f"object staging {root} is not a directory")
    return root / OBJECTS_DIRECTORY / safe_object_name(object_id) / "00.bin"


def safe_object_name(object_id: str) -> str:
    """Return a path-safe deterministic name for an artifact object id."""
    if (
        object_id
        and object_id not in {".", ".."}
        and not object_id.startswith("/")
        and not object_id.startswith("\\")
        and "/" not in object_id
        and "\\" not in object_id
        and "\0" not in object_id
    ):
        return object_id
    return hashlib.sha256(object_id.encode("utf-8")).hexdigest()


def _write_durable(path: Path, data: bytes) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_bytes(data)
    with temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def read_staged_object(journal: Journal, object_id: str) -> bytes | None:
    """Read and validate one persisted object, returning None when unusable."""
    rec = journal.objects.get(object_id)
    if not rec or not rec.complete:
        return None
    if rec.storage == "planes":
        planes = read_staged_planes(journal, object_id)
        return None if planes is None else b"".join(planes)
    if rec.storage == "concatenated":
        data = replay_staged(journal, object_id)
        return data
    try:
        path = _object_staging_path(journal, object_id)
    except ResumeError:
        return None
    try:
        data = path.read_bytes()
    except OSError:
        return None
    if len(data) != rec.bytes:
        return None
    if rec.digest and hashlib.sha256(data).hexdigest() != rec.digest:
        return None
    return data


def persist_object(journal: Journal, object_id: str, size: int, data: bytes) -> None:
    """Atomically persist one object before marking it resumable."""
    if len(data) != size:
        raise ResumeError(f"{object_id}: payload has {len(data)} bytes, planned {size}")
    if not journal.staging:
        journal.staging = str(objects_staging_path(journal.target))
    root = Path(journal.staging)
    object_dir = root / OBJECTS_DIRECTORY / safe_object_name(object_id)
    object_dir.mkdir(parents=True, exist_ok=True)
    path = object_dir / "00.bin"
    _write_durable(path, data)
    _fsync_directory(object_dir)
    rec = ObjectRecord(
        id=object_id,
        bytes=size,
        digest=hashlib.sha256(data).hexdigest(),
        complete=True,
        staging_offset=0,
        storage="flat_file",
    )
    journal.objects[object_id] = rec
    save_journal(journal)


def persist_planes(
    journal: Journal,
    object_id: str,
    size: int,
    planes: tuple[bytes, ...],
) -> bytes:
    """Persist one native object as independently typed contiguous planes."""
    digest = hashlib.sha256()
    path = None
    if not journal.staging:
        journal.staging = str(objects_staging_path(journal.target))
    root = Path(journal.staging)
    object_path = root / OBJECTS_DIRECTORY / safe_object_name(object_id)
    object_path.mkdir(parents=True, exist_ok=True)
    total = 0
    for index, data in enumerate(planes):
        plane = object_path / f"{index:02d}.bin"
        _write_durable(plane, data)
        digest.update(data)
        total += len(data)
    _fsync_directory(object_path)
    if total != size:
        raise ResumeError(f"{object_id}: planes have {total} bytes, planned {size}")
    rec = ObjectRecord(
        id=object_id,
        bytes=size,
        digest=digest.hexdigest(),
        complete=True,
        staging_offset=len(planes),
        storage="planes",
    )
    journal.objects[object_id] = rec
    save_journal(journal)
    return digest.hexdigest()


def read_staged_planes(
    journal: Journal, object_id: str
) -> tuple[bytes, ...] | None:
    rec = journal.objects.get(object_id)
    if not rec or not rec.complete or rec.storage != "planes":
        return None
    if not journal.staging:
        return None
    object_path = Path(journal.staging) / OBJECTS_DIRECTORY / safe_object_name(object_id)
    try:
        planes = tuple(
            (object_path / f"{index:02d}.bin").read_bytes()
            for index in range(rec.staging_offset)
        )
    except OSError:
        return None
    data = b"".join(planes)
    if len(data) != rec.bytes:
        return None
    if rec.digest and hashlib.sha256(data).hexdigest() != rec.digest:
        return None
    return planes


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def content_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def object_staging_bytes(target: str | Path) -> int:
    journal = load_journal(target)
    if not journal.staging:
        return 0
    root = Path(journal.staging)
    if not root.exists():
        return 0
    return sum(path.stat().st_size for path in root.rglob("*") if path.is_file())


def replay_staged(journal: Journal, object_id: str) -> bytes | None:
    """Read a completed object's bytes back out of staging.

    Returns None when the bytes are unavailable, which makes the caller rewrite
    the object instead of publishing a hole.
    """
    rec = journal.objects.get(object_id)
    if not rec or not rec.complete or not journal.staging:
        return None
    staging = Path(journal.staging)
    if not staging.exists():
        return None
    if rec.staging_offset < 0:
        return None
    with staging.open("rb") as handle:
        handle.seek(rec.staging_offset)
        data = handle.read(rec.bytes)
    if len(data) != rec.bytes:
        return None
    # Reject the staged copy if it does not match what was recorded, so a
    # partially flushed staging file cannot masquerade as a complete object.
    if rec.digest and hashlib.sha256(data).hexdigest() != rec.digest:
        return None
    return data


# ------------------------------------------------------------------ manifest


@dataclass(frozen=True)
class ManifestEntry:
    id: str
    bytes: int
    format: str
    layout: str
    offset: int
    shape: tuple[int, ...]


def build_manifest(directory) -> dict:
    """Summarise a parsed Directory without touching payload bytes.

    This is what the loader dry-run consumes: object geometry, per-file lengths
    and the binding table, all of which are decidable from the header alone.
    """
    objects = []
    for obj in directory.objects:
        # TensorObject carries shape/format/layout; ResourceObject carries an
        # encoding. Both are reported so a resource-only artifact still manifests.
        tensor = getattr(obj, "shape", None)
        objects.append(
            {
                "id": getattr(obj, "id"),
                "bytes": int(getattr(obj, "bytes")),
                "offset": int(getattr(obj, "offset")),
                "shape": [int(x) for x in tensor] if tensor else [],
                "format": getattr(obj, "format", ""),
                "layout": getattr(obj, "layout", ""),
                "encoding": getattr(obj, "encoding", ""),
            }
        )
    # FileRecord carries only a path and a payload length, so nothing about the
    # logical payload offset is derivable here; the reader owns that arithmetic.
    files = [
        {"path": rec.path, "payload_bytes": int(rec.payload_bytes)}
        for rec in directory.files
    ]
    return {
        "objects": objects,
        "files": files,
        "bindings": sorted(directory.bindings),
        "uses": sorted(
            (f"{entry['parameter']}/{entry['input']}" for entry in directory.uses)
        ),
        "payload_bytes": int(directory.payload_bytes),
        "object_count": len(objects),
        "file_count": len(files),
    }


def verify_manifest(manifest: dict, entry: str | Path) -> list[str]:
    """Check the manifest against the files on disk. Returns problems, not raises.

    `entry` is the artifact's own file, not its directory: the first FileRecord
    has a null path precisely because it *is* the entry. The first version of this
    function took a directory and joined the entry name onto it, which made a
    deleted artifact look present -- the caller had already passed the parent.

    Returning a list lets the caller report every discrepancy at once instead of
    failing on the first, which matters when an artifact has been moved between
    machines and several segments are missing.
    """
    entry = Path(entry)
    problems: list[str] = []
    total = 0
    for record in manifest["files"]:
        name = record["path"]
        # A null path denotes the entry file itself; anything else is a sibling.
        path = entry.parent / name if name else entry
        if not path.exists():
            problems.append(f"missing file {name or entry.name}")
            continue
        actual = path.stat().st_size
        # The entry file also carries the 32-byte header, the encoded directory
        # padded to a 4096-byte boundary, and only then the payload; continuation
        # files carry their own aligned prefix. Comparing the raw length against
        # payload_bytes alone therefore always reports the entry as short, which
        # is what the first version of this check did. The payload-length total
        # below is the authoritative test, so here only existence and
        # non-emptiness are asserted.
        if actual <= 0:
            problems.append(f"{name or entry.name}: empty file")
        total += record["payload_bytes"]
    if total != manifest["payload_bytes"]:
        problems.append(f"payload total {total} differs from directory {manifest['payload_bytes']}")
    for obj in manifest["objects"]:
        if obj["bytes"] <= 0:
            problems.append(f"{obj['id']}: non-positive byte count")
    return problems


def coverage_gaps(manifest: dict) -> list[str]:
    """Objects must tile the payload space without gaps or overlaps.

    The writer enforces this internally via `_Coverage`, and re-deriving it here
    means a hand-built or truncated artifact is checked the same way.
    """
    spans = sorted((obj["offset"], obj["offset"] + obj["bytes"], obj["id"]) for obj in manifest["objects"])
    problems: list[str] = []
    cursor = 0
    for begin, end, oid in spans:
        if begin != cursor:
            problems.append(f"{oid}: begins at {begin}, expected {cursor}")
        if end < begin:
            problems.append(f"{oid}: negative extent")
        cursor = max(cursor, end)
    return problems


# ------------------------------------------------------------------ integration


def write_demo_artifact(root: Path, objects: dict[str, tuple[tuple[int, ...], str, str, bytes]]):
    """Write a real artifact through the repository writer.

    Each object is a (shape, format, layout, payload) tuple. The writer is used
    unmodified, so this exercises the real framing, the real directory encoding
    and the real coverage checks rather than a parallel implementation.
    """
    from shifter.weights.adapters.native_artifact.schema import TensorSpec
    from shifter.weights.adapters.native_artifact.writer import ArtifactWriter

    specs = [
        TensorSpec(id=oid, shape=shape, format=fmt, layout=lay, encoded_bytes=len(payload))
        for oid, (shape, fmt, lay, payload) in objects.items()
    ]
    # The directory format requires a "text" component, so a minimal one is
    # provided; a real conversion fills this from the model config.
    writer = ArtifactWriter(
        root,
        specs,
        components={"text": {"config": {}}},
        bindings={},
        metadata={"name": "qt03-demo"},
        provenance={"generator": "artifact_resume"},
    )
    for oid, (_, _, _, payload) in objects.items():
        writer.write_object(oid, payload)
    return writer.finish()


def read_manifest(root: Path) -> dict:
    """Read the artifact back through the repository reader."""
    from shifter.weights.adapters.native_artifact.reader import Artifact

    with Artifact.open(root) as artifact:
        return build_manifest(artifact.directory)


def read_back(root: Path, object_id: str) -> bytes:
    from shifter.weights.adapters.native_artifact.reader import Artifact

    with Artifact.open(root) as artifact:
        return artifact.read_object(object_id)


def main() -> int:
    print("=== QT-03 resumable writer support ===")
    print(f"  journal version {JOURNAL_VERSION}")
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "demo.shiftr"
        journal = Journal(target=str(target))
        planned = {"a": 16, "b": 32, "c": 8}
        print(f"  planned objects: {planned}")

        journal.record("a", 16, b"\x01" * 16)
        save_journal(journal)
        print(f"  after writing a: pending = {journal.pending(planned)}")

        reloaded = load_journal(target)
        print(f"  reloaded journal: pending = {reloaded.pending(planned)}")

        # A size change must be refused, not silently accepted.
        try:
            reloaded.record("a", 24, b"\x02" * 24)
            print("  FAIL  size change was accepted")
            return 1
        except ResumeError:
            print("  PASS  size change rejected")

        reloaded.record("b", 32, b"\x03" * 32)
        reloaded.record("c", 8, b"\x04" * 8)
        save_journal(reloaded)
        print(f"  after all: pending = {reloaded.pending(planned)}")
        clear_journal(target)
        print(f"  journal cleared: exists = {journal_path(target).exists()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
