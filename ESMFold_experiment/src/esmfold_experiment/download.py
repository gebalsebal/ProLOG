"""Resumable downloads and transactional selective archive extraction."""

import contextlib
import fcntl
import hashlib
import json
import os
import shutil
import tarfile
import tempfile
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO, Dict, Iterable, Iterator, List, Mapping, Optional, Tuple

from esmfold_experiment.config import MINIMUM_FREE_GIB
from esmfold_experiment.sources import Source


@dataclass(frozen=True)
class DownloadRecord:
    url: str
    expected_bytes: Optional[int]
    observed_bytes: int
    timestamp: str
    checksum_algorithm: str
    checksum: str
    final_path: Optional[Path]
    resumed_from_bytes: int = 0


@dataclass(frozen=True)
class ExtractionRecord:
    member_name: str
    observed_bytes: int
    timestamp: str
    checksum_algorithm: str
    checksum: str
    final_path: Path
    outer_member_name: Optional[str] = None


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _space_probe(path: Path) -> Path:
    probe = path.expanduser().resolve()
    while not probe.exists():
        probe = probe.parent
    return probe


def _require_space_for(path: Path, payload_bytes: int, minimum_free_gib: float) -> None:
    if minimum_free_gib < MINIMUM_FREE_GIB:
        raise ValueError(
            f"minimum_free_gib must be at least {MINIMUM_FREE_GIB:g} GiB"
        )
    reserve_bytes = int(minimum_free_gib * (1024**3))
    free_bytes = shutil.disk_usage(_space_probe(path)).free
    if free_bytes - payload_bytes < reserve_bytes:
        raise OSError(
            f"Insufficient free space to preserve {minimum_free_gib:.2f} GiB reserve "
            f"while writing {payload_bytes} bytes"
        )


@contextlib.contextmanager
def _open_source(url: str, offset: int = 0) -> Iterator[Tuple[BinaryIO, int]]:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme == "file":
        path = Path(urllib.request.url2pathname(parsed.path))
        with path.open("rb") as handle:
            handle.seek(offset)
            yield handle, offset
        return

    request = urllib.request.Request(url)
    if offset:
        request.add_header("Range", f"bytes={offset}-")
    response = urllib.request.urlopen(request)
    try:
        status = getattr(response, "status", None)
        accepted_offset = offset if offset and status == 206 else 0
        yield response, accepted_offset
    finally:
        response.close()


def _hash_file(path: Path, algorithm: str) -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_download(source: Source, path: Path) -> Tuple[int, str, str]:
    observed_bytes = path.stat().st_size
    if source.expected_bytes is not None and observed_bytes != source.expected_bytes:
        raise ValueError(
            f"Expected {source.expected_bytes} bytes from {source.url}, "
            f"observed {observed_bytes}"
        )
    algorithm = source.checksum_algorithm or "sha256"
    checksum = _hash_file(path, algorithm)
    if source.checksum is not None and checksum.lower() != source.checksum.lower():
        raise ValueError(
            f"Expected {algorithm} checksum {source.checksum}, observed {checksum}"
        )
    return observed_bytes, algorithm, checksum


def download_atomic(
    source: Source, destination: Path, minimum_free_gib: float
) -> DownloadRecord:
    """Download *source* through a resumable sibling `.partial` file."""

    destination = Path(destination)
    if source.expected_bytes is None:
        raise ValueError("expected_bytes is required for materialized downloads")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        try:
            observed, algorithm, checksum = _validate_download(source, destination)
        except ValueError:
            pass
        else:
            return DownloadRecord(
                source.url,
                source.expected_bytes,
                observed,
                _timestamp(),
                algorithm,
                checksum,
                destination.resolve(),
            )

    partial = destination.with_name(f"{destination.name}.partial")
    if (
        partial.exists()
        and source.expected_bytes is not None
        and partial.stat().st_size > source.expected_bytes
    ):
        partial.unlink()
    initial_offset = partial.stat().st_size if partial.exists() else 0
    if initial_offset == source.expected_bytes:
        try:
            observed, algorithm, checksum = _validate_download(source, partial)
        except ValueError:
            partial.unlink()
            initial_offset = 0
        else:
            os.replace(partial, destination)
            return DownloadRecord(
                source.url,
                source.expected_bytes,
                observed,
                _timestamp(),
                algorithm,
                checksum,
                destination.resolve(),
                initial_offset,
            )
    remaining = (
        max(source.expected_bytes - initial_offset, 0)
        if source.expected_bytes is not None
        else 0
    )
    _require_space_for(destination, remaining, minimum_free_gib)

    try:
        with _open_source(source.url, initial_offset) as (response, accepted_offset):
            if accepted_offset != initial_offset:
                initial_offset = 0
            mode = "ab" if accepted_offset else "wb"
            with partial.open(mode) as handle:
                for chunk in iter(lambda: response.read(1024 * 1024), b""):
                    handle.write(chunk)
                handle.flush()
                os.fsync(handle.fileno())
        observed, algorithm, checksum = _validate_download(source, partial)
    except ValueError:
        partial.unlink(missing_ok=True)
        raise

    os.replace(partial, destination)
    return DownloadRecord(
        source.url,
        source.expected_bytes,
        observed,
        _timestamp(),
        algorithm,
        checksum,
        destination.resolve(),
        initial_offset,
    )


def _safe_member_name(name: str) -> bool:
    path = PurePosixPath(name)
    return not path.is_absolute() and ".." not in path.parts


def _validate_member_mapping(members: Mapping[str, Path]) -> Dict[str, Path]:
    validated: Dict[str, Path] = {}
    destinations = set()
    for basename, destination in members.items():
        if not basename or PurePosixPath(basename).name != basename:
            raise ValueError(f"Allowed member {basename!r} must be an exact basename")
        resolved_destination = Path(destination)
        destination_key = resolved_destination.resolve()
        if destination_key in destinations:
            raise ValueError("Each selected member must have a distinct destination")
        destinations.add(destination_key)
        validated[basename] = resolved_destination
    if not validated:
        raise ValueError("At least one archive member must be selected")
    return validated


def _scan_members(
    archive: tarfile.TarFile,
    members: Mapping[str, Path],
    minimum_free_gib: Optional[float] = None,
    outer_member_name: Optional[str] = None,
) -> Tuple[List[ExtractionRecord], List[Tuple[Path, Path]]]:
    selected = _validate_member_mapping(members)
    found = set()
    records: List[ExtractionRecord] = []
    pending: List[Tuple[Path, Path]] = []
    try:
        for member in archive:
            if not _safe_member_name(member.name):
                raise ValueError(f"Unsafe archive member: {member.name}")
            basename = PurePosixPath(member.name).name
            if basename not in selected:
                continue
            if basename in found:
                raise ValueError(f"Duplicate archive member basename: {basename}")
            if not member.isfile():
                raise ValueError(f"Selected archive member is not a regular file: {member.name}")
            destination = selected[basename]
            if minimum_free_gib is not None:
                _require_space_for(destination, member.size, minimum_free_gib)
            destination.parent.mkdir(parents=True, exist_ok=True)
            partial = destination.with_name(f"{destination.name}.partial")
            partial.unlink(missing_ok=True)
            extracted = archive.extractfile(member)
            if extracted is None:
                raise ValueError(f"Could not read selected archive member: {member.name}")
            digest = hashlib.sha256()
            observed = 0
            with extracted, partial.open("wb") as output:
                for chunk in iter(lambda: extracted.read(1024 * 1024), b""):
                    output.write(chunk)
                    digest.update(chunk)
                    observed += len(chunk)
                output.flush()
                os.fsync(output.fileno())
            if observed != member.size:
                raise ValueError(
                    f"Expected {member.size} bytes for {member.name}, observed {observed}"
                )
            found.add(basename)
            pending.append((partial, destination))
            records.append(
                ExtractionRecord(
                    member.name,
                    observed,
                    _timestamp(),
                    "sha256",
                    digest.hexdigest(),
                    destination.resolve(),
                    outer_member_name,
                )
            )
        missing = set(selected) - found
        if missing:
            raise ValueError(f"Missing archive member basename(s): {', '.join(sorted(missing))}")
        return records, pending
    except BaseException:
        for partial, _ in pending:
            partial.unlink(missing_ok=True)
        for destination in selected.values():
            destination.with_name(f"{destination.name}.partial").unlink(missing_ok=True)
        raise


def _commit_extractions(pending: List[Tuple[Path, Path]]) -> None:
    backups: Dict[Path, Path] = {}
    committed = set()
    try:
        for _, destination in pending:
            if destination.exists():
                descriptor, backup_name = tempfile.mkstemp(
                    dir=destination.parent,
                    prefix=f".{destination.name}.",
                    suffix=".backup",
                )
                os.close(descriptor)
                backup = Path(backup_name)
                backup.unlink()
                os.link(destination, backup)
                backups[destination] = backup
        for partial, destination in pending:
            os.replace(partial, destination)
            committed.add(destination)
    except BaseException:
        for destination in committed:
            backup = backups.get(destination)
            if backup is None:
                destination.unlink(missing_ok=True)
            else:
                os.replace(backup, destination)
        for partial, _ in pending:
            partial.unlink(missing_ok=True)
        for backup in backups.values():
            backup.unlink(missing_ok=True)
        raise
    for backup in backups.values():
        backup.unlink(missing_ok=True)


def extract_members_atomic(
    archive: Path, members: Mapping[str, Path]
) -> List[ExtractionRecord]:
    """Copy selected regular-file payloads by exact basename from an archive."""

    with tarfile.open(archive, mode="r:*") as handle:
        records, pending = _scan_members(handle, members)
    _commit_extractions(pending)
    return records


def _append_jsonl_atomic_locked(
    path: Path, records: Iterable[Mapping[str, Any]]
) -> None:
    """Append complete JSON records through a validated atomic rewrite."""

    manifest = Path(path)
    existing_lines: List[str] = []
    if manifest.exists():
        text = manifest.read_text(encoding="utf-8")
        lines = text.splitlines()
        last_nonempty = max(
            (index for index, line in enumerate(lines) if line.strip()), default=-1
        )
        for index, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                json.loads(line)
            except json.JSONDecodeError:
                if index == last_nonempty and not text.endswith(("\n", "\r")):
                    break
                raise
            existing_lines.append(line)

    new_lines = [json.dumps(record, sort_keys=True) for record in records]
    manifest.parent.mkdir(parents=True, exist_ok=True)
    temporary: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=manifest.parent,
            prefix=f".{manifest.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            for line in existing_lines + new_lines:
                handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, manifest)
        directory = os.open(
            manifest.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
        )
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def append_jsonl_atomic(
    path: Path, records: Iterable[Mapping[str, Any]]
) -> None:
    """Atomically append JSONL records under a stable cross-process lock."""

    manifest = Path(path)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    lock_path = manifest.with_name(f".{manifest.name}.lock")
    with lock_path.open("a+b") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            _append_jsonl_atomic_locked(manifest, records)
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


class _HashingReader:
    def __init__(self, raw: BinaryIO, algorithm: str) -> None:
        self.raw = raw
        self.digest = hashlib.new(algorithm)
        self.observed_bytes = 0

    def read(self, size: int = -1) -> bytes:
        chunk = self.raw.read(size)
        self.digest.update(chunk)
        self.observed_bytes += len(chunk)
        return chunk


def stream_extract_members_atomic(
    source: Source,
    members: Mapping[str, Path],
    minimum_free_gib: float,
) -> Tuple[DownloadRecord, List[ExtractionRecord]]:
    """Hash an entire remote tar stream while retaining only selected payloads."""

    _require_space_for(next(iter(members.values())), 0, minimum_free_gib)
    algorithm = source.checksum_algorithm or "sha256"
    pending: List[Tuple[Path, Path]] = []
    with _open_source(source.url) as (response, _):
        reader = _HashingReader(response, algorithm)
        try:
            with tarfile.open(fileobj=reader, mode="r|*") as archive:
                records, pending = _scan_members(
                    archive, members, minimum_free_gib=minimum_free_gib
                )
            for _ in iter(lambda: reader.read(1024 * 1024), b""):
                pass
            checksum = reader.digest.hexdigest()
            if (
                source.expected_bytes is not None
                and reader.observed_bytes != source.expected_bytes
            ):
                raise ValueError(
                    f"Expected {source.expected_bytes} bytes from {source.url}, "
                    f"observed {reader.observed_bytes}"
                )
            if source.checksum is not None and checksum.lower() != source.checksum.lower():
                raise ValueError(
                    f"Expected {algorithm} checksum {source.checksum}, observed {checksum}"
                )
        except BaseException:
            for partial, _ in pending:
                partial.unlink(missing_ok=True)
            raise
    _commit_extractions(pending)
    return (
        DownloadRecord(
            source.url,
            source.expected_bytes,
            reader.observed_bytes,
            _timestamp(),
            algorithm,
            checksum,
            None,
        ),
        records,
    )


def stream_extract_nested_members_atomic(
    source: Source,
    members: Mapping[str, Tuple[str, Path]],
    minimum_free_gib: float,
) -> Tuple[DownloadRecord, List[ExtractionRecord]]:
    """Stream selected inner tar members and commit only after outer validation."""

    selected: Dict[str, Tuple[str, Path]] = {}
    destinations = set()
    for outer_basename, (inner_basename, destination) in members.items():
        if not outer_basename or PurePosixPath(outer_basename).name != outer_basename:
            raise ValueError(
                f"Allowed outer member {outer_basename!r} must be an exact basename"
            )
        if not inner_basename or PurePosixPath(inner_basename).name != inner_basename:
            raise ValueError(
                f"Allowed inner member {inner_basename!r} must be an exact basename"
            )
        resolved_destination = Path(destination)
        destination_key = resolved_destination.resolve()
        if destination_key in destinations:
            raise ValueError("Each selected member must have a distinct destination")
        destinations.add(destination_key)
        selected[outer_basename] = (inner_basename, resolved_destination)
    if not selected:
        raise ValueError("At least one nested archive member must be selected")

    _require_space_for(next(iter(selected.values()))[1], 0, minimum_free_gib)
    algorithm = source.checksum_algorithm or "sha256"
    found = set()
    records: List[ExtractionRecord] = []
    pending: List[Tuple[Path, Path]] = []
    with _open_source(source.url) as (response, _):
        reader = _HashingReader(response, algorithm)
        try:
            with tarfile.open(fileobj=reader, mode="r|*") as outer_archive:
                for outer_member in outer_archive:
                    if not _safe_member_name(outer_member.name):
                        raise ValueError(
                            f"Unsafe outer archive member: {outer_member.name}"
                        )
                    outer_basename = PurePosixPath(outer_member.name).name
                    if outer_basename not in selected:
                        continue
                    if outer_basename in found:
                        raise ValueError(
                            f"Duplicate outer archive member basename: {outer_basename}"
                        )
                    if not outer_member.isfile():
                        raise ValueError(
                            "Selected outer archive member is not a regular file: "
                            f"{outer_member.name}"
                        )
                    extracted = outer_archive.extractfile(outer_member)
                    if extracted is None:
                        raise ValueError(
                            "Could not read selected outer archive member: "
                            f"{outer_member.name}"
                        )
                    inner_basename, destination = selected[outer_basename]
                    with extracted, tarfile.open(
                        fileobj=extracted,
                        mode="r|*",
                    ) as inner_archive:
                        inner_records, inner_pending = _scan_members(
                            inner_archive,
                            {inner_basename: destination},
                            minimum_free_gib=minimum_free_gib,
                            outer_member_name=outer_member.name,
                        )
                    found.add(outer_basename)
                    records.extend(inner_records)
                    pending.extend(inner_pending)
            missing = set(selected) - found
            if missing:
                raise ValueError(
                    "Missing outer archive member basename(s): "
                    + ", ".join(sorted(missing))
                )
            for _ in iter(lambda: reader.read(1024 * 1024), b""):
                pass
            checksum = reader.digest.hexdigest()
            if (
                source.expected_bytes is not None
                and reader.observed_bytes != source.expected_bytes
            ):
                raise ValueError(
                    f"Expected {source.expected_bytes} bytes from {source.url}, "
                    f"observed {reader.observed_bytes}"
                )
            if (
                source.checksum is not None
                and checksum.lower() != source.checksum.lower()
            ):
                raise ValueError(
                    f"Expected {algorithm} checksum {source.checksum}, "
                    f"observed {checksum}"
                )
        except BaseException:
            for partial, _ in pending:
                partial.unlink(missing_ok=True)
            for _, destination in selected.values():
                destination.with_name(f"{destination.name}.partial").unlink(
                    missing_ok=True
                )
            raise
    _commit_extractions(pending)
    return (
        DownloadRecord(
            source.url,
            source.expected_bytes,
            reader.observed_bytes,
            _timestamp(),
            algorithm,
            checksum,
            None,
        ),
        records,
    )
