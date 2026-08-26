"""MMseqs2 parsing, summarization, and resumable batch helpers."""

import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence, Tuple

import pandas as pd

from esmfold_experiment.io import atomic_write_json, atomic_write_tsv

MMSEQS_COLUMNS: Tuple[str, ...] = (
    "query", "target", "evalue", "bits", "pident", "alnlen",
    "qstart", "qend", "qlen", "tstart", "tend", "tlen", "qcov", "tcov",
)
_FLOAT_COLUMNS = ("evalue", "bits", "pident", "qcov", "tcov")
_INTEGER_COLUMNS = ("alnlen", "qstart", "qend", "qlen", "tstart", "tend", "tlen")


@dataclass(frozen=True)
class SimilarityThresholds:
    """Fractional similarity boundaries used at the Python API."""

    identity: float = 0.30
    primary_coverage: float = 0.80
    coverage_thresholds: Tuple[float, ...] = (0.50, 0.70, 0.80, 0.90)
    evalue: float = 1.0

    def __post_init__(self) -> None:
        fractions = (self.identity, self.primary_coverage) + tuple(self.coverage_thresholds)
        if any(not math.isfinite(value) or value < 0.0 or value > 1.0 for value in fractions):
            raise ValueError("identity and coverage thresholds must be fractions in [0, 1]")
        if not math.isfinite(self.evalue) or self.evalue != 1.0:
            raise ValueError("evalue must be exactly 1.0")


@dataclass(frozen=True)
class OodLabels:
    strict_proxy_ood: bool
    uniref50_status: str
    uniref90_status: str
    uniref50_max_identity_primary: Optional[float]
    uniref90_max_identity_primary: Optional[float]
    uniref50_max_identity_all: Optional[float]
    uniref90_max_identity_all: Optional[float]


def parse_mmseqs_tsv(path: Path) -> pd.DataFrame:
    """Parse converted MMseqs output and normalize percent identity once."""

    source = Path(path)
    if not source.exists() or source.stat().st_size == 0:
        frame = pd.DataFrame(columns=MMSEQS_COLUMNS)
    else:
        frame = pd.read_csv(source, sep="\t", names=MMSEQS_COLUMNS, header=None)
    for column in _FLOAT_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="raise").astype(float)
    for column in _INTEGER_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="raise").astype("int64")
    frame["query"] = frame["query"].astype(object)
    frame["target"] = frame["target"].astype(object)
    frame["pident"] = frame["pident"] / 100.0
    if not frame.empty:
        if not frame["pident"].between(0.0, 1.0).all():
            raise ValueError("MMseqs pident must be a percentage in [0, 100]")
        for coverage in ("qcov", "tcov"):
            if not frame[coverage].between(0.0, 1.0).all():
                raise ValueError(f"MMseqs {coverage} must be a fraction in [0, 1]")
    return frame


def _coverage_column(threshold: float) -> str:
    return f"max_identity_qcov_{threshold:.1f}".replace(".", "_")


def _none_if_missing(value: Any) -> Optional[float]:
    if value is None or pd.isna(value):
        return None
    return float(value)


def summarize_hits(
    hits: pd.DataFrame,
    thresholds: SimilarityThresholds,
    query_ids: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Summarize valid hits per query with deterministic representative hits."""

    missing = set(MMSEQS_COLUMNS).difference(hits.columns)
    if missing:
        raise ValueError(f"missing MMseqs columns: {', '.join(sorted(missing))}")
    for column in ("pident", "qcov", "tcov"):
        values = pd.to_numeric(hits[column], errors="raise")
        if not values.between(0.0, 1.0).all():
            raise ValueError(f"{column} must be a finite fraction in [0, 1] at the Python boundary")
    queries = list(dict.fromkeys(
        str(value) for value in (query_ids if query_ids is not None else hits["query"].tolist())
    ))
    valid = hits.loc[hits["evalue"] < thresholds.evalue].copy()
    if not valid.empty:
        valid = valid.sort_values(
            ["query", "target", "pident", "qcov", "tcov", "alnlen", "evalue", "bits"],
            ascending=[True, True, False, False, False, False, True, False],
            kind="stable",
        ).drop_duplicates(["query", "target"], keep="first")

    rows = []
    for query in queries:
        query_hits = valid.loc[valid["query"].astype(str) == query]
        row = {
            "query": query,
            "hit_count": int(len(query_hits)),
            "max_identity_all": float(query_hits["pident"].max()) if not query_hits.empty else None,
        }
        for coverage in thresholds.coverage_thresholds:
            qualified = query_hits.loc[query_hits["qcov"] >= coverage]
            row[_coverage_column(coverage)] = (
                float(qualified["pident"].max()) if not qualified.empty else None
            )
        primary = query_hits.loc[query_hits["qcov"] >= thresholds.primary_coverage]
        if primary.empty:
            row.update({
                "status": "no_valid_hit" if query_hits.empty else "no_primary_hit",
                "max_identity_primary": None,
                "selected_target": None,
                "selected_identity": None,
                "selected_qcov": None,
                "selected_tcov": None,
                "selected_alnlen": None,
                "selected_evalue": None,
                "selected_bits": None,
            })
        else:
            selected = primary.sort_values(
                ["pident", "qcov", "tcov", "alnlen", "evalue", "bits", "target"],
                ascending=[False, False, False, False, True, False, True],
                kind="stable",
            ).iloc[0]
            row.update({
                "status": "hit",
                "max_identity_primary": float(primary["pident"].max()),
                "selected_target": str(selected["target"]),
                "selected_identity": float(selected["pident"]),
                "selected_qcov": float(selected["qcov"]),
                "selected_tcov": float(selected["tcov"]),
                "selected_alnlen": int(selected["alnlen"]),
                "selected_evalue": float(selected["evalue"]),
                "selected_bits": float(selected["bits"]),
            })
        rows.append(row)
    return pd.DataFrame(rows)


def _summary_value(summary: Any, key: str, default: Any = None) -> Any:
    if isinstance(summary, Mapping):
        return summary.get(key, default)
    return getattr(summary, key, default)


def classify_proxy_ood(
    uniref50: Any,
    uniref90: Any,
    *,
    identity_threshold: float = 0.30,
) -> OodLabels:
    """Classify strict proxy OOD while retaining per-database evidence."""

    identity50 = _none_if_missing(_summary_value(uniref50, "max_identity_primary"))
    identity90 = _none_if_missing(_summary_value(uniref90, "max_identity_primary"))
    has_match50 = identity50 is not None and identity50 >= identity_threshold
    has_match90 = identity90 is not None and identity90 >= identity_threshold
    return OodLabels(
        strict_proxy_ood=not has_match50 and not has_match90,
        uniref50_status=str(_summary_value(uniref50, "status", "unknown")),
        uniref90_status=str(_summary_value(uniref90, "status", "unknown")),
        uniref50_max_identity_primary=identity50,
        uniref90_max_identity_primary=identity90,
        uniref50_max_identity_all=_none_if_missing(_summary_value(uniref50, "max_identity_all")),
        uniref90_max_identity_all=_none_if_missing(_summary_value(uniref90, "max_identity_all")),
    )


def run_mmseqs_command(
    executable: Path, arguments: Sequence[str]
) -> subprocess.CompletedProcess[str]:
    """Run MMseqs with an argv vector; shell parsing is never involved."""

    return subprocess.run(
        [str(Path(executable)), *(str(argument) for argument in arguments)],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _batch_content_sha256(cohort: pd.DataFrame) -> str:
    records = [
        {"protein_id": str(record.protein_id), "sequence": str(record.sequence)}
        for record in cohort.itertuples(index=False)
    ]
    return _canonical_sha256({"ordered_records": records})


def _mmseqs_provenance(executable: Path) -> Mapping[str, Any]:
    binary = Path(executable).resolve()
    version = run_mmseqs_command(binary, ["version"]).stdout.strip()
    return {
        "binary": str(binary),
        "binary_sha256": _sha256(binary),
        "version": version,
    }


def _target_file_provenance(target_db: Path) -> Mapping[str, Any]:
    target = Path(target_db).resolve()
    return {"target_db": str(target), "target_sha256": _sha256(target)}


def _batch_provenance(
    cohort: pd.DataFrame,
    target: Mapping[str, Any],
    thresholds: SimilarityThresholds,
    mmseqs: Mapping[str, Any],
    threads: int,
) -> Mapping[str, Any]:
    return {
        "provenance_schema_version": 1,
        "batch_content_sha256": _batch_content_sha256(cohort),
        "query_count": int(len(cohort)),
        "target_database": dict(target),
        "thresholds": {
            "identity": thresholds.identity,
            "primary_coverage": thresholds.primary_coverage,
            "coverage_thresholds": list(thresholds.coverage_thresholds),
            "evalue": thresholds.evalue,
        },
        "output_schema": {
            "columns": list(MMSEQS_COLUMNS),
            "pident_unit": "fraction",
            "coverage_unit": "fraction",
        },
        "mmseqs": dict(mmseqs),
        "command": {
            "threads": threads,
            "search_evalue": thresholds.evalue,
            "format_output": ",".join(MMSEQS_COLUMNS),
            "persistent_prefilter_index": False,
        },
    }



def write_batch_manifest(
    path: Path,
    *,
    database: str,
    batch_id: str,
    query_ids: Iterable[str],
    converted_tsv: Path,
    summary_tsv: Path,
    provenance: Optional[Mapping[str, Any]] = None,
) -> None:
    """Atomically commit a completed batch transaction manifest."""

    converted = Path(converted_tsv).resolve()
    summary = Path(summary_tsv).resolve()
    if not converted.is_file() or not summary.is_file():
        raise FileNotFoundError("batch artifacts must exist before manifest commit")
    atomic_write_json({
        "schema_version": 2,
        "status": "complete",
        "database": database,
        "batch_id": batch_id,
        "query_ids": list(query_ids),
        "provenance": dict(provenance or {}),
        "artifacts": {
            "converted_tsv": {"path": str(converted), "sha256": _sha256(converted)},
            "summary_tsv": {"path": str(summary), "sha256": _sha256(summary)},
        },
    }, path)


def batch_is_complete(
    path: Path,
    database: str,
    batch_id: str,
    expected_provenance: Optional[Mapping[str, Any]] = None,
) -> bool:
    """Return true only for a complete manifest whose artifacts still verify."""

    manifest = Path(path)
    try:
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        if (
            payload.get("schema_version") != 2
            or payload.get("status") != "complete"
            or payload.get("database") != database
            or payload.get("batch_id") != batch_id
            or (
                expected_provenance is not None
                and payload.get("provenance") != dict(expected_provenance)
            )
        ):
            return False
        artifacts = payload["artifacts"]
        for name in ("converted_tsv", "summary_tsv"):
            artifact = artifacts[name]
            artifact_path = Path(artifact["path"])
            if not artifact_path.is_file() or _sha256(artifact_path) != artifact["sha256"]:
                return False
        return True
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return False


@dataclass(frozen=True)
class BatchResult:
    database: str
    batch_id: str
    converted_tsv: Path
    summary_tsv: Path
    manifest: Path
    temp_directory: Path
    skipped: bool


def _atomic_write_fasta(cohort: pd.DataFrame, destination: Path) -> None:
    required = {"protein_id", "sequence"}
    if not required.issubset(cohort.columns):
        raise ValueError("cohort must contain protein_id and sequence columns")
    identifiers = cohort["protein_id"].astype(str)
    if identifiers.empty or identifiers.duplicated().any():
        raise ValueError("batch protein IDs must be non-empty and unique")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        descriptor, name = tempfile.mkstemp(
            dir=destination.parent, prefix=f".{destination.name}.", suffix=".tmp"
        )
        temporary = Path(name)
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            for record in cohort.itertuples(index=False):
                protein_id = str(record.protein_id)
                sequence = str(record.sequence)
                if not protein_id or any(character.isspace() for character in protein_id):
                    raise ValueError("protein IDs must be non-empty and contain no whitespace")
                if not sequence or any(character.isspace() for character in sequence):
                    raise ValueError("sequences must be non-empty and contain no whitespace")
                handle.write(f">{protein_id}\n{sequence}\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def run_query_batch(
    *,
    executable: Path,
    database: str,
    batch_id: str,
    cohort: pd.DataFrame,
    target_db: Path,
    work_root: Path,
    manifests_root: Path,
    thresholds: SimilarityThresholds,
    threads: int,
    resume: bool,
    reclaim_temp: bool,
    target_provenance: Optional[Mapping[str, Any]] = None,
    mmseqs_provenance: Optional[Mapping[str, Any]] = None,
) -> BatchResult:
    """Run one atomic MMseqs query-batch transaction."""

    if threads <= 0:
        raise ValueError("threads must be greater than zero")
    query_ids = cohort["protein_id"].astype(str).tolist()
    resolved_mmseqs = dict(mmseqs_provenance or _mmseqs_provenance(executable))
    resolved_target = dict(target_provenance or _target_file_provenance(target_db))
    provenance = _batch_provenance(
        cohort, resolved_target, thresholds, resolved_mmseqs, threads
    )
    batch_directory = Path(work_root) / "mmseqs" / database / "batches" / batch_id
    temp_directory = batch_directory / "tmp"
    converted_tsv = Path(work_root) / "mmseqs" / database / "converted" / f"{batch_id}.tsv"
    summary_tsv = Path(work_root) / "mmseqs" / database / "summaries" / f"{batch_id}.tsv"
    manifest = Path(manifests_root) / "mmseqs" / database / f"{batch_id}.json"
    result = BatchResult(
        database=database,
        batch_id=batch_id,
        converted_tsv=converted_tsv,
        summary_tsv=summary_tsv,
        manifest=manifest,
        temp_directory=temp_directory,
        skipped=False,
    )
    if resume and batch_is_complete(
        manifest, database, batch_id, expected_provenance=provenance
    ):
        return BatchResult(**{**result.__dict__, "skipped": True})

    attempts = batch_directory / "attempts"
    attempts.mkdir(parents=True, exist_ok=True)
    attempt = Path(tempfile.mkdtemp(
        dir=attempts, prefix=f"{_canonical_sha256(provenance)[:12]}-"
    ))
    temp_directory = attempt / "tmp"
    result = BatchResult(
        database=database,
        batch_id=batch_id,
        converted_tsv=converted_tsv,
        summary_tsv=summary_tsv,
        manifest=manifest,
        temp_directory=temp_directory,
        skipped=False,
    )
    query_fasta = attempt / "queries.fasta"
    query_db = attempt / "query-db"
    result_db = attempt / "result-db"
    _atomic_write_fasta(cohort, query_fasta)
    temp_directory.mkdir(parents=True, exist_ok=True)
    converted_tsv.parent.mkdir(parents=True, exist_ok=True)
    summary_tsv.parent.mkdir(parents=True, exist_ok=True)

    run_mmseqs_command(executable, ["createdb", str(query_fasta), str(query_db)])
    run_mmseqs_command(
        executable,
        [
            "search", str(query_db), str(target_db), str(result_db),
            str(temp_directory), "--threads", str(threads),
            "-e", str(thresholds.evalue),
        ],
    )
    run_mmseqs_command(
        executable,
        [
            "convertalis", str(query_db), str(target_db), str(result_db),
            str(converted_tsv), "--format-output", ",".join(MMSEQS_COLUMNS),
        ],
    )
    if not converted_tsv.is_file():
        raise RuntimeError("MMseqs conversion did not create the requested TSV")
    hits = parse_mmseqs_tsv(converted_tsv)
    summary = summarize_hits(hits, thresholds, query_ids=query_ids)
    atomic_write_tsv(summary, summary_tsv)
    write_batch_manifest(
        manifest,
        database=database,
        batch_id=batch_id,
        query_ids=query_ids,
        converted_tsv=converted_tsv,
        summary_tsv=summary_tsv,
        provenance=provenance,
    )
    if reclaim_temp:
        shutil.rmtree(temp_directory)
    return result


@dataclass(frozen=True)
class SourceIdentity:
    path: Path
    size: int
    sha256: str


@dataclass(frozen=True)
class DatabaseArtifactIdentity:
    relative_path: str
    size: int
    sha256: str


@dataclass(frozen=True)
class DatabaseIdentity:
    database: str
    database_root: Path
    target_db: Path
    source: SourceIdentity
    artifacts: Tuple[DatabaseArtifactIdentity, ...]
    mmseqs_binary_sha256: str
    mmseqs_version: str
    publication_id: str
    content_sha256: str

    def batch_provenance(self) -> Mapping[str, Any]:
        return {
            "database": self.database,
            "database_content_sha256": self.content_sha256,
            "publication_id": self.publication_id,
            "source_sha256": self.source.sha256,
            "artifact_count": len(self.artifacts),
        }


def _trusted_source_sha256(source: Path, manifests_root: Path) -> Optional[str]:
    provenance = Path(manifests_root) / "downloads.jsonl"
    if not provenance.is_file():
        return None
    matches = set()
    with provenance.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"invalid download provenance at line {line_number}"
                ) from error
            final_path = record.get("final_path")
            if (
                record.get("checksum_algorithm", "").lower() == "sha256"
                and final_path
                and Path(final_path).resolve() == source
            ):
                checksum = str(record.get("checksum", "")).lower()
                try:
                    valid = len(checksum) == 64 and int(checksum, 16) >= 0
                except ValueError:
                    valid = False
                if not valid:
                    raise ValueError("invalid trusted source SHA-256")
                matches.add(checksum)
    if len(matches) > 1:
        raise ValueError("conflicting trusted source SHA-256 values")
    return next(iter(matches), None)


def _source_identity(source_fasta: Path, manifests_root: Path) -> SourceIdentity:
    source = Path(source_fasta).resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    before = source.stat()
    checksum = _sha256(source)
    after = source.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError(f"source FASTA changed while hashing: {source}")
    trusted = _trusted_source_sha256(source, manifests_root)
    if trusted is not None and checksum != trusted:
        raise ValueError(f"trusted source SHA-256 mismatch for {source}")
    return SourceIdentity(path=source, size=after.st_size, sha256=checksum)


def _database_artifacts(database_root: Path) -> Tuple[DatabaseArtifactIdentity, ...]:
    root = Path(database_root).resolve()
    files = sorted(
        (path for path in root.rglob("*") if path.is_file()),
        key=lambda path: path.relative_to(root).as_posix(),
    )
    return tuple(
        DatabaseArtifactIdentity(
            relative_path=path.relative_to(root).as_posix(),
            size=path.stat().st_size,
            sha256=_sha256(path),
        )
        for path in files
    )


def _artifact_records(
    artifacts: Sequence[DatabaseArtifactIdentity],
) -> list[Mapping[str, Any]]:
    return [
        {
            "relative_path": artifact.relative_path,
            "size": artifact.size,
            "sha256": artifact.sha256,
        }
        for artifact in artifacts
    ]


def _database_identity(
    *,
    database: str,
    database_root: Path,
    source: SourceIdentity,
    artifacts: Tuple[DatabaseArtifactIdentity, ...],
    mmseqs: Mapping[str, Any],
    publication_id: str,
    target_relative_path: str = "target-db",
) -> DatabaseIdentity:
    artifact_names = {artifact.relative_path for artifact in artifacts}
    if target_relative_path not in artifact_names:
        raise RuntimeError("MMseqs createdb did not create the database prefix")
    content = {
        "identity_schema_version": 1,
        "database": database,
        "source_sha256": source.sha256,
        "target_db_relative_path": target_relative_path,
        "artifacts": _artifact_records(artifacts),
        "mmseqs_builder": {
            "binary_sha256": mmseqs["binary_sha256"],
            "version": mmseqs["version"],
        },
    }
    root = Path(database_root).resolve()
    return DatabaseIdentity(
        database=database,
        database_root=root,
        target_db=root / target_relative_path,
        source=source,
        artifacts=artifacts,
        mmseqs_binary_sha256=str(mmseqs["binary_sha256"]),
        mmseqs_version=str(mmseqs["version"]),
        publication_id=publication_id,
        content_sha256=_canonical_sha256(content),
    )


def _validated_database_identity(
    manifest: Path,
    database: str,
    source: SourceIdentity,
    mmseqs: Mapping[str, Any],
) -> Optional[DatabaseIdentity]:
    try:
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        if (
            payload.get("schema_version") != 3
            or payload.get("status") != "complete"
            or payload.get("database") != database
            or payload.get("source_fasta") != str(source.path)
            or payload.get("source_size") != source.size
            or payload.get("source_sha256") != source.sha256
            or payload.get("mmseqs_builder") != dict(mmseqs)
        ):
            return None
        database_root = Path(payload["database_root"]).resolve()
        artifacts = _database_artifacts(database_root)
        if _artifact_records(artifacts) != payload.get("artifacts"):
            return None
        identity = _database_identity(
            database=database,
            database_root=database_root,
            source=source,
            artifacts=artifacts,
            mmseqs=mmseqs,
            publication_id=str(payload["publication_id"]),
            target_relative_path=str(payload["target_db_relative_path"]),
        )
        if (
            identity.content_sha256 != payload.get("database_content_sha256")
            or str(identity.target_db) != payload.get("target_db")
        ):
            return None
        return identity
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None


def ensure_target_database(
    *,
    executable: Path,
    database: str,
    source_identity: SourceIdentity,
    work_root: Path,
    manifests_root: Path,
    resume: bool,
    mmseqs_provenance: Mapping[str, Any],
) -> DatabaseIdentity:
    """Validate or atomically publish a complete createdb artifact set."""

    manifest = Path(manifests_root) / "mmseqs" / database / "database.json"
    if resume:
        completed = _validated_database_identity(
            manifest, database, source_identity, mmseqs_provenance
        )
        if completed is not None:
            return completed

    database_parent = Path(work_root) / "mmseqs" / database / "database"
    database_parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(dir=database_parent, prefix=".build-"))
    staging_prefix = staging / "target-db"
    try:
        run_mmseqs_command(
            executable, ["createdb", str(source_identity.path), str(staging_prefix)]
        )
        artifacts = _database_artifacts(staging)
        publication_id = staging.name.removeprefix(".build-")
        staged_identity = _database_identity(
            database=database,
            database_root=staging,
            source=source_identity,
            artifacts=artifacts,
            mmseqs=mmseqs_provenance,
            publication_id=publication_id,
        )
        final_directory = staging.with_name(f"build-{publication_id}-complete")
        os.replace(staging, final_directory)
        identity = DatabaseIdentity(
            database=staged_identity.database,
            database_root=final_directory.resolve(),
            target_db=(final_directory / "target-db").resolve(),
            source=staged_identity.source,
            artifacts=staged_identity.artifacts,
            mmseqs_binary_sha256=staged_identity.mmseqs_binary_sha256,
            mmseqs_version=staged_identity.mmseqs_version,
            publication_id=staged_identity.publication_id,
            content_sha256=staged_identity.content_sha256,
        )
        atomic_write_json({
            "schema_version": 3,
            "status": "complete",
            "database": database,
            "database_root": str(identity.database_root),
            "target_db": str(identity.target_db),
            "target_db_relative_path": "target-db",
            "source_fasta": str(source_identity.path),
            "source_size": source_identity.size,
            "source_sha256": source_identity.sha256,
            "artifacts": _artifact_records(identity.artifacts),
            "publication_id": identity.publication_id,
            "database_content_sha256": identity.content_sha256,
            "persistent_prefilter_index": False,
            "mmseqs_builder": dict(mmseqs_provenance),
        }, manifest)
        return identity
    except Exception:
        # Preserve the explicitly named .build directory for failed-run diagnosis.
        raise


def _write_database_summary(results: Sequence[BatchResult], destination: Path) -> pd.DataFrame:
    frames = [pd.read_csv(result.summary_tsv, sep="\t") for result in results]
    combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    atomic_write_tsv(combined, destination)
    return combined


def _write_ood_summary(
    summary50: pd.DataFrame,
    summary90: pd.DataFrame,
    identity_threshold: float,
    destination: Path,
) -> None:
    left = summary50.add_prefix("uniref50_").rename(columns={"uniref50_query": "query"})
    right = summary90.add_prefix("uniref90_").rename(columns={"uniref90_query": "query"})
    combined = left.merge(right, on="query", how="outer", validate="one_to_one")
    hit50 = combined["uniref50_max_identity_primary"].ge(identity_threshold).fillna(False)
    hit90 = combined["uniref90_max_identity_primary"].ge(identity_threshold).fillna(False)
    combined["strict_proxy_ood"] = ~(hit50 | hit90)
    atomic_write_tsv(combined, destination)


def run_uniref_database(
    *,
    executable: Path,
    database: str,
    cohort: pd.DataFrame,
    source_fasta: Path,
    work_root: Path,
    manifests_root: Path,
    thresholds: SimilarityThresholds,
    batch_size: int,
    threads: int,
    resume: bool,
    reclaim_temp: bool,
) -> Sequence[BatchResult]:
    """Build, search, and summarize exactly one UniRef database."""

    if database not in {"uniref50", "uniref90"}:
        raise ValueError("database must be uniref50 or uniref90")
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero")
    mmseqs_identity = _mmseqs_provenance(executable)
    source_identity = _source_identity(source_fasta, manifests_root)
    target_identity = ensure_target_database(
        executable=executable,
        database=database,
        source_identity=source_identity,
        work_root=work_root,
        manifests_root=manifests_root,
        resume=resume,
        mmseqs_provenance=mmseqs_identity,
    )
    results = []
    for start in range(0, len(cohort), batch_size):
        batch_id = f"{start // batch_size:05d}"
        batch = cohort.iloc[start : start + batch_size].copy()
        results.append(run_query_batch(
            executable=executable,
            database=database,
            batch_id=batch_id,
            cohort=batch,
            target_db=target_identity.target_db,
            work_root=work_root,
            manifests_root=manifests_root,
            thresholds=thresholds,
            threads=threads,
            resume=resume,
            reclaim_temp=reclaim_temp,
            target_provenance=target_identity.batch_provenance(),
            mmseqs_provenance=mmseqs_identity,
        ))
    _write_database_summary(
        results, Path(work_root) / "mmseqs" / database / "summary.tsv"
    )
    return results


def validate_summary_metric_contract(summary: pd.DataFrame, name: str) -> None:
    selected = (
        "max_identity_primary", "selected_target", "selected_identity",
        "selected_qcov", "selected_tcov", "selected_alnlen",
        "selected_evalue", "selected_bits",
    )
    required = {"query", "status", "hit_count", "max_identity_all", *selected}
    if not required.issubset(summary.columns):
        raise ValueError(f"{name} summary metric contract is missing columns")

    def finite(value: Any) -> bool:
        try:
            return math.isfinite(float(value))
        except (TypeError, ValueError):
            return False

    for row in summary.to_dict("records"):
        status = str(row["status"])
        count = row["hit_count"]
        if not finite(count) or int(count) != float(count) or int(count) < 0:
            raise ValueError(f"{name} summary metric contract has invalid hit_count")
        if status == "hit":
            fractions = (
                row["max_identity_primary"], row["max_identity_all"],
                row["selected_identity"], row["selected_qcov"], row["selected_tcov"],
            )
            if (
                int(count) <= 0
                or any(not finite(value) or not 0.0 <= float(value) <= 1.0 for value in fractions)
                or not pd.notna(row["selected_target"])
                or not isinstance(row["selected_target"], str)
                or not row["selected_target"].strip()
                or not finite(row["selected_alnlen"]) or float(row["selected_alnlen"]) <= 0
                or not finite(row["selected_evalue"]) or float(row["selected_evalue"]) < 0
                or not finite(row["selected_bits"])
            ):
                raise ValueError(f"{name} hit row violates metric contract")
        elif status == "no_valid_hit":
            if int(count) != 0 or pd.notna(row["max_identity_all"]) or any(
                pd.notna(row[column]) for column in selected
            ):
                raise ValueError(f"{name} no-hit row violates metric contract")
        elif status == "no_primary_hit":
            if (
                int(count) <= 0
                or not finite(row["max_identity_all"])
                or not 0.0 <= float(row["max_identity_all"]) <= 1.0
                or any(pd.notna(row[column]) for column in selected)
            ):
                raise ValueError(f"{name} no-primary-hit row violates metric contract")


def publish_proxy_ood_summary(
    uniref50_summary: Path,
    uniref90_summary: Path,
    identity_threshold: float,
    destination: Path,
) -> None:
    """Atomically publish the combined proxy-OOD table after both inputs exist."""

    summary50 = pd.read_csv(Path(uniref50_summary), sep="\t")
    summary90 = pd.read_csv(Path(uniref90_summary), sep="\t")
    terminal = {"hit", "no_valid_hit", "no_primary_hit"}
    for name, summary in (("UniRef50", summary50), ("UniRef90", summary90)):
        if summary.empty:
            raise ValueError(f"{name} summary must be non-empty")
        if "query" not in summary or summary["query"].astype(str).duplicated().any():
            raise ValueError(f"{name} query IDs must be unique")
        if "status" not in summary or not set(summary["status"].astype(str)).issubset(terminal):
            raise ValueError(f"{name} summary must contain terminal valid statuses")
    if set(summary50["query"].astype(str)) != set(summary90["query"].astype(str)):
        raise ValueError("UniRef50 and UniRef90 query sets must be identical")
    validate_summary_metric_contract(summary50, "UniRef50")
    validate_summary_metric_contract(summary90, "UniRef90")
    _write_ood_summary(summary50, summary90, identity_threshold, destination)


def run_uniref_searches(
    *,
    executable: Path,
    cohort: pd.DataFrame,
    uniref50_fasta: Path,
    uniref90_fasta: Path,
    work_root: Path,
    manifests_root: Path,
    thresholds: SimilarityThresholds,
    batch_size: int,
    threads: int,
    resume: bool,
    reclaim_temp: bool,
    final_summary_path: Optional[Path] = None,
) -> Sequence[BatchResult]:
    """Run all UniRef50 batches, then all UniRef90 batches, sequentially."""

    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero")
    all_results = []
    database_summaries = {}
    mmseqs_identity = _mmseqs_provenance(executable)
    for database, source_fasta in (
        ("uniref50", uniref50_fasta),
        ("uniref90", uniref90_fasta),
    ):
        source_identity = _source_identity(source_fasta, manifests_root)
        target_identity = ensure_target_database(
            executable=executable,
            database=database,
            source_identity=source_identity,
            work_root=work_root,
            manifests_root=manifests_root,
            resume=resume,
            mmseqs_provenance=mmseqs_identity,
        )
        database_results = []
        for start in range(0, len(cohort), batch_size):
            batch_id = f"{start // batch_size:05d}"
            batch = cohort.iloc[start : start + batch_size].copy()
            result = run_query_batch(
                executable=executable,
                database=database,
                batch_id=batch_id,
                cohort=batch,
                target_db=target_identity.target_db,
                work_root=work_root,
                manifests_root=manifests_root,
                thresholds=thresholds,
                threads=threads,
                resume=resume,
                reclaim_temp=reclaim_temp,
                target_provenance=target_identity.batch_provenance(),
                mmseqs_provenance=mmseqs_identity,
            )
            database_results.append(result)
            all_results.append(result)
        summary_path = Path(work_root) / "mmseqs" / database / "summary.tsv"
        database_summaries[database] = _write_database_summary(
            database_results, summary_path
        )
    output = final_summary_path or (Path(work_root) / "mmseqs" / "proxy_ood.tsv")
    _write_ood_summary(
        database_summaries["uniref50"],
        database_summaries["uniref90"],
        thresholds.identity,
        output,
    )
    return all_results
