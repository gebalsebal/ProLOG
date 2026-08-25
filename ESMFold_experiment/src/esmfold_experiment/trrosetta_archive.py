"""Single-pass readers for the official compressed trRosetta archives."""

import io
import os
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Mapping, Tuple

import numpy as np
import pandas as pd

from esmfold_experiment.msa import (
    NormalizedMsa,
    normalize_encoded_msa_to_query,
    write_normalized_a3m,
)


@dataclass(frozen=True)
class PdbArchiveInventory:
    directory: Path
    unexpected_ids: Tuple[str, ...]



def _atomic_write_bytes(payload: bytes, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w+b",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _atomic_write_normalized(normalized: NormalizedMsa, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
    )
    os.close(descriptor)
    temporary = Path(name)
    try:
        write_normalized_a3m(normalized, temporary)
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def extract_pdb_archive(
    archive_path: Path, protein_ids: Iterable[str], destination: Path
) -> PdbArchiveInventory:
    """Extract exact cohort PDB basenames in one compressed-archive pass."""

    expected = {f"{protein_id}.pdb" for protein_id in protein_ids}
    seen = set()
    unexpected = set()
    with tarfile.open(archive_path, "r:*") as archive:
        for member in archive:
            basename = Path(member.name).name
            if basename not in expected:
                if basename.casefold().endswith(".pdb"):
                    unexpected.add(Path(basename).stem)
                continue
            if basename in seen:
                raise ValueError(f"Duplicate PDB archive member basename: {basename}")
            if not member.isfile():
                raise ValueError(f"PDB archive member is not a regular file: {member.name}")
            handle = archive.extractfile(member)
            if handle is None:
                raise ValueError(f"Could not read PDB archive member: {member.name}")
            _atomic_write_bytes(handle.read(), destination / basename)
            seen.add(basename)
    return PdbArchiveInventory(destination, tuple(sorted(unexpected)))


def prepare_npz_msa_archive(
    archive_path: Path,
    sequences: Mapping[str, str],
    destination: Path,
) -> pd.DataFrame:
    """Stream official encoded MSAs and persist normalized A3Ms and metrics."""

    expected = {f"{protein_id}.npz": protein_id for protein_id in sequences}
    rows: Dict[str, dict] = {}
    seen = set()
    with tarfile.open(archive_path, "r:*") as archive:
        for member in archive:
            basename = Path(member.name).name
            protein_id = expected.get(basename)
            if protein_id is None:
                if basename.casefold().endswith(".npz"):
                    unexpected_id = Path(basename).stem
                    source = f"{Path(archive_path).resolve()}::{member.name}"
                    rows[unexpected_id] = _failed_row(
                        unexpected_id, source, "unexpected NPZ archive member"
                    )
                continue
            source = f"{Path(archive_path).resolve()}::{member.name}"
            normalized_path = (destination / f"{protein_id}.a3m").resolve()
            if basename in seen:
                rows[protein_id] = _failed_row(
                    protein_id, source, f"duplicate NPZ archive member: {basename}"
                )
                continue
            seen.add(basename)
            try:
                if not member.isfile():
                    raise ValueError("NPZ archive member is not a regular file")
                handle = archive.extractfile(member)
                if handle is None:
                    raise ValueError("could not read NPZ archive member")
                with np.load(io.BytesIO(handle.read()), allow_pickle=False) as payload:
                    if "msa" not in payload:
                        raise ValueError("NPZ archive member has no 'msa' array")
                    encoded = payload["msa"]
                normalized = normalize_encoded_msa_to_query(
                    encoded, sequences[protein_id]
                )
                _atomic_write_normalized(normalized, normalized_path)
                neff = normalized.neff
                rows[protein_id] = {
                    "protein_id": protein_id,
                    "status": "ok",
                    "failure_reason": "",
                    "source_a3m_path": source,
                    "normalized_a3m_path": str(normalized_path),
                    "raw_depth": normalized.raw_depth,
                    "unique_depth": normalized.unique_depth,
                    "rejected_depth": 0,
                    "neff": neff,
                    "neff_per_length": neff / len(normalized.query_sequence),
                }
            except (OSError, ValueError) as error:
                rows[protein_id] = _failed_row(protein_id, source, str(error))

    for protein_id in sequences:
        if protein_id not in rows:
            rows[protein_id] = _failed_row(
                protein_id,
                str(Path(archive_path).resolve()),
                f"missing NPZ archive member: {protein_id}.npz",
            )
    ordered_rows = [rows[protein_id] for protein_id in sequences]
    ordered_rows.extend(
        rows[protein_id] for protein_id in sorted(set(rows) - set(sequences))
    )
    return pd.DataFrame(ordered_rows)


def _failed_row(protein_id: str, source: str, reason: str) -> dict:
    return {
        "protein_id": protein_id,
        "status": "failed",
        "failure_reason": reason,
        "source_a3m_path": source,
        "normalized_a3m_path": "",
        "raw_depth": 0,
        "unique_depth": 0,
        "rejected_depth": 0,
        "neff": 0.0,
        "neff_per_length": 0.0,
    }
