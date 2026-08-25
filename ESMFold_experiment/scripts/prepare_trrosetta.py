#!/usr/bin/env python3
"""Prepare stable-ID trRosetta sequence, structure, and MSA tables."""

import argparse
import os
import tempfile
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from esmfold_experiment.config import load_config
from esmfold_experiment.dataset import (
    CANONICAL_TRROSETTA_IDS_PATH,
    CohortValidationError,
    load_cohort,
    load_expected_ids,
)
from esmfold_experiment.io import atomic_write_tsv
from esmfold_experiment.msa import (
    normalize_a3m_to_query,
    write_normalized_a3m,
)
from esmfold_experiment.structure import build_contact_truth, load_ca_coordinates
from esmfold_experiment.trrosetta_archive import (
    extract_pdb_archive,
    prepare_npz_msa_archive,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--fasta", type=Path)
    parser.add_argument("--pdb-dir", type=Path)
    parser.add_argument("--a3m-dir", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--fixture-mode", action="store_true")
    parser.add_argument("--expected-count", type=int)
    parser.add_argument("--expected-ids", type=Path)
    return parser


def _default_fasta(raw_root: Path) -> Path:
    archive = raw_root / "15051.tar.bz2"
    return archive if archive.exists() else raw_root / "15051.fasta"


def _atomic_savez(destination: Path, **arrays: np.ndarray) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w+b",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".npz",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            np.savez_compressed(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _atomic_write_normalized(normalized: object, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
    )
    os.close(descriptor)
    temporary = Path(name)
    try:
        write_normalized_a3m(normalized, temporary)  # type: ignore[arg-type]
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _structure_rows(
    cohort: pd.DataFrame,
    pdb_directory: Path,
    output_root: Path,
    distance_angstrom: float,
) -> pd.DataFrame:
    rows: List[dict] = []
    artifact_directory = output_root / "structures"
    for record in cohort.itertuples(index=False):
        protein_id = record.protein_id
        pdb_path = (pdb_directory / f"{protein_id}.pdb").resolve()
        artifact_path = (artifact_directory / f"{protein_id}.npz").resolve()
        try:
            structure = load_ca_coordinates(pdb_path, record.sequence)
            truth = build_contact_truth(
                structure.coordinates,
                structure.coordinate_mask,
                distance_angstrom=distance_angstrom,
            )
            _atomic_savez(
                artifact_path,
                coordinates=structure.coordinates,
                coordinate_mask=structure.coordinate_mask,
                query_positions=np.asarray(structure.query_positions, dtype=np.int64),
                pdb_residue_ids=np.asarray(structure.pdb_residue_ids),
                distances=truth.distances,
                contacts=truth.contacts,
                valid_mask=truth.valid_mask,
            )
            rows.append(
                {
                    "protein_id": protein_id,
                    "status": "ok",
                    "failure_reason": "",
                    "pdb_path": str(pdb_path),
                    "artifact_path": str(artifact_path),
                    "ca_count": int(structure.coordinate_mask.sum()),
                    "missing_ca_count": int((~structure.coordinate_mask).sum()),
                }
            )
        except (OSError, ValueError) as error:
            rows.append(
                {
                    "protein_id": protein_id,
                    "status": "failed",
                    "failure_reason": str(error),
                    "pdb_path": str(pdb_path),
                    "artifact_path": "",
                    "ca_count": 0,
                    "missing_ca_count": len(record.sequence),
                }
            )
    return pd.DataFrame(rows)


def _msa_rows(
    cohort: pd.DataFrame, a3m_directory: Path, output_root: Path
) -> pd.DataFrame:
    rows: List[dict] = []
    normalized_directory = output_root / "msa"
    for record in cohort.itertuples(index=False):
        protein_id = record.protein_id
        source_path = (a3m_directory / f"{protein_id}.a3m").resolve()
        normalized_path = (normalized_directory / f"{protein_id}.a3m").resolve()
        try:
            normalized = normalize_a3m_to_query(source_path)
            if normalized.query_sequence != record.sequence:
                raise ValueError(
                    "normalized A3M query does not exactly match the cohort sequence"
                )
            _atomic_write_normalized(normalized, normalized_path)
            failures = [
                f"{rejected.header}: {rejected.reason}"
                for rejected in normalized.rejected_rows
            ]
            neff = normalized.neff
            rows.append(
                {
                    "protein_id": protein_id,
                    "status": "partial" if failures else "ok",
                    "failure_reason": "; ".join(failures),
                    "source_a3m_path": str(source_path),
                    "normalized_a3m_path": str(normalized_path),
                    "raw_depth": normalized.raw_depth,
                    "unique_depth": normalized.unique_depth,
                    "rejected_depth": normalized.rejected_depth,
                    "neff": neff,
                    "neff_per_length": neff / len(normalized.query_sequence),
                }
            )
        except (OSError, ValueError) as error:
            rows.append(
                {
                    "protein_id": protein_id,
                    "status": "failed",
                    "failure_reason": str(error),
                    "source_a3m_path": str(source_path),
                    "normalized_a3m_path": "",
                    "raw_depth": 0,
                    "unique_depth": 0,
                    "rejected_depth": 0,
                    "neff": 0.0,
                    "neff_per_length": 0.0,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = _parser()
    args = parser.parse_args()
    if args.fixture_mode:
        if (args.expected_count is None) == (args.expected_ids is None):
            parser.error(
                "fixture mode requires exactly one of --expected-count or --expected-ids"
            )
        expected_ids = load_expected_ids(args.expected_ids) if args.expected_ids else None
    else:
        if args.expected_count is not None:
            parser.error("--expected-count requires --fixture-mode")
        if args.expected_ids is not None:
            parser.error("--expected-ids requires --fixture-mode")
        expected_ids = load_expected_ids(CANONICAL_TRROSETTA_IDS_PATH)
    config = load_config(args.config)
    raw_root = config.paths.data_root / "raw" / "trrosetta"
    output_root = (args.output_root or config.paths.data_root / "work" / "trrosetta").resolve()
    tables = output_root / "tables"
    fasta = args.fasta or _default_fasta(raw_root)
    pdb_directory = args.pdb_dir or raw_root / "pdb"
    a3m_directory = args.a3m_dir or raw_root / "a3m"

    try:
        if expected_ids is None:
            cohort = load_cohort(fasta, expected_count=args.expected_count)
        else:
            cohort = load_cohort(fasta, expected_ids=expected_ids)
    except CohortValidationError as error:
        atomic_write_tsv(error.cohort, tables / "proteins.tsv")
        raise
    atomic_write_tsv(cohort, tables / "proteins.tsv")
    unexpected_pdb_ids = ()
    if args.pdb_dir is None and not pdb_directory.exists():
        pdb_archive = raw_root / "pdb.tar.bz2"
        if pdb_archive.exists():
            pdb_inventory = extract_pdb_archive(
                pdb_archive,
                cohort["protein_id"].tolist(),
                output_root / "pdb",
            )
            pdb_directory = pdb_inventory.directory
            unexpected_pdb_ids = pdb_inventory.unexpected_ids
    structures = _structure_rows(
        cohort,
        pdb_directory,
        output_root,
        config.thresholds.contact_distance_angstrom,
    )
    if unexpected_pdb_ids:
        extras = [
            {
                "protein_id": protein_id,
                "status": "failed",
                "failure_reason": "unexpected PDB archive member",
                "pdb_path": str((raw_root / "pdb.tar.bz2").resolve()),
                "artifact_path": "",
                "ca_count": 0,
                "missing_ca_count": 0,
            }
            for protein_id in unexpected_pdb_ids
        ]
        structures = pd.concat([structures, pd.DataFrame(extras)], ignore_index=True)
    npz_archive = raw_root / "npz.tar.bz2"
    if args.a3m_dir is None and not a3m_directory.exists() and npz_archive.exists():
        msa_depth = prepare_npz_msa_archive(
            npz_archive,
            dict(zip(cohort["protein_id"], cohort["sequence"])),
            output_root / "msa",
        )
    else:
        msa_depth = _msa_rows(cohort, a3m_directory, output_root)
    atomic_write_tsv(structures, tables / "structures.tsv")
    atomic_write_tsv(msa_depth, tables / "msa_depth.tsv")


if __name__ == "__main__":
    main()
