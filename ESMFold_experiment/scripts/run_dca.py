#!/usr/bin/env python3
"""Run resumable pydca mfDCA evolutionary-signal and baseline metrics."""

import argparse
import subprocess
from pathlib import Path
from typing import Optional

import pandas as pd

from esmfold_experiment.dca import (
    DcaBackendProvenance,
    DcaRunSettings,
    PYDCA_UPSTREAM_COMMIT,
    PydcaMfDcaAdapter,
    run_dca_record,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--msa-depth", required=True, type=Path)
    parser.add_argument("--structures", type=Path)
    parser.add_argument("--work-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--bootstrap-replicates", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    return parser


def _code_version() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def main(argv: Optional[list[str]] = None) -> None:
    args = _parser().parse_args(argv)
    msa_depth = pd.read_csv(
        args.msa_depth,
        sep="\t",
        dtype={"protein_id": str, "normalized_a3m_path": str},
    )
    required = {"protein_id", "neff", "normalized_a3m_path"}
    if not required.issubset(msa_depth.columns):
        raise ValueError(f"msa-depth table must contain columns: {sorted(required)}")
    if msa_depth["protein_id"].duplicated().any():
        raise ValueError("msa-depth table must contain one row per protein_id")

    truth_paths = {}
    if args.structures is not None:
        structures = pd.read_csv(
            args.structures,
            sep="\t",
            dtype={"protein_id": str, "artifact_path": str},
        ).fillna({"artifact_path": ""})
        if structures["protein_id"].duplicated().any():
            raise ValueError("structures table must contain one row per protein_id")
        truth_paths = {
            str(row.protein_id): Path(row.artifact_path)
            for row in structures.itertuples(index=False)
            if str(row.artifact_path)
        }

    settings = DcaRunSettings(
        bootstrap_replicates=args.bootstrap_replicates,
        seed=args.seed,
    )
    backend_version = PYDCA_UPSTREAM_COMMIT
    adapter = PydcaMfDcaAdapter(
        work_root=args.work_root,
        version=backend_version,
        pseudocount=settings.pseudocount,
        sequence_identity=settings.sequence_identity,
    )
    provenance = DcaBackendProvenance(
        backend=adapter.backend,
        version=backend_version,
        code_version=_code_version(),
    )
    for row in msa_depth.sort_values("protein_id").itertuples(index=False):
        result = run_dca_record(
            protein_id=str(row.protein_id),
            normalized_msa_path=Path(row.normalized_a3m_path),
            neff=float(row.neff),
            structure_truth_path=truth_paths.get(str(row.protein_id)),
            output_path=args.output,
            adapter=adapter,
            settings=settings,
            provenance=provenance,
            resume=args.resume,
        )
        print(f"{row.protein_id}: {result['evolutionary_signal']['status']}")


if __name__ == "__main__":
    main()
