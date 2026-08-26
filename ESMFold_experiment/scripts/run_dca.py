#!/usr/bin/env python3
"""Run resumable pydca mfDCA evolutionary-signal and baseline metrics."""

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from esmfold_experiment.dca import (
    DcaRunSettings,
    _run_dca_record_for_test,
    PydcaMfDcaAdapter,
    compact_dca_records,
    run_dca_record,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--msa-depth", required=True, type=Path)
    parser.add_argument("--structures", type=Path)
    parser.add_argument("--work-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--attestation",
        type=Path,
        default=Path(sys.prefix) / "dca-runtime-attestation.json",
    )
    parser.add_argument("--bootstrap-replicates", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--fixture-mode", action="store_true")
    parser.add_argument(
        "--backend", choices=("pydca", "deterministic-fixture"), default="pydca"
    )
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
    if args.backend == "deterministic-fixture" and not args.fixture_mode:
        _parser().error("--backend deterministic-fixture requires --fixture-mode")
    if args.fixture_mode and args.backend != "deterministic-fixture":
        _parser().error("--fixture-mode requires --backend deterministic-fixture")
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
    adapter = None
    if args.backend == "pydca":
        adapter = PydcaMfDcaAdapter(
            work_root=args.work_root,
            attestation_path=args.attestation,
            pseudocount=settings.pseudocount,
            sequence_identity=settings.sequence_identity,
        )
    code_version = _code_version()
    ordered = msa_depth.sort_values("protein_id")
    ordered_ids = ordered["protein_id"].astype(str).tolist()
    for row in ordered.itertuples(index=False):
        common = dict(
            protein_id=str(row.protein_id),
            normalized_msa_path=Path(row.normalized_a3m_path),
            neff=float(row.neff),
            structure_truth_path=truth_paths.get(str(row.protein_id)),
            output_path=args.output,
            settings=settings,
            code_version=code_version,
            resume=args.resume,
            compact=False,
        )
        if args.backend == "deterministic-fixture":
            result = _run_dca_record_for_test(
                **common,
                score_function=lambda msa, run_name: np.zeros(
                    (msa.shape[1], msa.shape[1]), dtype=np.float64
                ),
                alignment_path_function=lambda protein_id: args.work_root / f"{protein_id}.a3m",
            )
        else:
            result = run_dca_record(**common, adapter=adapter)
        print(f"{row.protein_id}: {result['evolutionary_signal']['status']}")
    compact_dca_records(args.output, ordered_ids)


if __name__ == "__main__":
    main()
