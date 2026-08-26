#!/usr/bin/env python3
"""Build UniRef MMseqs databases and compute resumable similarity metrics."""

import argparse
from pathlib import Path
from typing import Optional

import pandas as pd

from esmfold_experiment.config import load_config
from esmfold_experiment.io import require_free_space
from esmfold_experiment.mmseqs import (
    SimilarityThresholds,
    publish_proxy_ood_summary,
    run_uniref_database,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--proteins", required=True, type=Path)
    parser.add_argument("--uniref50-fasta", type=Path)
    parser.add_argument("--uniref90-fasta", type=Path)
    parser.add_argument("--database", required=True, choices=("uniref50", "uniref90"))
    parser.add_argument("--mmseqs", type=Path)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--keep-temp", action="store_true")
    return parser


def _default_fasta(raw_root: Path, database: str) -> Path:
    uncompressed = raw_root / f"{database}.fasta"
    compressed = raw_root / f"{database}.fasta.gz"
    return uncompressed if uncompressed.exists() else compressed


def main(argv: Optional[list[str]] = None) -> None:
    args = _parser().parse_args(argv)
    config = load_config(args.config)
    executable = (args.mmseqs or config.mmseqs.binary).expanduser().resolve()
    if not executable.is_file():
        raise FileNotFoundError(f"configured MMseqs binary does not exist: {executable}")
    proteins = pd.read_csv(args.proteins, sep="\t", dtype={"protein_id": str, "sequence": str})
    if not {"protein_id", "sequence"}.issubset(proteins.columns):
        raise ValueError("proteins TSV must contain protein_id and sequence columns")

    work_root = config.paths.data_root / "work"
    require_free_space(work_root, config.runtime.minimum_free_gib)
    raw_root = config.paths.data_root / "raw" / "uniref"
    thresholds = SimilarityThresholds(
        identity=config.thresholds.identity,
        primary_coverage=config.thresholds.query_coverage,
        evalue=config.thresholds.e_value,
    )
    source_override = (
        args.uniref50_fasta if args.database == "uniref50"
        else args.uniref90_fasta
    )
    results = run_uniref_database(
        executable=executable,
        database=args.database,
        cohort=proteins,
        source_fasta=source_override or _default_fasta(raw_root, args.database),
        work_root=work_root,
        manifests_root=config.paths.manifests_root,
        thresholds=thresholds,
        batch_size=(args.batch_size if args.batch_size is not None else config.mmseqs.batch_size),
        threads=(args.threads if args.threads is not None else config.mmseqs.threads),
        resume=args.resume,
        reclaim_temp=config.mmseqs.reclaim_temp and not args.keep_temp,
    )
    if args.database == "uniref90":
        output = args.output or config.paths.results_root / "final" / "mmseqs_similarity.tsv"
        publish_proxy_ood_summary(
            work_root / "mmseqs" / "uniref50" / "summary.tsv",
            work_root / "mmseqs" / "uniref90" / "summary.tsv",
            thresholds.identity,
            output,
        )
    completed = sum(not result.skipped for result in results)
    skipped = sum(result.skipped for result in results)
    print(f"{args.database}: {completed} completed, {skipped} resumed")


if __name__ == "__main__":
    main()
