#!/usr/bin/env python3
"""Merge experiment outputs and publish deterministic statistics and plots."""

import argparse
import json
from pathlib import Path
from typing import Optional

import pandas as pd

from esmfold_experiment.analysis import EXPECTED_ESM2_MODELS, run_analysis


class _ModelAction(argparse.Action):
    def __call__(self, parser, namespace, value, option_string=None):
        selected = getattr(namespace, self.dest, None)
        if selected is self.default:
            selected = []
        else:
            selected = list(selected or [])
        selected.append(value)
        setattr(namespace, self.dest, selected)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--proteins", required=True, type=Path)
    parser.add_argument("--structures", required=True, type=Path)
    parser.add_argument("--msa-depth", required=True, type=Path)
    parser.add_argument("--mmseqs-summary", required=True, type=Path)
    parser.add_argument("--esm2-results", required=True, type=Path)
    parser.add_argument("--dca-results", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--model", action=_ModelAction, dest="models",
        default=list(EXPECTED_ESM2_MODELS),
    )
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--minimum-stratum-size", type=int, default=20)
    return parser


def _jsonl(path: Path) -> pd.DataFrame:
    records = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return pd.DataFrame(records)


def main(argv: Optional[list[str]] = None) -> None:
    args = _parser().parse_args(argv)
    outcome = run_analysis(
        proteins=pd.read_csv(
            args.proteins, sep="\t", dtype={"protein_id": str}
        ),
        structures=pd.read_csv(
            args.structures, sep="\t", dtype={"protein_id": str}
        ),
        msa=pd.read_csv(
            args.msa_depth, sep="\t", dtype={"protein_id": str}
        ),
        mmseqs=pd.read_csv(
            args.mmseqs_summary, sep="\t",
            dtype={"query": str, "protein_id": str},
        ),
        esm2=_jsonl(args.esm2_results),
        dca=_jsonl(args.dca_results),
        output_directory=args.output_dir,
        expected_models=args.models,
        bootstrap_replicates=args.bootstrap_replicates,
        seed=args.seed,
        minimum_stratum_size=args.minimum_stratum_size,
    )
    print(json.dumps({
        "status": "ok", "output_dir": str(args.output_dir),
        **outcome["rows"],
    }, sort_keys=True))


if __name__ == "__main__":
    main()
