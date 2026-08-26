#!/usr/bin/env python3
"""Run the complete ESMFold identity-perplexity experiment pipeline."""

import argparse
from pathlib import Path
from typing import Optional

from esmfold_experiment.pipeline import STAGE_NAMES, run_pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "experiment1.yaml"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--from-stage", choices=STAGE_NAMES)
    parser.add_argument("--to-stage", choices=STAGE_NAMES)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = _parser().parse_args(argv)
    return run_pipeline(
        args.config,
        project_root=PROJECT_ROOT,
        from_stage=args.from_stage,
        to_stage=args.to_stage,
        resume=args.resume,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    raise SystemExit(main())
