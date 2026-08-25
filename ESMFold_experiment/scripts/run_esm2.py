#!/usr/bin/env python3
"""Run resumable ESM-2 contact and masked pseudo-perplexity metrics."""

import argparse
import gc
from pathlib import Path
from typing import Optional

import pandas as pd

from esmfold_experiment.config import load_config
from esmfold_experiment.esm2 import (
    Esm2RunSettings,
    compact_esm2_records,
    configure_determinism,
    load_released_esm2,
    loaded_provenance,
    resolve_model_name,
    run_esm2_records,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--proteins", required=True, type=Path)
    parser.add_argument("--structures", required=True, type=Path)
    parser.add_argument("--model", action="append", dest="models")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--position-batch-size", type=int)
    parser.add_argument("--minimum-position-batch-size", type=int)
    parser.add_argument("--ppl-oom-retry-limit", type=int)
    parser.add_argument("--resume", action="store_true")
    return parser


def _require_cuda(device: str) -> None:
    if not device.startswith("cuda"):
        return
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but torch.cuda.is_available() is false")
    probe = torch.arange(8, device=device, dtype=torch.float32).square().sum()
    if probe.item() != 140.0:
        raise RuntimeError("CUDA tensor-operation probe returned an unexpected value")


def main(argv: Optional[list[str]] = None) -> None:
    args = _parser().parse_args(argv)
    config = load_config(args.config)
    proteins = pd.read_csv(
        args.proteins, sep="\t", dtype={"protein_id": str, "sequence": str}
    )
    structures = pd.read_csv(
        args.structures, sep="\t", dtype={"protein_id": str, "artifact_path": str}
    ).fillna({"artifact_path": ""})
    models = tuple(resolve_model_name(name) for name in (args.models or config.esm2.models))
    settings = Esm2RunSettings(
        position_batch_size=(
            args.position_batch_size
            if args.position_batch_size is not None
            else config.esm2.position_batch_size
        ),
        minimum_position_batch_size=(
            args.minimum_position_batch_size
            if args.minimum_position_batch_size is not None
            else config.esm2.minimum_position_batch_size
        ),
        ppl_oom_retry_limit=(
            args.ppl_oom_retry_limit
            if args.ppl_oom_retry_limit is not None
            else config.esm2.ppl_oom_retry_limit
        ),
        contact_distance_angstrom=config.thresholds.contact_distance_angstrom,
        long_range_separation=config.thresholds.long_range_separation,
        seed=config.esm2.seed,
    )
    output = args.output or config.paths.results_root / "generated" / "esm2_metrics.jsonl"
    configure_determinism(settings.seed)
    _require_cuda(args.device)

    for model_name in models:
        loaded = load_released_esm2(
            model_name, device=args.device, cache_root=config.esm2.model_cache
        )
        provenance = loaded_provenance(model_name, config.esm2.model_cache)
        rows = run_esm2_records(
            proteins=proteins,
            structures=structures,
            model_name=model_name,
            loaded=loaded,
            output_path=output,
            settings=settings,
            provenance=provenance,
            resume=args.resume,
            compact=False,
        )
        print(f"{model_name}: {len(rows)} current rows; output={output}")
        del loaded
        gc.collect()
        if args.device.startswith("cuda"):
            import torch

            torch.cuda.empty_cache()

    compact_esm2_records(output)


if __name__ == "__main__":
    main()
