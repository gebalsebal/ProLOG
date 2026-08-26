#!/usr/bin/env python3
"""Run resumable ESM-2 contact and masked pseudo-perplexity metrics."""

import argparse
import gc
import hashlib
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from esmfold_experiment.config import load_config
from esmfold_experiment.esm2 import (
    Esm2Provenance,
    Esm2RunSettings,
    LoadedEsm2,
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
    parser.add_argument("--fixture-mode", action="store_true")
    parser.add_argument(
        "--backend", choices=("released", "deterministic-fixture"), default="released"
    )
    parser.add_argument("--position-batch-size", type=int)
    parser.add_argument("--minimum-position-batch-size", type=int)
    parser.add_argument("--ppl-oom-retry-limit", type=int)
    parser.add_argument("--resume", action="store_true")
    return parser


class _FixtureAlphabet:
    cls_idx = 0
    padding_idx = 1
    eos_idx = 2
    mask_idx = 3

    def get_batch_converter(self):
        def convert(records):
            labels = [record[0] for record in records]
            sequences = [record[1] for record in records]
            encoded = [
                [self.cls_idx, *range(4, 4 + len(sequence)), self.eos_idx]
                for sequence in sequences
            ]
            return labels, sequences, np.asarray(encoded, dtype=np.int64)

        return convert


class _FixtureModel:
    cls_idx = _FixtureAlphabet.cls_idx
    padding_idx = _FixtureAlphabet.padding_idx
    eos_idx = _FixtureAlphabet.eos_idx
    mask_idx = _FixtureAlphabet.mask_idx
    max_positions = 1024

    def eval(self):
        return self

    def predict_contacts(self, tokens):
        length = tokens.shape[1] - 2
        return np.zeros((1, length, length), dtype=np.float64)

    def __call__(self, tokens):
        batch_size, token_count = tokens.shape
        logits = np.zeros((batch_size, token_count, 64), dtype=np.float64)
        for row in range(batch_size):
            position = int(np.flatnonzero(tokens[row] == _FixtureAlphabet.mask_idx)[0])
            logits[row, position, position + 3] = 2.0
        return {"logits": logits}


def _fixture_backend(model_name: str) -> tuple[LoadedEsm2, Esm2Provenance]:
    digest = hashlib.sha256(
        f"deterministic-fixture:{model_name}".encode()
    ).hexdigest()
    return (
        LoadedEsm2(model=_FixtureModel(), alphabet=_FixtureAlphabet(), device="cpu"),
        Esm2Provenance(
            fair_esm_version="deterministic-fixture",
            torch_version="none",
            cuda_version="",
            checkpoint_url="fixture://deterministic",
            checkpoint_sha256=digest,
            contact_head_sha256=digest,
            code_version=digest,
        ),
    )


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
    if args.backend == "deterministic-fixture" and not args.fixture_mode:
        _parser().error("--backend deterministic-fixture requires --fixture-mode")
    if args.fixture_mode and args.backend != "deterministic-fixture":
        _parser().error("--fixture-mode requires --backend deterministic-fixture")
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
        if args.backend == "deterministic-fixture":
            loaded, provenance = _fixture_backend(model_name)
        else:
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
