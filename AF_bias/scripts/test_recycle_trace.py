#!/usr/bin/env python3
"""Integrity checks for recycle-trace row identity, order, and feature shapes."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from alphafold.common import residue_constants
from paths import PROJECT_ROOT as ROOT, RESULTS_ROOT

HHBLITS_ID_TO_AA = "ACDEFGHIKLMNPQRSTVWYX-"
MODEL_ID_TO_AA = "".join(residue_constants.restypes_with_x_and_gap)


TRACE = RESULTS_ROOT / "recycle_trace"
QUERY = "".join(
    line.strip()
    for line in (ROOT / "inputs/ecoli_RfaH_full_length.fasta").read_text().splitlines()
    if not line.startswith(">")
)


def read_a3m(path: Path) -> list[str]:
    sequences: list[str] = []
    current: list[str] | None = None
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            if current is not None:
                sequences.append("".join(current))
            current = []
        elif current is not None and line.strip():
            current.append(line.strip())
    if current is not None:
        sequences.append("".join(current))
    return sequences


def aligned(sequence: str) -> str:
    return "".join(character for character in sequence if not character.islower())


def model_aligned(sequence: str) -> str:
    return aligned(sequence).translate(str.maketrans({"B": "D", "Z": "E", "U": "C", "J": "X", "O": "X"}))


def decode(row: np.ndarray) -> str:
    return "".join(MODEL_ID_TO_AA[int(value)] for value in row)


def main() -> None:
    for recycle in range(3):
        directory = TRACE / f"R{recycle}"
        manifest = json.loads((directory / "trace_manifest.json").read_text())
        indices = np.load(directory / "selected_msa_row_indices.npy")
        numeric = np.load(directory / "selected_msa_numeric.npy")
        sequences = read_a3m(directory / "selected_msa.a3m")
        features = np.load(directory / "msa_features.npz")
        assert len(indices) == len(numeric) == len(sequences) == manifest["selected_rows"]
        assert indices[0] == 0
        assert len(set(map(int, indices))) == len(indices)
        assert aligned(sequences[0]) == QUERY
        assert [decode(row) for row in numeric] == [model_aligned(sequence) for sequence in sequences]
        assert tuple(features["true_msa"].shape) == tuple(manifest["feature_shapes"]["true_msa"])
        assert tuple(features["msa_feat"].shape) == tuple(manifest["feature_shapes"]["msa_feat"])
        assert features["true_msa"].shape[0] == 1
        assert features["true_msa"].shape[1] == 512
        assert features["true_msa"].shape[2] >= len(QUERY)
        assert np.load(directory / "predicted_coordinates.npy").shape[:2] == (len(QUERY), 37)
        assert np.load(directory / "distogram_logits.npy").shape[:2] == (len(QUERY), len(QUERY))
        print(f"R{recycle}: rows={len(indices)}, query/order/features OK")

    for recycle in range(2):
        current = TRACE / f"R{recycle}"
        following = TRACE / f"R{recycle + 1}"
        for state_name in ("prev_pos", "prev_pair", "prev_msa_first_row"):
            output = np.load(current / f"prev_output_{state_name}.npy")
            next_input = np.load(following / f"prev_input_{state_name}.npy")
            assert np.array_equal(output, next_input)
        print(f"R{recycle}->R{recycle + 1}: all recycling state tensors exactly linked")


if __name__ == "__main__":
    main()
