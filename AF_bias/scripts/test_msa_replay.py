#!/usr/bin/env python3
"""Verify replay used every saved MSA row exactly once and in saved order."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    for recycle in range(3):
        source_dir = ROOT / f"results/recycle_trace/R{recycle}"
        replay_trace = ROOT / f"results/msa_replay/MSA_R{recycle}.0/input_trace/R0"
        source_a3m = source_dir / "selected_msa.a3m"
        replay_a3m = replay_trace / "selected_msa.a3m"
        source_numeric = np.load(source_dir / "selected_msa_numeric.npy")
        replay_numeric = np.load(replay_trace / "selected_msa_numeric.npy")
        replay_indices = np.load(replay_trace / "selected_msa_row_indices.npy")
        manifest = json.loads((replay_trace / "trace_manifest.json").read_text())
        assert sha256(source_a3m) == sha256(replay_a3m)
        assert np.array_equal(source_numeric, replay_numeric)
        assert np.array_equal(replay_indices, np.arange(len(replay_indices)))
        assert manifest["preserve_msa_order"] is True
        assert manifest["selected_rows"] == 512
        print(
            f"MSA_R{recycle}.0: SHA256={sha256(source_a3m)}, "
            "512/512 rows retained in exact numeric and A3M order"
        )


if __name__ == "__main__":
    main()
