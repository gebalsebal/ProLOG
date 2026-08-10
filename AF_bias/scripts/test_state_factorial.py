#!/usr/bin/env python3
"""Integrity checks for matched AF2 recycling-state factorial runs."""

from __future__ import annotations

import json

import numpy as np

from paths import RESULTS_ROOT


STATE_NAMES = ("prev_pos", "prev_pair", "prev_msa_first_row")


def main() -> None:
    root = RESULTS_ROOT / "state_factorial"
    manifest = json.loads((root / "factorial_manifest.json").read_text())
    assert manifest["conditions_per_recycle"] == 8
    feature_identity = json.loads((root / "feature_identity.json").read_text())
    assert all(
        pass_checks["all_saved_msa_features_exact"] and pass_checks["sub_key_exact"]
        for pass_checks in feature_identity.values()
    )

    trace = RESULTS_ROOT / "recycle_trace"
    for recycle in (1, 2):
        pass_dir = root / f"R{recycle}"
        condition_dirs = sorted(path.parent for path in pass_dir.glob("*/manifest.json"))
        assert len(condition_dirs) == 8

        exact_features = np.load(pass_dir / "exact_feature_slice.npz", allow_pickle=True)
        trace_features = np.load(trace / f"R{recycle}/msa_features.npz", allow_pickle=True)
        for name in trace_features.files:
            assert name in exact_features.files
            assert np.array_equal(exact_features[name], trace_features[name]), name

        trace_manifest = json.loads((trace / f"R{recycle}/trace_manifest.json").read_text())
        feature_manifest = json.loads((pass_dir / "feature_manifest.json").read_text())
        assert feature_manifest["sub_key_used_for_pass"] == trace_manifest["prng"]["sub_key_used_for_pass"]

        current_full = {
            name: np.load(root / f"reference_current/R{recycle}/prev_input_{name}.npy")
            for name in STATE_NAMES
        }
        observed_codes = set()
        for directory in condition_dirs:
            condition = json.loads((directory / "manifest.json").read_text())
            sources = condition["state_sources"]
            code = "".join(sources[name] for name in STATE_NAMES)
            observed_codes.add(code)
            for name in STATE_NAMES:
                observed = np.load(directory / f"prev_input_{name}.npy")
                expected = current_full[name] if sources[name] == "F" else np.zeros_like(current_full[name])
                assert np.array_equal(observed, expected), (recycle, code, name)
            assert (directory / "unrelaxed.pdb").stat().st_size > 0
            assert np.load(directory / "distogram_logits.npy").shape[:2] == (162, 162)
            assert np.load(directory / "predicted_coordinates.npy").shape[:2] == (162, 37)

        assert observed_codes == {
            "ZZZ", "FZZ", "ZFZ", "ZZF", "FFZ", "FZF", "ZFF", "FFF"
        }
        fff = pass_dir / "pos_F_pair_F_msa_F"
        assert np.array_equal(
            np.load(fff / "distogram_logits.npy"),
            np.load(root / f"reference_current/R{recycle}/distogram_logits.npy"),
        )
        assert np.array_equal(
            np.load(fff / "predicted_coordinates.npy"),
            np.load(root / f"reference_current/R{recycle}/predicted_coordinates.npy"),
        )
        print(f"R{recycle}: exact features/key, 8 state conditions, and FFF identity verified")


if __name__ == "__main__":
    main()
