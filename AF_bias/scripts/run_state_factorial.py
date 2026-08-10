#!/usr/bin/env python3
"""Run matched 2x2x2 interventions on AF2 recycling state inputs.

The installed ColabFold/AlphaFold files are not modified.  This entrypoint
applies a process-local ``RunModel.predict`` patch, recreates the reference
R0/R1/R2 trajectory, and evaluates all F/Z combinations of ``prev_pos``,
``prev_pair``, and ``prev_msa_first_row`` at R1 and R2.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import sys
from pathlib import Path
from typing import Any

import jax
import numpy as np
from absl import logging
from alphafold.common import protein
from alphafold.model import model as af_model
from alphafold.model.tf import data_transforms, protein_features, shape_placeholders

from trace_colabfold import TraceRecorder, sha256


STATE_NAMES = ("prev_pos", "prev_pair", "prev_msa_first_row")


def convert_float16(tree: Any) -> Any:
    if isinstance(tree, dict):
        return {key: convert_float16(value) for key, value in tree.items()}
    return np.asarray(tree, np.float16)


def array_digest(values: np.ndarray) -> str:
    array = np.asarray(values)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode())
    digest.update(json.dumps(list(array.shape)).encode())
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def condition_name(sources: dict[str, str]) -> str:
    return "_".join(
        (
            f"pos_{sources['prev_pos']}",
            f"pair_{sources['prev_pair']}",
            f"msa_{sources['prev_msa_first_row']}",
        )
    )


def all_conditions() -> list[dict[str, str]]:
    conditions = []
    for pos in ("Z", "F"):
        for pair in ("Z", "F"):
            for msa in ("Z", "F"):
                conditions.append({
                    "prev_pos": pos,
                    "prev_pair": pair,
                    "prev_msa_first_row": msa,
                })
    return conditions


def save_condition(
    directory: Path,
    feature_slice: dict[str, np.ndarray],
    result: dict[str, Any],
    next_state: dict[str, np.ndarray],
    input_state: dict[str, np.ndarray],
    sources: dict[str, str],
    recycle: int,
    sub_key: np.ndarray,
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for state_name, values in input_state.items():
        np.save(directory / f"prev_input_{state_name}.npy", np.asarray(values))
    for state_name, values in next_state.items():
        np.save(directory / f"prev_output_{state_name}.npy", np.asarray(values))

    np.save(directory / "predicted_coordinates.npy", result["structure_module"]["final_atom_positions"])
    np.save(directory / "distogram_logits.npy", result["distogram"]["logits"])
    np.save(directory / "distogram_bin_edges.npy", result["distogram"]["bin_edges"])
    np.save(directory / "plddt.npy", result["plddt"])
    if "predicted_aligned_error" in result:
        np.save(directory / "pae.npy", result["predicted_aligned_error"])

    final_atom_mask = result["structure_module"]["final_atom_mask"]
    b_factors = result["plddt"][:, None] * final_atom_mask
    unrelaxed = protein.from_prediction(
        features=feature_slice,
        result=result,
        b_factors=b_factors,
        remove_leading_feature_dimension=True,
    )
    (directory / "unrelaxed.pdb").write_text(protein.to_pdb(unrelaxed))

    metrics = {
        key: float(np.asarray(result[key]))
        for key in ("mean_plddt", "ptm", "ranking_confidence", "tol")
        if key in result
    }
    manifest = {
        "target_recycle": recycle,
        "condition": condition_name(sources),
        "state_sources": sources,
        "sub_key_used_for_pass": np.asarray(sub_key).astype(np.uint32).tolist(),
        "metrics": metrics,
        "state_input_sha256": {
            name: array_digest(values) for name, values in input_state.items()
        },
        "state_output_sha256": {
            name: array_digest(values) for name, values in next_state.items()
        },
        "distogram_logits_sha256": array_digest(result["distogram"]["logits"]),
        "predicted_coordinates_sha256": array_digest(
            result["structure_module"]["final_atom_positions"]
        ),
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def install_factorial_runner(
    output: Path,
    source_a3m: Path,
    reference_trace: Path,
) -> None:
    recorder = TraceRecorder(output / "reference_rerun", source_a3m)
    original_process_features = af_model.RunModel.process_features

    protein_features.FEATURES.setdefault(
        "msa_row_indices",
        (protein_features.tf.int64, [protein_features.NUM_SEQ]),
    )
    if "msa_row_indices" not in data_transforms._MSA_FEATURE_NAMES:  # pylint: disable=protected-access
        data_transforms._MSA_FEATURE_NAMES.append("msa_row_indices")  # pylint: disable=protected-access

    def process_features(self, raw_features, random_seed):  # noqa: ANN001
        if self.multimer_mode:
            raise NotImplementedError("State factorial runner is monomer-only")
        raw_features = dict(raw_features)
        row_count = int(np.asarray(raw_features["msa"]).shape[0])
        raw_features["msa_row_indices"] = np.arange(row_count, dtype=np.int32)
        recorder.register_raw_features(raw_features)
        with self.config.unlocked():
            if "msa_row_indices" not in self.config.data.common.unsupervised_features:
                self.config.data.common.unsupervised_features.append("msa_row_indices")
            self.config.data.eval.feat["msa_row_indices"] = [shape_placeholders.NUM_MSA_SEQ]
            self.config.data.eval.feat["extra_msa_row_indices"] = [shape_placeholders.NUM_EXTRA_SEQ]
        return original_process_features(self, raw_features, random_seed)

    def predict(self, feat, random_seed=0, return_representations=False, callback=None):  # noqa: ANN001
        self.init_params(feat)
        if self.multimer_mode:
            raise NotImplementedError("State factorial runner is monomer-only")
        if self.config.model.num_recycle != 2:
            raise ValueError("The matched R1/R2 factorial requires --num-recycle 2")

        num_ensemble = self.config.data.eval.num_ensemble
        length = feat["aatype"].shape[1]
        zero_state = {
            "prev_pos": np.zeros([length, 37, 3], dtype=np.float16),
            "prev_pair": np.zeros([length, length, 128], dtype=np.float16),
            "prev_msa_first_row": np.zeros([length, 256], dtype=np.float16),
        }

        feature_slices: list[dict[str, np.ndarray]] = []
        model_features: list[dict[str, np.ndarray]] = []
        keys_before_split: list[np.ndarray] = []
        next_keys: list[np.ndarray] = []
        sub_keys: list[np.ndarray] = []
        key = jax.random.PRNGKey(random_seed)
        for recycle in range(3):
            start = recycle * num_ensemble
            end = (recycle + 1) * num_ensemble
            feature_slice = jax.tree_util.tree_map(lambda value: value[start:end], feat)
            feature_slices.append(feature_slice)
            model_features.append({
                name: value
                for name, value in feature_slice.items()
                if name not in {"msa_row_indices", "extra_msa_row_indices"}
            })
            keys_before_split.append(key)
            key, sub_key = jax.random.split(key)
            next_keys.append(key)
            sub_keys.append(sub_key)

        # The causal comparison requires identical processed MSA features and
        # PRNG keys.  These are expected to match the original trace bitwise,
        # even when GPU floating-point outputs from separate processes do not.
        feature_identity: dict[str, Any] = {}
        for recycle in range(3):
            recorded = reference_trace / f"R{recycle}"
            recorded_features = np.load(recorded / "msa_features.npz", allow_pickle=True)
            checks: dict[str, bool] = {}
            for name in recorded_features.files:
                checks[name] = bool(
                    name in feature_slices[recycle]
                    and np.array_equal(recorded_features[name], feature_slices[recycle][name])
                )
                if not checks[name]:
                    raise AssertionError(f"R{recycle} exact feature mismatch: {name}")
            recorded_manifest = json.loads((recorded / "trace_manifest.json").read_text())
            key_exact = (
                recorded_manifest["prng"]["sub_key_used_for_pass"]
                == np.asarray(sub_keys[recycle]).astype(np.uint32).tolist()
            )
            if not key_exact:
                raise AssertionError(f"R{recycle} exact PRNG subkey mismatch")
            feature_identity[f"R{recycle}"] = {
                "all_saved_msa_features_exact": all(checks.values()),
                "feature_checks": checks,
                "sub_key_exact": key_exact,
            }

        # Recreate the original trajectory first.  These endpoints must match
        # the FFF endpoints within this same process before interventions are trusted.
        reference_results: list[dict[str, Any]] = []
        reference_states: list[dict[str, np.ndarray]] = []
        reference_inputs: list[dict[str, np.ndarray]] = []
        prev = {name: values.copy() for name, values in zero_state.items()}
        identity: dict[str, Any] = {}
        for recycle in range(3):
            prev_input = {name: values.copy() for name, values in prev.items()}
            result = convert_float16(
                self.apply(self.params, sub_keys[recycle], {**model_features[recycle], "prev": prev})
            )
            next_state = result.pop("prev")
            reference_results.append(result)
            reference_states.append(next_state)
            reference_inputs.append(prev_input)

            save_condition(
                output / "reference_current" / f"R{recycle}",
                feature_slices[recycle],
                result,
                next_state,
                prev_input,
                {name: "Z" if recycle == 0 else "F" for name in STATE_NAMES},
                recycle,
                sub_keys[recycle],
            )

            recorded = reference_trace / f"R{recycle}"
            checks: dict[str, Any] = {}
            comparisons = {
                "distogram_logits": (
                    result["distogram"]["logits"],
                    np.load(recorded / "distogram_logits.npy"),
                ),
                "predicted_coordinates": (
                    result["structure_module"]["final_atom_positions"],
                    np.load(recorded / "predicted_coordinates.npy"),
                ),
                **{
                    state_name: (
                        next_state[state_name],
                        np.load(recorded / f"prev_output_{state_name}.npy"),
                    )
                    for state_name in STATE_NAMES
                },
            }
            for label, (observed, expected) in comparisons.items():
                difference = np.abs(np.asarray(observed, dtype=np.float32) - np.asarray(expected, dtype=np.float32))
                checks[label] = {
                    "exact": bool(np.array_equal(observed, expected)),
                    "max_abs_difference": float(difference.max(initial=0.0)),
                    "mean_abs_difference": float(difference.mean()),
                }
            identity[f"R{recycle}"] = checks

            prev = next_state
            if return_representations:
                result["representations"] = {
                    "pair": next_state["prev_pair"],
                    "single": next_state["prev_msa_first_row"],
                }
            if callback is not None:
                callback(result, recycle)

        output.mkdir(parents=True, exist_ok=True)
        (output / "feature_identity.json").write_text(
            json.dumps(feature_identity, indent=2) + "\n"
        )
        (output / "reference_identity.json").write_text(json.dumps(identity, indent=2) + "\n")

        for recycle in (1, 2):
            pass_dir = output / f"R{recycle}"
            pass_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                pass_dir / "exact_feature_slice.npz",
                **{name: np.asarray(value) for name, value in feature_slices[recycle].items()},
            )
            feature_manifest = {
                "target_recycle": recycle,
                "feature_shapes": {
                    name: list(np.asarray(value).shape)
                    for name, value in sorted(feature_slices[recycle].items())
                },
                "feature_sha256": {
                    name: array_digest(value)
                    for name, value in sorted(feature_slices[recycle].items())
                },
                "key_before_split": np.asarray(keys_before_split[recycle]).astype(np.uint32).tolist(),
                "next_key": np.asarray(next_keys[recycle]).astype(np.uint32).tolist(),
                "sub_key_used_for_pass": np.asarray(sub_keys[recycle]).astype(np.uint32).tolist(),
                "source_a3m": str(source_a3m),
                "source_a3m_sha256": sha256(source_a3m),
            }
            (pass_dir / "feature_manifest.json").write_text(
                json.dumps(feature_manifest, indent=2) + "\n"
            )

            full_state = reference_inputs[recycle]
            for state_name in STATE_NAMES:
                if not np.array_equal(full_state[state_name], reference_states[recycle - 1][state_name]):
                    raise AssertionError(f"R{recycle} current F state linkage mismatch: {state_name}")

            for sources in all_conditions():
                name = condition_name(sources)
                input_state = {
                    state_name: (
                        full_state[state_name].copy()
                        if sources[state_name] == "F"
                        else np.zeros_like(full_state[state_name])
                    )
                    for state_name in STATE_NAMES
                }
                result = convert_float16(
                    self.apply(
                        self.params,
                        sub_keys[recycle],
                        {**model_features[recycle], "prev": input_state},
                    )
                )
                next_state = result.pop("prev")
                save_condition(
                    pass_dir / name,
                    feature_slices[recycle],
                    result,
                    next_state,
                    input_state,
                    sources,
                    recycle,
                    sub_keys[recycle],
                )

                if name == "pos_F_pair_F_msa_F":
                    if not np.array_equal(
                        result["distogram"]["logits"],
                        reference_results[recycle]["distogram"]["logits"],
                    ):
                        raise AssertionError(f"R{recycle} FFF distogram identity failed")
                    if not np.array_equal(
                        result["structure_module"]["final_atom_positions"],
                        reference_results[recycle]["structure_module"]["final_atom_positions"],
                    ):
                        raise AssertionError(f"R{recycle} FFF coordinate identity failed")

        manifest = {
            "model": "alphafold2_ptm_model_2",
            "seed": random_seed,
            "target_recycles": [1, 2],
            "conditions_per_recycle": 8,
            "templates": False,
            "dropout": False,
            "state_names": list(STATE_NAMES),
            "F": "recorded full-trajectory state entering the target recycle",
            "Z": "canonical all-zero initial state with the exact F tensor shape and dtype",
            "matched_inputs": "exact processed feature slice and exact recycle PRNG subkey",
            "reference_trace": str(reference_trace),
            "feature_identity": "all saved MSA features and PRNG subkeys matched the original trace exactly",
            "output_identity": "FFF was required to match the current-process full trajectory exactly; cross-process differences are recorded separately",
        }
        (output / "factorial_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        logging.info("Saved state-factorial interventions to %s", output)
        return reference_results[-1], 2

    af_model.RunModel.process_features = process_features
    af_model.RunModel.predict = predict


def main() -> None:
    command = shlex.join(sys.argv)
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--factorial-output", type=Path, required=True)
    parser.add_argument("--source-a3m", type=Path, required=True)
    parser.add_argument("--reference-trace", type=Path, required=True)
    known, remaining = parser.parse_known_args()
    output = known.factorial_output.expanduser().absolute()
    output.mkdir(parents=True, exist_ok=True)
    (output / "command.txt").write_text(command + "\n")
    install_factorial_runner(
        output,
        known.source_a3m.expanduser().resolve(),
        known.reference_trace.expanduser().absolute(),
    )
    sys.argv = [sys.argv[0], *remaining]
    from colabfold.batch import main as colabfold_main

    colabfold_main()


if __name__ == "__main__":
    main()
