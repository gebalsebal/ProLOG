#!/usr/bin/env python3
"""Execute fixed-shape dual R2 group Δz interventions in one process."""

from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import sys
import time
from pathlib import Path
from typing import Any

import jax
import numpy as np
from absl import logging
from alphafold.common import protein
from alphafold.model import model as af_model
from alphafold.model.tf import data_transforms, protein_features, shape_placeholders

from cache_pair_activations import STATE_NAMES, array_digest, load_input_state, tree_to_host
from mi_group_dual_runner import (
    build_dual_inputs,
    build_schedule,
    build_spatial_mask,
    install_dual_runtime,
    should_emit_callback,
)


ALPHA_CONDITION = "pos_Z_pair_F_msa_Z"
BETA_CONDITION = "pos_Z_pair_Z_msa_Z"


def combined_digest(items: dict[str, str]) -> str:
    return hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()


def process_manifest_name(specs: list[dict[str, Any]]) -> str:
    """Return a stable, invocation-specific manifest filename."""
    first = str(specs[0]["run_id"])
    last = str(specs[-1]["run_id"])
    return f"process_{first}__{last}.json"


def save_endpoint(
    directory: Path,
    feature_slice: dict[str, np.ndarray],
    result: dict[str, Any],
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    np.save(directory / "distogram_logits.npy", np.asarray(result["distogram"]["logits"], np.float16))
    np.save(directory / "distogram_bin_edges.npy", np.asarray(result["distogram"]["bin_edges"]))
    np.save(
        directory / "predicted_coordinates.npy",
        np.asarray(result["structure_module"]["final_atom_positions"], np.float16),
    )
    np.save(directory / "plddt.npy", np.asarray(result["plddt"], np.float16))
    if "predicted_aligned_error" in result:
        np.save(directory / "pae.npy", np.asarray(result["predicted_aligned_error"], np.float16))
    final_mask = result["structure_module"]["final_atom_mask"]
    unrelaxed = protein.from_prediction(
        features=feature_slice,
        result=result,
        b_factors=result["plddt"][:, None] * final_mask,
        remove_leading_feature_dimension=True,
    )
    (directory / "unrelaxed.pdb").write_text(protein.to_pdb(unrelaxed))


def validate_specs(specs: list[dict[str, Any]]) -> None:
    run_ids = [str(spec["run_id"]) for spec in specs]
    if len(run_ids) != len(set(run_ids)):
        raise ValueError("run_id values must be unique")
    for spec in specs:
        required = {
            "run_id", "output_subdir", "block_start", "block_end",
            "module_family", "lambda", "spatial_mask", "donor_source",
            "intervention_type",
        }
        missing = required - set(spec)
        if missing:
            raise ValueError(f"{spec.get('run_id', '<unknown>')} missing keys: {sorted(missing)}")


def install_group_runner(
    *,
    output_root: Path,
    factorial_root: Path,
    specs: list[dict[str, Any]],
) -> None:
    original_process_features = af_model.RunModel.process_features
    exact_feature_path = factorial_root / "R2/exact_feature_slice.npz"
    exact_manifest = json.loads((factorial_root / "R2/feature_manifest.json").read_text())

    protein_features.FEATURES.setdefault(
        "msa_row_indices",
        (protein_features.tf.int64, [protein_features.NUM_SEQ]),
    )
    if "msa_row_indices" not in data_transforms._MSA_FEATURE_NAMES:  # pylint: disable=protected-access
        data_transforms._MSA_FEATURE_NAMES.append("msa_row_indices")  # pylint: disable=protected-access

    def process_features(self, raw_features, random_seed):  # noqa: ANN001
        raw_features = dict(raw_features)
        raw_features["msa_row_indices"] = np.arange(
            int(np.asarray(raw_features["msa"]).shape[0]),
            dtype=np.int32,
        )
        with self.config.unlocked():
            if "msa_row_indices" not in self.config.data.common.unsupervised_features:
                self.config.data.common.unsupervised_features.append("msa_row_indices")
            self.config.data.eval.feat["msa_row_indices"] = [shape_placeholders.NUM_MSA_SEQ]
            self.config.data.eval.feat["extra_msa_row_indices"] = [
                shape_placeholders.NUM_EXTRA_SEQ
            ]
        return original_process_features(self, raw_features, random_seed)

    def predict(self, feat, random_seed=0, return_representations=False, callback=None):  # noqa: ANN001
        del return_representations
        self.init_params(feat)
        if self.multimer_mode or self.config.data.eval.num_ensemble != 1:
            raise ValueError("dual runner requires monomer num_ensemble=1")
        if self.config.model.num_recycle != 2:
            raise ValueError("dual R2 runner requires --num-recycle 2")

        feature_slice = jax.tree_util.tree_map(lambda value: value[2:3], feat)
        exact = np.load(exact_feature_path, allow_pickle=True)
        feature_hashes: dict[str, str] = {}
        for name in exact.files:
            if name not in feature_slice or not np.array_equal(exact[name], feature_slice[name]):
                raise AssertionError(f"R2 exact feature mismatch: {name}")
            feature_hashes[name] = array_digest(np.asarray(feature_slice[name]))
        feature_hash = combined_digest(feature_hashes)

        key = jax.random.PRNGKey(random_seed)
        sub_key = None
        for _ in range(3):
            key, sub_key = jax.random.split(key)
        assert sub_key is not None
        observed_key = np.asarray(sub_key).astype(np.uint32).tolist()
        if observed_key != exact_manifest["sub_key_used_for_pass"]:
            raise AssertionError("R2 exact PRNG subkey mismatch")
        key_hash = array_digest(np.asarray(sub_key, np.uint32))

        alpha_dir = factorial_root / "R2" / ALPHA_CONDITION
        beta_dir = factorial_root / "R2" / BETA_CONDITION
        alpha_prev = load_input_state(alpha_dir)
        beta_prev = load_input_state(beta_dir)
        alpha_state_hashes = {name: array_digest(values) for name, values in alpha_prev.items()}
        beta_state_hashes = {name: array_digest(values) for name, values in beta_prev.items()}
        alpha_state_hash = combined_digest(alpha_state_hashes)
        beta_state_hash = combined_digest(beta_state_hashes)
        length = int(alpha_prev["prev_pair"].shape[0])
        model_features = {
            name: value
            for name, value in feature_slice.items()
            if name not in {"msa_row_indices", "extra_msa_row_indices"}
        }

        baseline_beta = None
        baseline_alpha = None
        run_manifests = []
        last_alpha = None
        process_start = time.perf_counter()
        for run_index, spec in enumerate(specs):
            directory = output_root / str(spec["output_subdir"])
            if (directory / "manifest.json").exists():
                raise FileExistsError(f"refusing to overwrite completed run: {directory}")
            schedule = build_schedule(
                block_start=int(spec["block_start"]),
                block_end=int(spec["block_end"]),
                module_family=spec["module_family"],
                value=float(spec["lambda"]),
            )
            spatial_mask = build_spatial_mask(length, str(spec["spatial_mask"]))
            dual_inputs = build_dual_inputs(
                alpha_prev=alpha_prev,
                beta_prev=beta_prev,
                coefficients=schedule,
                spatial_mask=spatial_mask,
                donor_source=str(spec["donor_source"]),
                random_seed=int(spec.get("random_seed", 0)),
            )
            start = time.perf_counter()
            dual = tree_to_host(
                self.apply(
                    self.params,
                    sub_key,
                    {**model_features, **dual_inputs},
                )
            )
            runtime = time.perf_counter() - start
            direction_l2 = np.asarray(dual.pop("direction_l2"), np.float32)
            alpha = dual["alpha"]
            beta = dual["beta"]
            alpha.pop("prev", None)
            beta.pop("prev", None)
            save_endpoint(directory / "alpha", feature_slice, alpha)
            save_endpoint(directory / "beta", feature_slice, beta)

            current_beta = {
                "distogram": np.asarray(beta["distogram"]["logits"]),
                "coordinates": np.asarray(beta["structure_module"]["final_atom_positions"]),
            }
            current_alpha = {
                "distogram": np.asarray(alpha["distogram"]["logits"]),
                "coordinates": np.asarray(alpha["structure_module"]["final_atom_positions"]),
            }
            if baseline_beta is None:
                baseline_beta = current_beta
                baseline_alpha = current_alpha
                beta_invariant = True
                alpha_identity_exact = None
            else:
                beta_invariant = all(
                    np.array_equal(current_beta[name], baseline_beta[name])
                    for name in current_beta
                )
                if not beta_invariant:
                    raise AssertionError(f"β endpoint changed in run {spec['run_id']}")
                alpha_identity_exact = None
                if spec["donor_source"] == "alpha_identity":
                    assert baseline_alpha is not None
                    alpha_identity_exact = all(
                        np.array_equal(current_alpha[name], baseline_alpha[name])
                        for name in current_alpha
                    )
                    if not alpha_identity_exact:
                        raise AssertionError("α→α identity intervention changed endpoint")

            manifest = {
                **spec,
                "model": "alphafold2_ptm_model_2",
                "seed": random_seed,
                "recycle_index": 2,
                "recipient": "R2-ZFZ",
                "donor": "R2-ZZZ",
                "random_seed": spec.get("random_seed"),
                "schedule_shape": list(schedule.shape),
                "schedule_nonzero_count": int(np.count_nonzero(schedule)),
                "schedule_sha256": array_digest(schedule),
                "spatial_mask_symmetric": bool(
                    np.array_equal(spatial_mask[..., 0], spatial_mask[..., 0].T)
                ),
                "pair_values_symmetrized": False,
                "runtime_seconds": runtime,
                "first_call_in_process": run_index == 0,
                "feature_hash": feature_hash,
                "key_hash": key_hash,
                "alpha_state_hash": alpha_state_hash,
                "beta_state_hash": beta_state_hash,
                "alpha_state_component_hashes": alpha_state_hashes,
                "beta_state_component_hashes": beta_state_hashes,
                "beta_endpoint_invariant": beta_invariant,
                "alpha_identity_exact": alpha_identity_exact,
                "alpha_mean_plddt": float(np.asarray(alpha["mean_plddt"])),
                "beta_mean_plddt": float(np.asarray(beta["mean_plddt"])),
                "alpha_ptm": float(np.asarray(alpha["ptm"])),
                "beta_ptm": float(np.asarray(beta["ptm"])),
                "alpha_distogram_sha256": array_digest(alpha["distogram"]["logits"]),
                "beta_distogram_sha256": array_digest(beta["distogram"]["logits"]),
                "alpha_coordinate_sha256": array_digest(
                    alpha["structure_module"]["final_atom_positions"]
                ),
                "beta_coordinate_sha256": array_digest(
                    beta["structure_module"]["final_atom_positions"]
                ),
                "direction_l2_shape": list(direction_l2.shape),
            }
            directory.mkdir(parents=True, exist_ok=True)
            np.save(directory / "direction_l2.npy", direction_l2)
            (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            run_manifests.append(manifest)
            logging.info("Saved dual run %s in %.2fs", spec["run_id"], runtime)
            if callback is not None and should_emit_callback(run_index, len(specs)):
                callback(alpha, 2)
            last_alpha = alpha

        process_manifest = {
            "model": "alphafold2_ptm_model_2",
            "seed": random_seed,
            "run_count": len(specs),
            "feature_hash": feature_hash,
            "key_hash": key_hash,
            "alpha_state_hash": alpha_state_hash,
            "beta_state_hash": beta_state_hash,
            "fixed_schedule_shape": [48, 6],
            "single_process": True,
            "parameter_sharing": "single Haiku module instance and stacked parameter slice",
            "prng_sharing": "same block/module key duplicated with SafeKey.duplicate",
            "total_runtime_seconds": time.perf_counter() - process_start,
            "runs": [manifest["run_id"] for manifest in run_manifests],
        }
        manifest_dir = output_root / "manifests"
        manifest_dir.mkdir(parents=True, exist_ok=True)
        process_path = manifest_dir / process_manifest_name(specs)
        if process_path.exists():
            raise FileExistsError(f"refusing to overwrite process manifest: {process_path}")
        process_path.write_text(json.dumps(process_manifest, indent=2) + "\n")
        assert last_alpha is not None
        return last_alpha, 2

    af_model.RunModel.process_features = process_features
    af_model.RunModel.predict = predict


def main() -> None:
    command = shlex.join(sys.argv)
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--group-output", type=Path, required=True)
    parser.add_argument("--factorial-root", type=Path, required=True)
    parser.add_argument("--run-specs", type=Path, required=True)
    known, remaining = parser.parse_known_args()
    output = known.group_output.expanduser().absolute()
    specs_path = known.run_specs.expanduser().absolute()
    specs = json.loads(specs_path.read_text())
    if not isinstance(specs, list) or not specs:
        raise ValueError("run specs must be a non-empty JSON list")
    validate_specs(specs)
    output.mkdir(parents=True, exist_ok=True)
    command_dir = output / "manifests/commands"
    command_dir.mkdir(parents=True, exist_ok=True)
    command_path = command_dir / f"{specs_path.stem}.txt"
    applied_specs_path = command_dir / f"{specs_path.stem}_applied.json"
    if command_path.exists() or applied_specs_path.exists():
        raise FileExistsError(f"refusing to overwrite prior invocation: {command_path}")
    command_path.write_text(command + "\n")
    applied_specs_path.write_text(json.dumps(specs, indent=2) + "\n")
    install_dual_runtime()
    install_group_runner(
        output_root=output,
        factorial_root=known.factorial_root.expanduser().absolute(),
        specs=specs,
    )
    sys.argv = [sys.argv[0], *remaining]
    from colabfold.batch import main as colabfold_main

    colabfold_main()


if __name__ == "__main__":
    main()
