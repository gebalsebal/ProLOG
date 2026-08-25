#!/usr/bin/env python3
"""Run one matched R2 pair activation intervention.

Supported interventions:

* ``block_pair``: coarse post-block pair-boundary replacement/interpolation.
* ``module_delta``: module-local residual update (Δz) replacement/interpolation.

All runs use the existing R2-ZFZ recipient state, exact processed R2 feature
slice, exact PRNG subkey, and cached R2-ZZZ donor activation.
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
import time
from pathlib import Path

import jax
import numpy as np
from absl import logging
from alphafold.common import protein
from alphafold.model import model as af_model
from alphafold.model.tf import data_transforms, protein_features, shape_placeholders

from cache_pair_activations import (
    STATE_NAMES,
    array_digest,
    load_input_state,
    tree_to_host,
)
from mi_fast_af2_runtime import install_mi_runtime
from mi_fast_interventions import PAIR_MODULE_NAMES, build_mi_feature_inputs


def load_npz_array(path: Path, name: str) -> np.ndarray:
    with np.load(path, allow_pickle=False) as archive:
        return np.asarray(archive[name])


def ctd_pair_mask(length: int, start_one_based: int = 115, end_one_based: int = 156) -> np.ndarray:
    selected = np.zeros(length, dtype=np.float32)
    selected[start_one_based - 1:end_one_based] = 1.0
    return (selected[:, None] * selected[None, :])[..., None]


def install_patch_runner(
    *,
    output_dir: Path,
    factorial_root: Path,
    cache_root: Path,
    module_cache_root: Path,
    intervention_kind: str,
    target_block: int,
    target_module: str,
    lambda_value: float,
    mask_name: str,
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
        feature_slice = jax.tree_util.tree_map(lambda value: value[2:3], feat)
        exact = np.load(exact_feature_path, allow_pickle=True)
        for name in exact.files:
            if name not in feature_slice or not np.array_equal(exact[name], feature_slice[name]):
                raise AssertionError(f"R2 exact feature mismatch: {name}")

        key = jax.random.PRNGKey(random_seed)
        sub_key = None
        for _ in range(3):
            key, sub_key = jax.random.split(key)
        assert sub_key is not None
        observed_key = np.asarray(sub_key).astype(np.uint32).tolist()
        if observed_key != exact_manifest["sub_key_used_for_pass"]:
            raise AssertionError("R2 exact PRNG subkey mismatch")

        recipient_dir = factorial_root / "R2/pos_Z_pair_F_msa_Z"
        state = load_input_state(recipient_dir)
        length = int(state["prev_pair"].shape[0])
        channels = int(state["prev_pair"].shape[-1])
        donor_pair = load_npz_array(
            cache_root / f"beta_R2_ZZZ/block_{target_block:02d}_pair.npz",
            "pair",
        )
        module_cache_path = (
            module_cache_root
            / f"beta_R2_ZZZ/block_{target_block:02d}_module_deltas.npz"
        )
        donor_delta_all = load_npz_array(
            module_cache_path,
            "module_delta",
        ) if module_cache_path.exists() else None
        if intervention_kind in {"module_delta", "block_delta"}:
            if donor_delta_all is None:
                raise FileNotFoundError(
                    f"Donor module cache for block {target_block} is missing; "
                    "rerun cache_pair_activations.py with --capture-block set to this block"
                )
            donor_delta = donor_delta_all[PAIR_MODULE_NAMES.index(target_module)]
        else:
            donor_delta = np.zeros((length, length, channels), dtype=np.float16)

        if mask_name == "all_pair":
            pair_mask = np.ones((length, length, 1), dtype=np.float32)
        elif mask_name == "ctd_ctd":
            pair_mask = ctd_pair_mask(length)
        else:
            raise ValueError(f"unknown mask: {mask_name}")
        mi_inputs = build_mi_feature_inputs(
            length=length,
            target_block=target_block,
            capture_block=target_block,
            target_module=target_module,
            donor_delta=donor_delta,
            donor_module_deltas=(
                donor_delta_all
                if donor_delta_all is not None
                else np.zeros((6, length, length, channels), dtype=np.float16)
            ),
            donor_pair=donor_pair,
            pair_mask=pair_mask,
            lambda_value=lambda_value,
            enabled=lambda_value != 0.0,
            intervention_kind=intervention_kind if lambda_value != 0.0 else "none",
        )
        model_features = {
            name: value
            for name, value in feature_slice.items()
            if name not in {"msa_row_indices", "extra_msa_row_indices"}
        }
        start = time.perf_counter()
        result = tree_to_host(
            self.apply(
                self.params,
                sub_key,
                {**model_features, **mi_inputs, "prev": state},
            )
        )
        elapsed = time.perf_counter() - start
        result.pop("mi")
        output_dir.mkdir(parents=True, exist_ok=True)
        np.save(output_dir / "distogram_logits.npy", np.asarray(result["distogram"]["logits"], np.float16))
        np.save(output_dir / "distogram_bin_edges.npy", np.asarray(result["distogram"]["bin_edges"]))
        np.save(
            output_dir / "predicted_coordinates.npy",
            np.asarray(result["structure_module"]["final_atom_positions"], np.float16),
        )
        np.save(output_dir / "plddt.npy", np.asarray(result["plddt"], np.float16))
        final_mask = result["structure_module"]["final_atom_mask"]
        unrelaxed = protein.from_prediction(
            features=feature_slice,
            result=result,
            b_factors=result["plddt"][:, None] * final_mask,
            remove_leading_feature_dimension=True,
        )
        (output_dir / "unrelaxed.pdb").write_text(protein.to_pdb(unrelaxed))
        manifest = {
            "run_id": output_dir.name,
            "intervention_type": intervention_kind,
            "patch_definition": {
                "module_delta": "z_recipient_before + donor_delta_z for one module",
                "block_delta": "recipient stream with six donor module delta_z updates",
                "block_pair": "z_donor_after_block boundary state",
            }[intervention_kind],
            "block": target_block,
            "module": target_module if intervention_kind == "module_delta" else None,
            "mask": mask_name,
            "lambda": lambda_value,
            "model": "alphafold2_ptm_model_2",
            "seed": random_seed,
            "recycle_index": 2,
            "recipient": "R2-ZFZ",
            "donor": "R2-ZZZ",
            "runtime_seconds": elapsed,
            "mean_plddt": float(np.asarray(result["mean_plddt"])),
            "ptm": float(np.asarray(result["ptm"])),
            "distogram_logits_sha256": array_digest(result["distogram"]["logits"]),
            "predicted_coordinates_sha256": array_digest(
                result["structure_module"]["final_atom_positions"]
            ),
            "exact_feature_match": True,
            "exact_prng_subkey_match": True,
            "input_state_sha256": {
                name: array_digest(values) for name, values in state.items()
            },
        }
        (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        logging.info("Saved %s in %.2fs", output_dir, elapsed)
        if callback is not None:
            callback(result, 2)
        return result, 2

    af_model.RunModel.process_features = process_features
    af_model.RunModel.predict = predict


def main() -> None:
    command = shlex.join(sys.argv)
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--patch-output", type=Path, required=True)
    parser.add_argument("--factorial-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--module-cache-root", type=Path)
    parser.add_argument(
        "--intervention-kind",
        choices=("block_pair", "block_delta", "module_delta"),
        required=True,
    )
    parser.add_argument("--target-block", type=int, required=True)
    parser.add_argument("--target-module", choices=PAIR_MODULE_NAMES, default=PAIR_MODULE_NAMES[0])
    parser.add_argument("--lambda-value", type=float, default=1.0)
    parser.add_argument("--mask", choices=("all_pair", "ctd_ctd"), default="all_pair")
    known, remaining = parser.parse_known_args()
    output = known.patch_output.expanduser().absolute()
    if (output / "manifest.json").exists():
        raise FileExistsError(f"refusing to overwrite completed run: {output}")
    output.mkdir(parents=True, exist_ok=True)
    (output / "command.txt").write_text(command + "\n")
    install_mi_runtime()
    install_patch_runner(
        output_dir=output,
        factorial_root=known.factorial_root.expanduser().absolute(),
        cache_root=known.cache_root.expanduser().absolute(),
        module_cache_root=(
            known.module_cache_root.expanduser().absolute()
            if known.module_cache_root
            else known.cache_root.expanduser().absolute()
        ),
        intervention_kind=known.intervention_kind,
        target_block=known.target_block,
        target_module=known.target_module,
        lambda_value=known.lambda_value,
        mask_name=known.mask,
    )
    sys.argv = [sys.argv[0], *remaining]
    from colabfold.batch import main as colabfold_main

    colabfold_main()


if __name__ == "__main__":
    main()
