#!/usr/bin/env python3
"""Cache matched R2-ZFZ/R2-ZZZ Evoformer pair activations and module Δz.

This wrapper uses the existing ColabFold CLI only to load the current model
weights and construct the same processed features.  It then verifies the R2
feature slice and PRNG subkey against the completed state-factorial experiment,
runs the two matched R2 conditions once, and saves host-side float16 caches.
The installed AlphaFold package is not modified.
"""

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
from alphafold.model import model as af_model
from alphafold.model.tf import data_transforms, protein_features, shape_placeholders

from mi_fast_af2_runtime import install_mi_runtime
from mi_fast_interventions import PAIR_MODULE_NAMES, build_mi_feature_inputs


CONDITIONS = {
    "alpha_R2_ZFZ": "pos_Z_pair_F_msa_Z",
    "beta_R2_ZZZ": "pos_Z_pair_Z_msa_Z",
}
STATE_NAMES = ("prev_pos", "prev_pair", "prev_msa_first_row")


def array_digest(values: np.ndarray) -> str:
    array = np.asarray(values)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode())
    digest.update(json.dumps(list(array.shape)).encode())
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def tree_to_host(tree: Any) -> Any:
    return jax.tree_util.tree_map(lambda value: np.asarray(jax.device_get(value)), tree)


def load_input_state(condition_dir: Path) -> dict[str, np.ndarray]:
    return {
        name: np.load(condition_dir / f"prev_input_{name}.npy")
        for name in STATE_NAMES
    }


def save_cache(
    output_dir: Path,
    result: dict[str, Any],
    *,
    condition: str,
    source_condition: Path,
    model_name: str,
    seed: int,
    capture_block: int,
    msa_feature_hash: str,
    prng_key_hash: str,
    input_state_hash: str,
    runtime_seconds: float,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    mi = result.pop("mi")
    pair_cache = np.asarray(mi["pair_after_block"], dtype=np.float16)
    module_delta = np.asarray(mi["module_delta"], dtype=np.float16)
    if pair_cache.shape[0] != 48:
        raise AssertionError(f"expected 48 pair blocks, got {pair_cache.shape}")
    if module_delta.shape[0] != len(PAIR_MODULE_NAMES):
        raise AssertionError(f"unexpected module delta shape {module_delta.shape}")

    base_metadata = {
        "model_name": model_name,
        "seed": seed,
        "recycle_index": 2,
        "condition": condition,
        "source_condition_artifact": str(source_condition),
        "stored_dtype": "float16",
        "calculation_dtype": str(mi["pair_after_block"].dtype),
        "msa_feature_hash": msa_feature_hash,
        "prng_key_hash": prng_key_hash,
        "input_state_hash": input_state_hash,
    }
    for block_index, pair in enumerate(pair_cache):
        metadata = {
            **base_metadata,
            "block_index": block_index,
            "tensor_shape": list(pair.shape),
            "tensor_sha256": array_digest(pair),
        }
        np.savez_compressed(
            output_dir / f"block_{block_index:02d}_pair.npz",
            pair=pair,
            metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
        )

    delta_metadata = {
        **base_metadata,
        "capture_block": capture_block,
        "module_names": list(PAIR_MODULE_NAMES),
        "tensor_shape": list(module_delta.shape),
        "tensor_sha256": array_digest(module_delta),
        "definition": "residual update after dropout and before addition to pair stream",
    }
    np.savez_compressed(
        output_dir / f"block_{capture_block:02d}_module_deltas.npz",
        module_delta=module_delta,
        metadata_json=np.asarray(json.dumps(delta_metadata, sort_keys=True)),
    )

    np.save(output_dir / "distogram_logits.npy", np.asarray(result["distogram"]["logits"], np.float16))
    np.save(
        output_dir / "predicted_coordinates.npy",
        np.asarray(result["structure_module"]["final_atom_positions"], np.float16),
    )
    np.save(output_dir / "plddt.npy", np.asarray(result["plddt"], np.float16))
    summary = {
        **base_metadata,
        "capture_block": capture_block,
        "runtime_seconds": runtime_seconds,
        "mean_plddt": float(np.asarray(result["mean_plddt"])),
        "ptm": float(np.asarray(result["ptm"])),
        "ranking_confidence": float(np.asarray(result["ranking_confidence"])),
        "distogram_logits_sha256": array_digest(result["distogram"]["logits"]),
        "predicted_coordinates_sha256": array_digest(
            result["structure_module"]["final_atom_positions"]
        ),
    }
    (output_dir / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")


def install_cache_runner(
    *,
    output_root: Path,
    factorial_root: Path,
    capture_block: int,
    module_only_blocks: tuple[int, ...] = (),
) -> None:
    original_process_features = af_model.RunModel.process_features
    exact_feature_path = factorial_root / "R2/exact_feature_slice.npz"
    exact_feature_manifest = json.loads(
        (factorial_root / "R2/feature_manifest.json").read_text()
    )

    protein_features.FEATURES.setdefault(
        "msa_row_indices",
        (protein_features.tf.int64, [protein_features.NUM_SEQ]),
    )
    if "msa_row_indices" not in data_transforms._MSA_FEATURE_NAMES:  # pylint: disable=protected-access
        data_transforms._MSA_FEATURE_NAMES.append("msa_row_indices")  # pylint: disable=protected-access

    def process_features(self, raw_features, random_seed):  # noqa: ANN001
        if self.multimer_mode:
            raise NotImplementedError("MI cache runner is monomer-only")
        raw_features = dict(raw_features)
        row_count = int(np.asarray(raw_features["msa"]).shape[0])
        raw_features["msa_row_indices"] = np.arange(row_count, dtype=np.int32)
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
            raise ValueError("MI cache runner requires monomer num_ensemble=1")
        if self.config.model.num_recycle != 2:
            raise ValueError("MI cache runner requires --num-recycle 2")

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
        expected_key = exact_feature_manifest["sub_key_used_for_pass"]
        observed_key = np.asarray(sub_key).astype(np.uint32).tolist()
        if observed_key != expected_key:
            raise AssertionError(f"R2 exact PRNG subkey mismatch: {observed_key} != {expected_key}")

        model_features = {
            name: value
            for name, value in feature_slice.items()
            if name not in {"msa_row_indices", "extra_msa_row_indices"}
        }
        msa_hash = array_digest(np.asarray(feature_slice["msa_feat"]))
        key_hash = array_digest(np.asarray(sub_key, np.uint32))
        last_result = None
        if module_only_blocks:
            label = "beta_R2_ZZZ"
            directory_name = CONDITIONS[label]
            source_dir = factorial_root / "R2" / directory_name
            state = load_input_state(source_dir)
            length = int(np.asarray(state["prev_pair"]).shape[0])
            target_dir = output_root / label
            target_dir.mkdir(parents=True, exist_ok=True)
            for block_index in module_only_blocks:
                target_path = target_dir / f"block_{block_index:02d}_module_deltas.npz"
                if target_path.exists():
                    raise FileExistsError(f"refusing to overwrite module cache: {target_path}")
                mi_inputs = build_mi_feature_inputs(
                    length=length,
                    target_block=block_index,
                    capture_block=block_index,
                    target_module=PAIR_MODULE_NAMES[0],
                    donor_delta=np.zeros((length, length, 128), dtype=np.float16),
                    donor_module_deltas=np.zeros(
                        (6, length, length, 128), dtype=np.float16
                    ),
                    donor_pair=np.zeros((length, length, 128), dtype=np.float16),
                    pair_mask=np.ones((length, length, 1), dtype=np.float32),
                    lambda_value=0.0,
                    enabled=False,
                    intervention_kind="none",
                )
                start = time.perf_counter()
                result = tree_to_host(
                    self.apply(
                        self.params,
                        sub_key,
                        {**model_features, **mi_inputs, "prev": state},
                    )
                )
                elapsed = time.perf_counter() - start
                module_delta = np.asarray(result["mi"]["module_delta"], np.float16)
                metadata = {
                    "model_name": "alphafold2_ptm_model_2",
                    "seed": random_seed,
                    "recycle_index": 2,
                    "condition": label,
                    "capture_block": block_index,
                    "module_names": list(PAIR_MODULE_NAMES),
                    "tensor_shape": list(module_delta.shape),
                    "stored_dtype": "float16",
                    "calculation_dtype": str(result["mi"]["module_delta"].dtype),
                    "tensor_sha256": array_digest(module_delta),
                    "msa_feature_hash": msa_hash,
                    "prng_key_hash": key_hash,
                    "runtime_seconds": elapsed,
                    "definition": "residual update after dropout and before addition to pair stream",
                }
                np.savez_compressed(
                    target_path,
                    module_delta=module_delta,
                    metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
                )
                result.pop("mi")
                last_result = result
                logging.info("Saved beta block %02d module Δz cache in %.2fs", block_index, elapsed)
            assert last_result is not None
            return last_result, 2

        for label, directory_name in CONDITIONS.items():
            source_dir = factorial_root / "R2" / directory_name
            state = load_input_state(source_dir)
            state_hash = array_digest(
                np.concatenate(
                    [np.asarray(state[name]).reshape(-1).view(np.uint8) for name in STATE_NAMES]
                )
            )
            length = int(np.asarray(state["prev_pair"]).shape[0])
            mi_inputs = build_mi_feature_inputs(
                length=length,
                target_block=capture_block,
                capture_block=capture_block,
                target_module=PAIR_MODULE_NAMES[0],
                donor_delta=np.zeros((length, length, 128), dtype=np.float16),
                donor_module_deltas=np.zeros((6, length, length, 128), dtype=np.float16),
                donor_pair=np.zeros((length, length, 128), dtype=np.float16),
                pair_mask=np.ones((length, length, 1), dtype=np.float32),
                lambda_value=0.0,
                enabled=False,
                intervention_kind="none",
            )
            start = time.perf_counter()
            result = tree_to_host(
                self.apply(
                    self.params,
                    sub_key,
                    {**model_features, **mi_inputs, "prev": state},
                )
            )
            elapsed = time.perf_counter() - start
            save_cache(
                output_root / label,
                result,
                condition=label,
                source_condition=source_dir,
                model_name="alphafold2_ptm_model_2",
                seed=random_seed,
                capture_block=capture_block,
                msa_feature_hash=msa_hash,
                prng_key_hash=key_hash,
                input_state_hash=state_hash,
                runtime_seconds=elapsed,
            )
            logging.info("Saved %s activation cache in %.2fs", label, elapsed)
            last_result = result

        manifest = {
            "conditions": CONDITIONS,
            "capture_block": capture_block,
            "model": "alphafold2_ptm_model_2",
            "seed": random_seed,
            "recycle_index": 2,
            "feature_identity": "all R2 state-factorial feature arrays exact",
            "prng_identity": "R2 state-factorial subkey exact",
            "intervention": "disabled cache run",
            "calculation_precision": "AF2 global bfloat16=True; caches stored float16",
        }
        output_root.mkdir(parents=True, exist_ok=True)
        (output_root / "cache_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        assert last_result is not None
        last_result.pop("mi", None)
        return last_result, 2

    af_model.RunModel.process_features = process_features
    af_model.RunModel.predict = predict


def main() -> None:
    command = shlex.join(sys.argv)
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--mi-output", type=Path, required=True)
    parser.add_argument("--factorial-root", type=Path, required=True)
    parser.add_argument("--capture-block", type=int, default=0)
    parser.add_argument(
        "--module-only-blocks",
        default="",
        help="Comma-separated beta donor blocks; add only module Δz caches",
    )
    known, remaining = parser.parse_known_args()
    if not 0 <= known.capture_block < 48:
        raise ValueError("--capture-block must be in [0, 47]")
    module_only_blocks = tuple(
        int(value) for value in known.module_only_blocks.split(",") if value
    )
    if any(block < 0 or block >= 48 for block in module_only_blocks):
        raise ValueError("--module-only-blocks values must be in [0, 47]")
    output = known.mi_output.expanduser().absolute()
    factorial = known.factorial_root.expanduser().absolute()
    output.mkdir(parents=True, exist_ok=True)
    (output / "command.txt").write_text(command + "\n")

    install_mi_runtime()
    install_cache_runner(
        output_root=output,
        factorial_root=factorial,
        capture_block=known.capture_block,
        module_only_blocks=module_only_blocks,
    )
    sys.argv = [sys.argv[0], *remaining]
    from colabfold.batch import main as colabfold_main

    colabfold_main()


if __name__ == "__main__":
    main()
