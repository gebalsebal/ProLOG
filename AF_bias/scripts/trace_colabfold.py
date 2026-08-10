#!/usr/bin/env python3
"""Run ColabFold with a runtime-only monomer recycle trace.

The installed ``site-packages`` files are never edited.  This entrypoint adds a
temporary MSA-row-index feature and replaces ``RunModel.predict`` in this Python
process with the installed loop plus trace writes.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import jax
import numpy as np
from absl import logging
from alphafold.common import residue_constants
from alphafold.model import model as af_model
from alphafold.model.tf import data_transforms, protein_features, shape_placeholders

HHBLITS_ID_TO_AA = "ACDEFGHIKLMNPQRSTVWYX-"
MODEL_ID_TO_AA = "".join(residue_constants.restypes_with_x_and_gap)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_a3m(path: Path) -> tuple[list[str], list[tuple[str, str]]]:
    preamble: list[str] = []
    records: list[tuple[str, str]] = []
    header: str | None = None
    sequence: list[str] = []
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            if header is not None:
                records.append((header, "".join(sequence)))
            header = line[1:].strip()
            sequence = []
        elif header is None:
            if line.strip():
                preamble.append(line.rstrip())
        elif line.strip():
            sequence.append(line.strip())
    if header is not None:
        records.append((header, "".join(sequence)))
    return preamble, records


def aligned(sequence: str) -> str:
    return "".join(character for character in sequence if not character.islower())


def model_aligned(sequence: str) -> str:
    return aligned(sequence).translate(str.maketrans({"B": "D", "Z": "E", "U": "C", "J": "X", "O": "X"}))


def decode_msa_row(row: np.ndarray) -> str:
    return "".join(HHBLITS_ID_TO_AA[int(value)] for value in row)


def decode_model_msa_row(row: np.ndarray) -> str:
    """Decode a post-``correct_msa_restypes`` MSA row."""
    return "".join(MODEL_ID_TO_AA[int(value)] for value in row)


class TraceRecorder:
    def __init__(self, output: Path, source_a3m: Path, preserve_msa_order: bool = False):
        self.output = output
        self.source_a3m = source_a3m
        self.preserve_msa_order = preserve_msa_order
        self.output.mkdir(parents=True, exist_ok=True)
        self.preamble, self.a3m_records = read_a3m(source_a3m)
        self.feature_to_a3m: list[int] = []
        self.raw_feature_count: int | None = None

    def register_raw_features(self, raw_features: dict[str, np.ndarray]) -> None:
        raw_msa = np.asarray(raw_features["msa"])
        self.raw_feature_count = raw_msa.shape[0]
        occurrences: dict[str, deque[int]] = defaultdict(deque)
        for file_index, (_, sequence) in enumerate(self.a3m_records):
            occurrences[model_aligned(sequence)].append(file_index)

        mapping: list[int] = []
        for row_index, encoded in enumerate(raw_msa):
            sequence = decode_msa_row(encoded)
            if not occurrences[sequence]:
                raise ValueError(f"Raw feature MSA row {row_index} has no source A3M match")
            mapping.append(occurrences[sequence].popleft())
        self.feature_to_a3m = mapping

        with (self.output / "feature_row_mapping.tsv").open("w", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t")
            writer.writerow(["feature_row_index", "source_a3m_row_index", "header", "aligned_sequence_sha256"])
            for feature_index, file_index in enumerate(mapping):
                header, sequence = self.a3m_records[file_index]
                writer.writerow([
                    feature_index,
                    file_index,
                    header,
                    hashlib.sha256(aligned(sequence).encode()).hexdigest(),
                ])

    def save_pass(
        self,
        recycle: int,
        feature_slice: dict[str, np.ndarray],
        key_before_split: np.ndarray,
        next_key: np.ndarray,
        sub_key: np.ndarray,
        prev_input: dict[str, np.ndarray],
        result: dict[str, Any],
        prev_output: dict[str, np.ndarray],
    ) -> None:
        directory = self.output / f"R{recycle}"
        directory.mkdir(parents=True, exist_ok=True)
        query_length = int(np.asarray(feature_slice["seq_mask"])[0].sum())
        row_mask = np.asarray(feature_slice["msa_row_mask"])[0] > 0.5
        selected_indices = np.asarray(feature_slice["msa_row_indices"])[0][row_mask].astype(np.int64)
        selected_numeric = np.asarray(feature_slice["true_msa"])[0][row_mask, :query_length]
        decoded = [decode_model_msa_row(row) for row in selected_numeric]

        if selected_indices[0] != 0:
            raise ValueError(f"R{recycle}: query feature row is not first")
        source_records: list[tuple[str, str]] = []
        for feature_index, decoded_sequence in zip(selected_indices, decoded):
            source_index = self.feature_to_a3m[int(feature_index)]
            record = self.a3m_records[source_index]
            if model_aligned(record[1]) != decoded_sequence:
                raise ValueError(f"R{recycle}: row mapping mismatch at feature row {feature_index}")
            source_records.append(record)

        selected_a3m = directory / "selected_msa.a3m"
        with selected_a3m.open("w") as handle:
            for line in self.preamble:
                handle.write(line + "\n")
            for header, sequence in source_records:
                handle.write(f">{header}\n{sequence}\n")

        np.save(directory / "selected_msa_row_indices.npy", selected_indices)
        np.save(directory / "selected_msa_numeric.npy", selected_numeric)
        trace_feature_names = sorted(
            key for key in feature_slice
            if "msa" in key or key in {"ensemble_index", "random_crop_to_size_seed", "seq_mask"}
        )
        np.savez_compressed(
            directory / "msa_features.npz",
            **{key: np.asarray(feature_slice[key]) for key in trace_feature_names},
        )
        for label, values in prev_input.items():
            np.save(directory / f"prev_input_{label}.npy", np.asarray(values))
        for label, values in prev_output.items():
            np.save(directory / f"prev_output_{label}.npy", np.asarray(values))
        np.save(directory / "predicted_coordinates.npy", np.asarray(result["structure_module"]["final_atom_positions"]))
        np.save(directory / "distogram_logits.npy", np.asarray(result["distogram"]["logits"]))
        np.save(directory / "plddt.npy", np.asarray(result["plddt"]))
        if "predicted_aligned_error" in result:
            np.save(directory / "pae.npy", np.asarray(result["predicted_aligned_error"]))

        metrics = {
            key: float(np.asarray(result[key]))
            for key in ("mean_plddt", "ptm", "ranking_confidence", "tol")
            if key in result
        }
        manifest = {
            "recycle_pass": recycle,
            "source_a3m": str(self.source_a3m),
            "source_a3m_sha256": sha256(self.source_a3m),
            "source_feature_msa_rows": self.raw_feature_count,
            "preserve_msa_order": self.preserve_msa_order,
            "selected_rows": len(selected_indices),
            "query_length": query_length,
            "query_row_first": True,
            "row_indices_unique": len(set(map(int, selected_indices))) == len(selected_indices),
            "selected_a3m": str(selected_a3m),
            "selected_a3m_sha256": sha256(selected_a3m),
            "feature_shapes": {key: list(np.asarray(feature_slice[key]).shape) for key in sorted(feature_slice)},
            "saved_msa_feature_names": trace_feature_names,
            "prng": {
                "key_before_split": np.asarray(key_before_split).astype(np.uint32).tolist(),
                "next_key": np.asarray(next_key).astype(np.uint32).tolist(),
                "sub_key_used_for_pass": np.asarray(sub_key).astype(np.uint32).tolist(),
            },
            "metrics": metrics,
            "validation": {
                "decoded_selected_rows_match_source_a3m_in_order": True,
                "numeric_query_row_matches_source_query": decoded[0] == model_aligned(source_records[0][1]),
            },
        }
        (directory / "trace_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def install_runtime_trace(recorder: TraceRecorder) -> None:
    original_process_features = af_model.RunModel.process_features
    # ``np_example_to_features`` only accepts fields registered in the runtime
    # feature schema.  Add a process-local one-column MSA feature so the stock
    # sampling/cropping transforms carry source row IDs alongside the MSA.
    # This mutates Python objects in this process only; installed files remain
    # byte-for-byte unchanged.
    protein_features.FEATURES.setdefault(
        "msa_row_indices",
        (protein_features.tf.int64, [protein_features.NUM_SEQ]),
    )
    if "msa_row_indices" not in data_transforms._MSA_FEATURE_NAMES:  # pylint: disable=protected-access
        data_transforms._MSA_FEATURE_NAMES.append("msa_row_indices")  # pylint: disable=protected-access

    if recorder.preserve_msa_order:
        @data_transforms.curry1
        def sample_msa_in_input_order(protein, max_seq, keep_extra):  # noqa: ANN001
            """Installed sampling semantics without the random row permutation."""
            num_seq = data_transforms.tf.shape(protein["msa"])[0]
            index_order = data_transforms.tf.range(0, num_seq)
            num_sel = data_transforms.tf.minimum(max_seq, num_seq)
            selected, not_selected = data_transforms.tf.split(
                index_order, [num_sel, num_seq - num_sel]
            )
            for name in data_transforms._MSA_FEATURE_NAMES:  # pylint: disable=protected-access
                if name in protein:
                    if keep_extra:
                        protein["extra_" + name] = data_transforms.tf.gather(
                            protein[name], not_selected
                        )
                    protein[name] = data_transforms.tf.gather(protein[name], selected)
            return protein

        data_transforms.sample_msa = sample_msa_in_input_order

    def process_features(self, raw_features, random_seed):  # noqa: ANN001
        if self.multimer_mode:
            raise NotImplementedError("This trace implementation is monomer-only")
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
        aatype = feat["aatype"]
        num_iters = self.config.model.num_recycle + 1
        if self.multimer_mode:
            raise NotImplementedError("This trace implementation is monomer-only")
        num_ensemble = self.config.data.eval.num_ensemble
        length = aatype.shape[1]
        zeros = lambda shape: np.zeros(shape, dtype=np.float16)
        prev = {
            "prev_msa_first_row": zeros([length, 256]),
            "prev_pair": zeros([length, length, 128]),
            "prev_pos": np.asarray(feat.get("all_atom_positions", zeros([length, 37, 3]))),
        }

        def convert(tree):  # noqa: ANN001
            if isinstance(tree, dict):
                return {key: convert(value) for key, value in tree.items()}
            return np.asarray(tree, np.float16)

        key = jax.random.PRNGKey(random_seed)
        result = None
        for recycle in range(num_iters):
            start = recycle * num_ensemble
            end = (recycle + 1) * num_ensemble
            feature_slice = jax.tree_util.tree_map(lambda value: value[start:end], feat)
            model_features = {
                name: value
                for name, value in feature_slice.items()
                if name not in {"msa_row_indices", "extra_msa_row_indices"}
            }
            key_before_split = key
            key, sub_key = jax.random.split(key)
            prev_input = {name: np.asarray(value).copy() for name, value in prev.items()}
            result = convert(self.apply(self.params, sub_key, {**model_features, "prev": prev}))
            prev = result.pop("prev")
            recorder.save_pass(
                recycle,
                feature_slice,
                key_before_split,
                key,
                sub_key,
                prev_input,
                result,
                prev,
            )
            if return_representations:
                result["representations"] = {
                    "pair": prev["prev_pair"],
                    "single": prev["prev_msa_first_row"],
                }
            if callback is not None:
                callback(result, recycle)
            if result["ranking_confidence"] > self.config.model.stop_at_score:
                break
            if recycle > 0 and result["tol"] < self.config.model.recycle_early_stop_tolerance:
                break
        logging.info("Trace captured %d passes", recycle + 1)
        return result, recycle

    af_model.RunModel.process_features = process_features
    af_model.RunModel.predict = predict


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--trace-output", type=Path, required=True)
    parser.add_argument("--source-a3m", type=Path, required=True)
    parser.add_argument("--preserve-msa-order", action="store_true")
    known, remaining = parser.parse_known_args()
    recorder = TraceRecorder(
        known.trace_output.resolve(),
        known.source_a3m.resolve(),
        preserve_msa_order=known.preserve_msa_order,
    )
    install_runtime_trace(recorder)
    sys.argv = [sys.argv[0], *remaining]
    from colabfold.batch import main as colabfold_main
    colabfold_main()


if __name__ == "__main__":
    main()
