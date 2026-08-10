#!/usr/bin/env python3
"""Classify the single-run recycle trace and exact-MSA zero-recycle replays."""

from __future__ import annotations

import csv
import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze_baseline import (
    BACKBONE,
    COMMON_CTD,
    QUERY,
    ROOT,
    classify,
    coordinates,
    kabsch,
    pydssp_assign,
    sha256,
    softmax,
    structure_residues,
    tmalign,
    write_ca_fragment,
)
from paths import RESULTS_ROOT, ensure_results_root


def analyze_one(
    label: str,
    pdb: Path,
    raw_pickle: Path,
    manifest_dir: Path,
    fragments: Path,
    refs: dict[str, dict[int, object]],
    experiment: str,
) -> dict[str, object]:
    with raw_pickle.open("rb") as handle:
        result = pickle.load(handle)
    predicted = structure_residues(pdb, "A")
    row: dict[str, object] = {
        "run": label,
        "experiment": experiment,
        "model_type": "alphafold2_ptm",
        "model_name": "model_2",
        "seed": 3,
        "unrelaxed_pdb": str(pdb.relative_to(RESULTS_ROOT)),
        "unrelaxed_pdb_sha256": sha256(pdb),
        "raw_pickle": str(raw_pickle.relative_to(RESULTS_ROOT)),
        "raw_pickle_sha256": sha256(raw_pickle),
        "mean_plddt": float(result["mean_plddt"]),
        "ptm": float(result["ptm"]),
        "average_ctd_plddt": float(np.mean(result["plddt"][114:162])),
    }
    predicted_backbone = coordinates(predicted, COMMON_CTD, BACKBONE)
    pred_fragment = fragments / f"{label}_common_ctd.pdb"
    write_ca_fragment(pred_fragment, predicted, COMMON_CTD)
    for reference_name, reference_residues in refs.items():
        reference_backbone = coordinates(reference_residues, COMMON_CTD, BACKBONE)
        _, _, rmsd = kabsch(predicted_backbone, reference_backbone)
        row[f"ctd_backbone_rmsd_to_{reference_name}"] = rmsd
        tm = tmalign(pred_fragment, fragments / f"{reference_name}_common_ctd.pdb")
        row[f"ctd_tm_score_to_{reference_name}"] = tm["tm_score_normalized_by_reference"]
        (manifest_dir / f"tmalign_to_{reference_name}.json").write_text(
            json.dumps(tm, indent=2) + "\n"
        )

    full_backbone = np.array(
        [[predicted[index][atom].coord for atom in BACKBONE] for index in range(1, 163)],
        dtype=float,
    )
    donor_mask = np.array([amino_acid != "P" for amino_acid in QUERY])
    dssp_indices = np.argmax(pydssp_assign(full_backbone, donor_mask=donor_mask), axis=-1)
    ctd_dssp = dssp_indices[114:162]
    row["dssp_alpha_helix_fraction"] = float(np.mean(ctd_dssp == 1))
    row["dssp_beta_sheet_fraction"] = float(np.mean(ctd_dssp == 2))
    row["dssp_loop_fraction"] = float(np.mean(ctd_dssp == 0))
    row["dssp_c3_assignment"] = "".join("-HE"[value] for value in ctd_dssp)
    row["classification"] = classify(row)  # type: ignore[arg-type]

    logits = np.asarray(result["distogram"]["logits"])
    bin_centers = np.append(0, np.asarray(result["distogram"]["bin_edges"]))
    contacts = softmax(logits)[..., bin_centers < 8].sum(axis=-1)
    np.save(manifest_dir / "distogram_logits.npy", logits)
    np.save(manifest_dir / "contact_probability_lt8A.npy", contacts)
    np.save(manifest_dir / "pae.npy", np.asarray(result["predicted_aligned_error"]))
    np.save(manifest_dir / "plddt.npy", np.asarray(result["plddt"]))
    (manifest_dir / "analysis_manifest.json").write_text(json.dumps(row, indent=2) + "\n")
    return row


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    columns = [
        "run", "experiment", "model_type", "model_name", "seed", "classification",
        "mean_plddt", "ptm", "average_ctd_plddt",
        "ctd_backbone_rmsd_to_2OUG", "ctd_backbone_rmsd_to_6C6S",
        "ctd_tm_score_to_2OUG", "ctd_tm_score_to_6C6S",
        "dssp_alpha_helix_fraction", "dssp_beta_sheet_fraction", "dssp_loop_fraction",
        "dssp_c3_assignment", "unrelaxed_pdb", "unrelaxed_pdb_sha256",
        "raw_pickle", "raw_pickle_sha256",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    ensure_results_root()
    fragments = RESULTS_ROOT / "trace_replay_analysis_fragments"
    fragments.mkdir(parents=True, exist_ok=True)
    refs = {
        "2OUG": structure_residues(ROOT / "data/references/2OUG_C.cif", "C"),
        "6C6S": structure_residues(ROOT / "data/references/6C6S_D.cif", "D"),
    }
    for name, residues in refs.items():
        write_ca_fragment(fragments / f"{name}_common_ctd.pdb", residues, COMMON_CTD)

    full = RESULTS_ROOT / "recycle_trace/full_run"
    trace_rows: list[dict[str, object]] = []
    replay_rows: list[dict[str, object]] = []
    for recycle in range(3):
        trace_dir = RESULTS_ROOT / f"recycle_trace/R{recycle}"
        trace_rows.append(analyze_one(
            f"R{recycle}",
            next(full.glob(f"*.r{recycle}.pdb")),
            next(full.glob(f"*.r{recycle}.pickle")),
            trace_dir,
            fragments,
            refs,
            "single_full_recycling_run",
        ))

        replay_dir = RESULTS_ROOT / f"msa_replay/MSA_R{recycle}.0"
        replay_rows.append(analyze_one(
            f"MSA_R{recycle}.0",
            next(replay_dir.glob("*.r0.pdb")),
            next(replay_dir.glob("*.r0.pickle")),
            replay_dir,
            fragments,
            refs,
            "saved_msa_independent_zero_feedback",
        ))
        applied = {
            "input_a3m": str(RESULTS_ROOT / f"recycle_trace/R{recycle}/selected_msa.a3m"),
            "input_a3m_sha256": sha256(RESULTS_ROOT / f"recycle_trace/R{recycle}/selected_msa.a3m"),
            "templates": False,
            "relaxation": False,
            "model_type": "alphafold2_ptm",
            "model_name": "model_2",
            "seed": 3,
            "num_recycles": 0,
            "max_seq": 512,
            "max_extra_seq": 1,
            "preserve_msa_order_runtime_patch": True,
            "new_msa_search": False,
            "command_file": str(RESULTS_ROOT / f"msa_replay/MSA_R{recycle}.0/command.txt"),
            "log": f"logs/msa_replay/MSA_R{recycle}.0.log",
        }
        (replay_dir / "applied_config.json").write_text(json.dumps(applied, indent=2) + "\n")

    write_csv(RESULTS_ROOT / "recycle_trace_metrics.csv", trace_rows)
    write_csv(RESULTS_ROOT / "msa_replay_metrics.csv", replay_rows)

    x = np.arange(3)
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for rows, linestyle, prefix in ((trace_rows, "-", "trace"), (replay_rows, "--", "replay")):
        axes[0].plot(x, [r["ctd_tm_score_to_2OUG"] for r in rows], "o" + linestyle, label=f"{prefix}: alpha")
        axes[0].plot(x, [r["ctd_tm_score_to_6C6S"] for r in rows], "s" + linestyle, label=f"{prefix}: beta")
        axes[1].plot(x, [r["dssp_alpha_helix_fraction"] for r in rows], "o" + linestyle, label=f"{prefix}: helix")
        axes[1].plot(x, [r["dssp_beta_sheet_fraction"] for r in rows], "s" + linestyle, label=f"{prefix}: sheet")
    axes[0].set_ylabel("CTD TM-score")
    axes[1].set_ylabel("CTD DSSP fraction")
    for axis in axes:
        axis.set_xticks(x, ["R0", "R1", "R2"])
        axis.set_ylim(bottom=0)
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8, ncol=2)
    figure.suptitle("Full recycle trace vs exact-MSA zero-feedback replay")
    figure.tight_layout()
    figure.savefig(RESULTS_ROOT / "trace_vs_msa_replay_similarity.png", dpi=200)
    plt.close(figure)


if __name__ == "__main__":
    main()
