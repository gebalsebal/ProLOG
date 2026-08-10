#!/usr/bin/env python3
"""Classify recycle snapshots for the 5-model x 5-seed robustness run."""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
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
    structure_residues,
    tmalign,
    write_ca_fragment,
)
from paths import RESULTS_ROOT, ensure_results_root


OUTPUT = RESULTS_ROOT / "expanded/models1-5_seeds0-4"
LOG = ROOT / "logs/expanded/models1-5_seeds0-4.log"


def main() -> None:
    ensure_results_root()
    fragments = RESULTS_ROOT / "expanded/analysis_fragments"
    fragments.mkdir(parents=True, exist_ok=True)
    refs = {
        "2OUG": structure_residues(ROOT / "data/references/2OUG_C.cif", "C"),
        "6C6S": structure_residues(ROOT / "data/references/6C6S_D.cif", "D"),
    }
    for name, residues in refs.items():
        write_ca_fragment(fragments / f"{name}_common_ctd.pdb", residues, COMMON_CTD)

    logged: dict[tuple[int, int, int], tuple[float, float]] = {}
    pattern = re.compile(
        r"alphafold2_ptm_model_(\d)_seed_(\d+) recycle=(\d) "
        r"pLDDT=([0-9.]+) pTM=([0-9.]+)"
    )
    for match in pattern.finditer(LOG.read_text()):
        model, seed, recycle = map(int, match.group(1, 2, 3))
        logged[(model, seed, recycle)] = (float(match.group(4)), float(match.group(5)))

    filename_pattern = re.compile(r"model_(\d)_seed_(\d+)\.r(\d)\.pdb$")
    rows: list[dict[str, object]] = []
    donor_mask = np.array([amino_acid != "P" for amino_acid in QUERY])
    for pdb in sorted(OUTPUT.glob("*.r?.pdb")):
        match = filename_pattern.search(pdb.name)
        if match is None:
            continue
        model, seed, recycle = map(int, match.groups())
        predicted = structure_residues(pdb, "A")
        row: dict[str, object] = {
            "model": model,
            "seed": seed,
            "recycle_pass": recycle,
            "mean_plddt_log": logged[(model, seed, recycle)][0],
            "ptm_log": logged[(model, seed, recycle)][1],
            "average_ctd_plddt": float(np.mean([
                predicted[index]["CA"].bfactor for index in range(115, 163)
            ])),
            "pdb": str(pdb.relative_to(RESULTS_ROOT)),
            "pdb_sha256": sha256(pdb),
        }
        predicted_backbone = coordinates(predicted, COMMON_CTD, BACKBONE)
        pred_fragment = fragments / f"model{model}_seed{seed}_R{recycle}.pdb"
        write_ca_fragment(pred_fragment, predicted, COMMON_CTD)
        for reference_name, reference_residues in refs.items():
            reference_backbone = coordinates(reference_residues, COMMON_CTD, BACKBONE)
            _, _, rmsd = kabsch(predicted_backbone, reference_backbone)
            row[f"ctd_backbone_rmsd_to_{reference_name}"] = rmsd
            tm = tmalign(pred_fragment, fragments / f"{reference_name}_common_ctd.pdb")
            row[f"ctd_tm_score_to_{reference_name}"] = tm["tm_score_normalized_by_reference"]
        full_backbone = np.array(
            [[predicted[index][atom].coord for atom in BACKBONE] for index in range(1, 163)],
            dtype=float,
        )
        dssp = np.argmax(pydssp_assign(full_backbone, donor_mask=donor_mask), axis=-1)[114:162]
        row["dssp_alpha_helix_fraction"] = float(np.mean(dssp == 1))
        row["dssp_beta_sheet_fraction"] = float(np.mean(dssp == 2))
        row["dssp_loop_fraction"] = float(np.mean(dssp == 0))
        row["classification"] = classify(row)  # type: ignore[arg-type]
        rows.append(row)

    assert len(rows) == 75
    columns = [
        "model", "seed", "recycle_pass", "classification", "mean_plddt_log",
        "ptm_log", "average_ctd_plddt", "ctd_backbone_rmsd_to_2OUG",
        "ctd_backbone_rmsd_to_6C6S", "ctd_tm_score_to_2OUG",
        "ctd_tm_score_to_6C6S", "dssp_alpha_helix_fraction",
        "dssp_beta_sheet_fraction", "dssp_loop_fraction", "pdb", "pdb_sha256",
    ]
    with (RESULTS_ROOT / "expanded_metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    by_key = {(int(r["model"]), int(r["seed"]), int(r["recycle_pass"])): r for r in rows}
    trajectories = {
        f"model_{model}_seed_{seed:03d}": [
            by_key[(model, seed, recycle)]["classification"] for recycle in range(3)
        ]
        for model in range(1, 6) for seed in range(5)
    }
    counts = {
        f"R{recycle}": dict(Counter(str(r["classification"]) for r in rows if r["recycle_pass"] == recycle))
        for recycle in range(3)
    }
    exact_expected = sum(
        states == ["beta-like", "alpha-like", "alpha-like"]
        for states in trajectories.values()
    )
    summary = {
        "models": [1, 2, 3, 4, 5],
        "seeds": [0, 1, 2, 3, 4],
        "trajectory_count": 25,
        "snapshot_count": 75,
        "classification_counts_by_pass": counts,
        "exact_beta_alpha_alpha_trajectories": exact_expected,
        "exact_beta_alpha_alpha_fraction": exact_expected / 25,
        "trajectories": trajectories,
        "note": "Robustness expansion covers full-recycling snapshots only; exact-MSA replay was proven for the primary model_2 seed_003 trace.",
    }
    (RESULTS_ROOT / "expanded_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    code = {"beta-like": 0, "intermediate/mixed": 1, "alpha-like": 2}
    colors = matplotlib.colors.ListedColormap(["#377eb8", "#bdbdbd", "#e41a1c"])
    figure, axes = plt.subplots(1, 3, figsize=(12, 5), sharey=True)
    for recycle, axis in enumerate(axes):
        matrix = np.array([
            [code[str(by_key[(model, seed, recycle)]["classification"])] for seed in range(5)]
            for model in range(1, 6)
        ])
        axis.imshow(matrix, cmap=colors, vmin=-0.5, vmax=2.5)
        axis.set_title(f"R{recycle}")
        axis.set_xticks(range(5), range(5))
        axis.set_yticks(range(5), range(1, 6))
        axis.set_xlabel("seed")
        if recycle == 0:
            axis.set_ylabel("model number")
        for model_index in range(5):
            for seed in range(5):
                axis.text(seed, model_index, "BIA"[matrix[model_index, seed]], ha="center", va="center", color="white", weight="bold")
    figure.suptitle("RfaH CTD state across five pTM models and five seeds (B/I/A)")
    figure.tight_layout()
    figure.savefig(RESULTS_ROOT / "expanded_state_heatmap.png", dpi=220)
    plt.close(figure)


if __name__ == "__main__":
    main()
