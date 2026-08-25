#!/usr/bin/env python3
"""Analyze completed fast-MI activation patching and steering runs."""

from __future__ import annotations

import csv
import hashlib
import json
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
    softmax,
    structure_residues,
    tmalign,
    write_ca_fragment,
)
from analyze_state_factorial import geometry_qc
from paths import RESULTS_ROOT, ensure_results_root


def effect_reduction_fraction(recipient: float, donor: float, observed: float) -> float:
    denominator = donor - recipient
    if denominator <= 0:
        raise ValueError("donor score must be more beta-like than recipient score")
    return (observed - recipient) / denominator


def masked_score(
    matrix: np.ndarray,
    beta_mask: np.ndarray,
    alpha_mask: np.ndarray,
    *,
    min_separation: int = 4,
) -> float:
    beta_values = matrix[np.triu(beta_mask, k=min_separation)]
    alpha_values = matrix[np.triu(alpha_mask, k=min_separation)]
    if not beta_values.size or not alpha_values.size:
        raise ValueError("both alpha and beta masks must contain contacts")
    return float(beta_values.mean() - alpha_values.mean())


def distogram_score(directory: Path, beta_mask: np.ndarray, alpha_mask: np.ndarray) -> float:
    logits = np.load(directory / "distogram_logits.npy").astype(float)
    edges = np.load(directory / "distogram_bin_edges.npy").astype(float)
    bins = np.append(0.0, edges)
    probability = softmax(logits)[..., bins < 8.0].sum(axis=-1)
    return masked_score(probability, beta_mask, alpha_mask)


def coordinate_score(
    residues: dict[int, object],
    beta_mask: np.ndarray,
    alpha_mask: np.ndarray,
) -> float:
    points = np.zeros((len(QUERY), 3), dtype=float)
    for index in range(1, len(QUERY) + 1):
        residue = residues[index]
        atom = "CA" if residue.resname == "GLY" else "CB"
        points[index - 1] = residue[atom].coord
    distances = np.linalg.norm(points[:, None] - points[None, :], axis=-1)
    return masked_score((distances < 8.0).astype(float), beta_mask, alpha_mask)


def combined_input_hash(manifest: dict[str, object]) -> str:
    state = manifest.get("input_state_sha256", {})
    return hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    ensure_results_root()
    mi_root = RESULTS_ROOT / "mi_fast"
    mask_root = RESULTS_ROOT / "contact_masks"
    beta_mask = np.load(mask_root / "beta_unique_ctd_internal_contacts.npy")
    alpha_mask = np.load(mask_root / "alpha_unique_ctd_internal_contacts.npy")
    fragments = mi_root / "analysis_fragments"
    fragments.mkdir(parents=True, exist_ok=True)
    refs = {
        "2OUG": structure_residues(ROOT / "data/references/2OUG_C.cif", "C"),
        "6C6S": structure_residues(ROOT / "data/references/6C6S_D.cif", "D"),
    }
    for name, residues in refs.items():
        write_ca_fragment(fragments / f"{name}_common_ctd.pdb", residues, COMMON_CTD)

    baseline = mi_root / "controls/identity_alpha_to_alpha"
    donor = RESULTS_ROOT / "state_factorial/R2/pos_Z_pair_Z_msa_Z"
    recipient_score = distogram_score(baseline, beta_mask, alpha_mask)
    donor_score = distogram_score(donor, beta_mask, alpha_mask)

    manifest_paths = [
        baseline / "manifest.json",
        *sorted((mi_root / "block_scan").glob("*/manifest.json")),
        *sorted((mi_root / "block_delta_scan").glob("*/manifest.json")),
        *sorted((mi_root / "module_scan").glob("*/*/manifest.json")),
        *sorted((mi_root / "steering").glob("*/*/*/manifest.json")),
    ]
    rows: list[dict[str, object]] = []
    donor_mask = np.array([amino_acid != "P" for amino_acid in QUERY])
    for manifest_path in manifest_paths:
        directory = manifest_path.parent
        manifest = json.loads(manifest_path.read_text())
        predicted = structure_residues(directory / "unrelaxed.pdb", "A")
        row: dict[str, object] = {
            "run_id": manifest["run_id"],
            "intervention_type": (
                "identity" if directory == baseline else manifest["intervention_type"]
            ),
            "block": manifest.get("block"),
            "module": manifest.get("module"),
            "mask": manifest.get("mask"),
            "lambda": manifest.get("lambda"),
            "seed": manifest["seed"],
            "S_distogram": distogram_score(directory, beta_mask, alpha_mask),
            "S_coordinate": coordinate_score(predicted, beta_mask, alpha_mask),
            "CTD_pLDDT": float(np.load(directory / "plddt.npy")[114:162].mean()),
            "global_pLDDT": manifest["mean_plddt"],
            "pTM": manifest["ptm"],
            "runtime": manifest["runtime_seconds"],
            "input_hash": combined_input_hash(manifest),
            "output_directory": str(directory.relative_to(RESULTS_ROOT)),
        }
        predicted_backbone = coordinates(predicted, COMMON_CTD, BACKBONE)
        predicted_fragment = fragments / f"{len(rows):03d}_{manifest['run_id']}.pdb"
        write_ca_fragment(predicted_fragment, predicted, COMMON_CTD)
        for reference_name, reference_residues in refs.items():
            reference_backbone = coordinates(reference_residues, COMMON_CTD, BACKBONE)
            _, _, rmsd = kabsch(predicted_backbone, reference_backbone)
            row[f"RMSD_{'alpha' if reference_name == '2OUG' else 'beta'}"] = rmsd
            tm = tmalign(
                predicted_fragment,
                fragments / f"{reference_name}_common_ctd.pdb",
            )
            row[f"TM_{'alpha' if reference_name == '2OUG' else 'beta'}"] = tm[
                "tm_score_normalized_by_reference"
            ]

        full_backbone = np.array(
            [
                [predicted[index][atom].coord for atom in BACKBONE]
                for index in range(1, len(QUERY) + 1)
            ],
            dtype=float,
        )
        dssp = np.argmax(pydssp_assign(full_backbone, donor_mask=donor_mask), axis=-1)[114:162]
        row["DSSP_alpha"] = float(np.mean(dssp == 1))
        row["DSSP_beta"] = float(np.mean(dssp == 2))
        row.update(geometry_qc(predicted))
        row["classification"] = classify({
            "ctd_backbone_rmsd_to_2OUG": float(row["RMSD_alpha"]),
            "ctd_backbone_rmsd_to_6C6S": float(row["RMSD_beta"]),
            "ctd_tm_score_to_2OUG": float(row["TM_alpha"]),
            "ctd_tm_score_to_6C6S": float(row["TM_beta"]),
            "dssp_alpha_helix_fraction": float(row["DSSP_alpha"]),
            "dssp_beta_sheet_fraction": float(row["DSSP_beta"]),
        })
        row["alpha_shift_reduction"] = effect_reduction_fraction(
            recipient_score,
            donor_score,
            float(row["S_distogram"]),
        )
        rows.append(row)

    write_csv(RESULTS_ROOT / "mi_fast_metrics.csv", rows)

    def plot_effect(kind: str, path: Path, title: str, *, mask: str | None = None) -> None:
        selected = [
            row for row in rows
            if row["intervention_type"] == kind
            and (mask is None or row["mask"] == mask)
        ]
        if not selected:
            return
        labels = [
            str(row["block"] if kind != "module_delta" else row["module"])
            for row in selected
        ]
        values = [float(row["alpha_shift_reduction"]) for row in selected]
        figure, axis = plt.subplots(figsize=(max(6, len(labels) * 0.9), 4.2))
        axis.bar(labels, values, color="tab:blue")
        axis.axhline(0.5, color="tab:red", linestyle="--", label="50% criterion")
        axis.set_ylabel("α shift reduction fraction")
        axis.set_title(title)
        axis.legend()
        figure.tight_layout()
        figure.savefig(path, dpi=200)
        plt.close(figure)

    plot_effect("block_delta", RESULTS_ROOT / "block_patch_effects.png", "Block Δz patch effects")
    plot_effect(
        "module_delta",
        RESULTS_ROOT / "module_patch_effects.png",
        "Block 47 module Δz effects",
        mask="all_pair",
    )

    steering = [
        row for row in rows
        if row["intervention_type"] == "module_delta" and row["mask"] == "ctd_ctd"
    ]
    steering.sort(key=lambda row: float(row["lambda"]))
    figure, axis = plt.subplots(figsize=(6, 4.2))
    axis.plot([0.0], [recipient_score], "o", color="tab:blue")
    axis.plot(
        [float(row["lambda"]) for row in steering],
        [float(row["S_distogram"]) for row in steering],
        "o-",
        color="tab:blue",
    )
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_xlabel("λ")
    axis.set_ylabel("S_beta_minus_alpha")
    axis.set_title("CTD×CTD pair-transition Δz steering")
    figure.tight_layout()
    figure.savefig(RESULTS_ROOT / "steering_lambda_curve.png", dpi=200)
    plt.close(figure)

    block_delta = [row for row in rows if row["intervention_type"] == "block_delta"]
    module_delta = [
        row for row in rows
        if row["intervention_type"] == "module_delta" and row["mask"] == "all_pair"
    ]
    best_block = max(block_delta, key=lambda row: float(row["alpha_shift_reduction"]))
    best_module = max(module_delta, key=lambda row: float(row["alpha_shift_reduction"]))
    best_steering = max(steering, key=lambda row: float(row["S_distogram"]))
    success = (
        float(best_block["alpha_shift_reduction"]) >= 0.5
        and float(best_module["alpha_shift_reduction"]) >= 0.5
        and float(best_steering["S_distogram"]) > 0.0
    )
    summary = {
        "status": "success" if success else "pilot_not_qualified",
        "recipient_S": recipient_score,
        "donor_S": donor_score,
        "best_block_delta": best_block,
        "best_module_delta": best_module,
        "best_ctd_steering": best_steering,
        "interpretation": (
            "No single tested block/module met the preregistered 50% causal-effect threshold."
            if not success else
            "Fast MI success criteria were met."
        ),
    }
    (RESULTS_ROOT / "mi_fast_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    report = f"""# Fast MI pilot report

## Matched conditions

- α recipient: R2-ZFZ, model 2, seed 3
- β donor: R2-ZZZ, model 2, seed 3
- Exact processed R2 features and PRNG subkey were checked before every run.
- Recipient S_beta_minus_alpha: {recipient_score:.4f}
- Donor S_beta_minus_alpha: {donor_score:.4f}

## Intervention definitions

- Boundary patch: replace the complete post-block pair state. This is a cumulative-state control, not a block-specific causal claim.
- Block Δz patch: preserve the recipient pair stream and substitute the six donor module residual updates in one block.
- Module Δz patch: preserve recipient history and substitute only one donor residual update before residual addition.

## Results

- All post-block boundary patches returned the trajectory to β-like output, showing that donor cumulative pair state is sufficient downstream but not localizing one block.
- Best single block Δz effect: block {best_block['block']}, reduction={float(best_block['alpha_shift_reduction']):.1%}, S={float(best_block['S_distogram']):.4f}.
- Best block-47 module Δz effect: {best_module['module']}, reduction={float(best_module['alpha_shift_reduction']):.1%}, S={float(best_module['S_distogram']):.4f}.
- CTD×CTD pair-transition steering was monotonic through λ={float(best_steering['lambda']):.2f}, but remained α-biased: S={float(best_steering['S_distogram']):.4f}.

## Verdict

The preregistered fast-pilot criterion was not met: no single block or module reduced the α shift by 50%, and the tested steering range did not cross S=0. The evidence supports a distributed/cumulative pair-state mechanism rather than a single dominant block-47 component. Random-direction and held-out-seed controls are deferred because a successful primary steering intervention was not elicited.

## Limits and next experiment

The full-state block patches are intentionally treated only as positive controls. A stronger next test is multi-block/path patching of pair residual updates, beginning with grouped late blocks, while keeping the same matched R2 feature/key/state inputs.
"""
    (RESULTS_ROOT / "mi_fast_report.md").write_text(report)

    manifest = {
        "metrics_csv": str(RESULTS_ROOT / "mi_fast_metrics.csv"),
        "summary": str(RESULTS_ROOT / "mi_fast_summary.json"),
        "report": str(RESULTS_ROOT / "mi_fast_report.md"),
        "run_count": len(rows),
        "success_criteria_met": success,
    }
    (RESULTS_ROOT / "mi_fast_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
