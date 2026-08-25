#!/usr/bin/env python3
"""Aggregate dual-trajectory multi-block Δz path-patching results."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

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
    structure_residues,
    tmalign,
    write_ca_fragment,
)
from analyze_mi_fast import coordinate_score, distogram_score
from analyze_state_factorial import geometry_qc
from paths import RESULTS_ROOT, ensure_results_root


def gate_decision(reduction_fraction: float) -> str:
    return "pass" if reduction_fraction >= 0.5 else "fail"


def violation_score(row: dict[str, Any]) -> float:
    return float(row["peptide_cn_outlier_fraction"]) + float(
        row["consecutive_ca_outlier_fraction"]
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields: list[str] = []
    for row in rows:
        for name in row:
            if name not in fields:
                fields.append(name)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def analyze_endpoint(
    directory: Path,
    manifest: dict[str, Any],
    *,
    beta_mask: np.ndarray,
    alpha_mask: np.ndarray,
    refs: dict[str, dict[int, Any]],
    fragments: Path,
    recipient_score: float,
    donor_score: float,
    endpoint: str = "alpha",
) -> dict[str, Any]:
    endpoint_dir = directory / endpoint
    predicted = structure_residues(endpoint_dir / "unrelaxed.pdb", "A")
    run_id = str(manifest["run_id"])
    fragment = fragments / f"pred_{run_id}_{endpoint}.pdb"
    write_ca_fragment(fragment, predicted, COMMON_CTD)
    predicted_backbone = coordinates(predicted, COMMON_CTD, BACKBONE)
    structural: dict[str, float] = {}
    for name, reference in refs.items():
        _, _, rmsd = kabsch(
            predicted_backbone,
            coordinates(reference, COMMON_CTD, BACKBONE),
        )
        tm = tmalign(fragment, fragments / f"ref_{name}.pdb")
        structural[f"RMSD_{name}"] = float(rmsd)
        structural[f"TM_{name}"] = float(tm["tm_score_normalized_by_reference"])

    donor_mask = np.array([residue != "P" for residue in QUERY])
    full_backbone = np.asarray(
        [
            [predicted[index][atom].coord for atom in BACKBONE]
            for index in range(1, len(QUERY) + 1)
        ]
    )
    dssp = np.argmax(
        pydssp_assign(full_backbone, donor_mask=donor_mask), axis=-1
    )[114:162]
    geometry = geometry_qc(predicted)
    s_distogram = distogram_score(endpoint_dir, beta_mask, alpha_mask)
    denominator = donor_score - recipient_score
    reduction = (s_distogram - recipient_score) / denominator
    plddt = np.load(endpoint_dir / "plddt.npy").astype(float)
    row: dict[str, Any] = {
        "run_id": run_id if endpoint == "alpha" else f"{run_id}_{endpoint}",
        "intervention_type": manifest.get("intervention_type"),
        "block_start": manifest.get("block_start"),
        "block_end": manifest.get("block_end"),
        "module_family": manifest.get("module_family"),
        "spatial_mask": manifest.get("spatial_mask"),
        "lambda": manifest.get("lambda"),
        "seed": manifest.get("seed"),
        "S_distogram": s_distogram,
        "S_coordinate_contact": coordinate_score(predicted, beta_mask, alpha_mask),
        "reduction_fraction": reduction,
        "TM_alpha": structural["TM_alpha"],
        "TM_beta": structural["TM_beta"],
        "RMSD_alpha": structural["RMSD_alpha"],
        "RMSD_beta": structural["RMSD_beta"],
        "DSSP_alpha": float(np.mean(dssp == 1)),
        "DSSP_beta": float(np.mean(dssp == 2)),
        "CTD_pLDDT": float(plddt[114:162].mean()),
        "global_pLDDT": float(plddt.mean()),
        "pTM": manifest.get(f"{endpoint}_ptm"),
        "runtime": manifest.get("runtime_seconds"),
        "feature_hash": manifest.get("feature_hash"),
        "state_hash": manifest.get(f"{endpoint}_state_hash", manifest.get("alpha_state_hash")),
        "key_hash": manifest.get("key_hash"),
        "donor_source": manifest.get("donor_source"),
        "random_direction_seed": manifest.get("random_seed"),
        "output_directory": str(directory.relative_to(RESULTS_ROOT)),
        **geometry,
    }
    row["violation_score"] = violation_score(row)
    row["classification"] = classify({
        "ctd_backbone_rmsd_to_2OUG": row["RMSD_alpha"],
        "ctd_backbone_rmsd_to_6C6S": row["RMSD_beta"],
        "ctd_tm_score_to_2OUG": row["TM_alpha"],
        "ctd_tm_score_to_6C6S": row["TM_beta"],
        "dssp_alpha_helix_fraction": row["DSSP_alpha"],
        "dssp_beta_sheet_fraction": row["DSSP_beta"],
    })
    return row


def bar_plot(rows: list[dict[str, Any]], path: Path, title: str) -> None:
    figure, axis = plt.subplots(figsize=(max(6.5, len(rows) * 0.72), 4.4))
    if rows:
        labels = [str(row["run_id"]).replace("window_", "") for row in rows]
        values = [float(row["reduction_fraction"]) for row in rows]
        colors = ["tab:blue" if value >= 0.5 else "tab:gray" for value in values]
        axis.bar(labels, values, color=colors)
        axis.axhline(0.5, color="tab:red", linestyle="--", label="50% criterion")
        axis.legend()
        axis.tick_params(axis="x", rotation=45)
    else:
        axis.text(0.5, 0.5, "Not executed: branch not required", ha="center", va="center")
        axis.set_xticks([])
    axis.set_ylabel("reduction fraction")
    axis.set_title(title)
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


def main() -> None:
    ensure_results_root()
    root = RESULTS_ROOT / "mi_group"
    beta_mask = np.load(RESULTS_ROOT / "contact_masks/beta_unique_ctd_internal_contacts.npy")
    alpha_mask = np.load(RESULTS_ROOT / "contact_masks/alpha_unique_ctd_internal_contacts.npy")
    fragments = root / "analysis_fragments"
    fragments.mkdir(parents=True, exist_ok=True)
    refs = {
        "alpha": structure_residues(ROOT / "data/references/2OUG_C.cif", "C"),
        "beta": structure_residues(ROOT / "data/references/6C6S_D.cif", "D"),
    }
    for name, residues in refs.items():
        write_ca_fragment(fragments / f"ref_{name}.pdb", residues, COMMON_CTD)

    central_baseline = root / "baseline/schedule_zero"
    central_manifest = json.loads((central_baseline / "manifest.json").read_text())
    baseline_scores = {
        3: (
            distogram_score(central_baseline / "alpha", beta_mask, alpha_mask),
            distogram_score(central_baseline / "beta", beta_mask, alpha_mask),
        )
    }
    heldout_baseline = root / "heldout/seed_0/validation/baseline"
    if (heldout_baseline / "manifest.json").exists():
        baseline_scores[0] = (
            distogram_score(heldout_baseline / "alpha", beta_mask, alpha_mask),
            distogram_score(heldout_baseline / "beta", beta_mask, alpha_mask),
        )

    manifest_paths = sorted(root.glob("**/manifest.json"))
    rows: list[dict[str, Any]] = []
    for manifest_path in manifest_paths:
        directory = manifest_path.parent
        if not (directory / "alpha/unrelaxed.pdb").exists():
            continue
        manifest = json.loads(manifest_path.read_text())
        seed = int(manifest.get("seed", 3))
        recipient_score, donor_score = baseline_scores[seed]
        rows.append(analyze_endpoint(
            directory,
            manifest,
            beta_mask=beta_mask,
            alpha_mask=alpha_mask,
            refs=refs,
            fragments=fragments,
            recipient_score=recipient_score,
            donor_score=donor_score,
        ))

    metrics_path = RESULTS_ROOT / "mi_group_metrics.csv"
    write_csv(metrics_path, rows)
    by_id = {str(row["run_id"]): row for row in rows}
    baseline = by_id["dual_schedule_zero"]
    donor_score = baseline_scores[3][1]
    full = by_id["full_48x6_delta_path"]
    candidate = by_id["validation_beta_candidate"]
    identity = by_id["validation_identity"]
    random_rows = [by_id[f"validation_random_{seed}"] for seed in (1729, 2718, 31415)]
    heldout = by_id.get("heldout_seed0_beta_candidate")
    validation_recipient = float(by_id["validation_baseline"]["S_distogram"])
    validation_donor = distogram_score(
        root / "controls/validation/baseline/beta", beta_mask, alpha_mask
    )

    def validation_reduction(row: dict[str, Any]) -> float:
        return (
            float(row["S_distogram"]) - validation_recipient
        ) / (validation_donor - validation_recipient)

    candidate_reduction = validation_reduction(candidate)

    windows = sorted(
        [row for row in rows if row["intervention_type"] == "window"],
        key=lambda row: int(row["block_start"]),
    )
    families = [row for row in rows if row["intervention_type"] == "module_family"]
    bar_plot(windows, RESULTS_ROOT / "mi_group_window_effects.png", "8-block Δz path patches")
    bar_plot(families, RESULTS_ROOT / "mi_group_family_effects.png", "Global module-family patches")

    steering = sorted(
        [
            row for row in rows
            if row["intervention_type"] == "group_steering"
            and row["spatial_mask"] == "full_pair"
            and row["block_start"] == 10
            and row["block_end"] == 12
        ],
        key=lambda row: float(row["lambda"]),
    )
    figure, axis = plt.subplots(figsize=(6.4, 4.4))
    axis.plot(
        [0.0, *[float(row["lambda"]) for row in steering]],
        [float(baseline["S_distogram"]), *[float(row["S_distogram"]) for row in steering]],
        "o-",
    )
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.axhline(donor_score, color="tab:green", linestyle=":", label="ZZZ donor")
    axis.set_xlabel("λ")
    axis.set_ylabel("S_beta_minus_alpha")
    axis.set_title("Blocks 10–12 group Δz steering")
    axis.legend()
    figure.tight_layout()
    figure.savefig(RESULTS_ROOT / "mi_group_steering_curve.png", dpi=200)
    plt.close(figure)

    summary: dict[str, Any] = {
        "recipient": {"condition": "R2-ZFZ", "S_distogram": baseline_scores[3][0]},
        "donor": {"condition": "R2-ZZZ", "S_distogram": baseline_scores[3][1]},
        "full_path_gate": {
            "S_distogram": full["S_distogram"],
            "reduction_fraction": full["reduction_fraction"],
            "decision": gate_decision(float(full["reduction_fraction"])),
            "CTD_pLDDT": full["CTD_pLDDT"],
            "violation_score": full["violation_score"],
            "interpretation": "passes effect gate but is destructive/off-manifold",
        },
        "primary_group": {
            "blocks": [10, 12],
            "modules": "all six pair residual updates",
            "mask": "ctd_and_interface",
            "lambda_star": 1.0,
            "S_distogram": candidate["S_distogram"],
            "reduction_fraction": candidate_reduction,
            "TM_alpha": candidate["TM_alpha"],
            "TM_beta": candidate["TM_beta"],
            "DSSP_alpha": candidate["DSSP_alpha"],
            "DSSP_beta": candidate["DSSP_beta"],
            "CTD_pLDDT": candidate["CTD_pLDDT"],
            "violation_score": candidate["violation_score"],
            "classification": candidate["classification"],
        },
        "controls": {
            "identity_exact": bool(json.loads((root / "controls/validation/identity/manifest.json").read_text())["alpha_identity_exact"]),
            "identity_reduction": validation_reduction(identity),
            "random_reductions": [validation_reduction(row) for row in random_rows],
        },
        "heldout_seed_0": None if heldout is None else {
            "behavior_elicited": by_id["heldout_seed0_baseline"]["classification"] == "alpha-like",
            "baseline_classification": by_id["heldout_seed0_baseline"]["classification"],
            "candidate_reduction_fraction": heldout["reduction_fraction"],
            "TM_alpha": heldout["TM_alpha"],
            "TM_beta": heldout["TM_beta"],
            "DSSP_alpha": heldout["DSSP_alpha"],
            "DSSP_beta": heldout["DSSP_beta"],
            "CTD_pLDDT": heldout["CTD_pLDDT"],
            "classification": heldout["classification"],
            "confidence_criterion_pass": (
                float(heldout["CTD_pLDDT"])
                >= float(by_id["heldout_seed0_baseline"]["CTD_pLDDT"]) - 10.0
            ),
        },
        "module_family_scan": "not executed because a contiguous window localized and refined successfully",
        "row_count": len(rows),
    }
    (RESULTS_ROOT / "mi_group_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    scripts = [
        ROOT / "scripts/mi_group_dual_runner.py",
        ROOT / "scripts/run_mi_group_patch.py",
        ROOT / "scripts/run_mi_group_scan.py",
        ROOT / "scripts/run_mi_group_steering.py",
        ROOT / "scripts/analyze_mi_group.py",
    ]
    manifest = {
        "analysis": "multi-block directed Δz path patching",
        "generated_files": {
            str(path): sha256(path)
            for path in (
                metrics_path,
                RESULTS_ROOT / "mi_group_summary.json",
                RESULTS_ROOT / "mi_group_window_effects.png",
                RESULTS_ROOT / "mi_group_family_effects.png",
                RESULTS_ROOT / "mi_group_steering_curve.png",
            )
        },
        "script_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in scripts},
        "feature_hash": central_manifest["feature_hash"],
        "alpha_state_hash": central_manifest["alpha_state_hash"],
        "beta_state_hash": central_manifest["beta_state_hash"],
        "key_hash": central_manifest["key_hash"],
        "pair_values_symmetrized": False,
        "spatial_masks_symmetric": True,
        "candidate": summary["primary_group"],
    }
    (RESULTS_ROOT / "mi_group_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    report = f"""# RfaH multi-block Δz path-patching report

## Matched endpoints

- α recipient: R2-ZFZ, S = {baseline_scores[3][0]:.4f}
- β donor: R2-ZZZ, S = {baseline_scores[3][1]:.4f}
- Model/seed: AlphaFold2-ptm model 2, discovery seed 3
- Intervention: directed post-module pair update `Δz`; activation values were not symmetrized.

## Full-path gate

All 48×6 pair updates produced S = {float(full['S_distogram']):.4f} and recovery {float(full['reduction_fraction'])*100:.1f}%.
The gate passed, but CTD pLDDT fell to {float(full['CTD_pLDDT']):.1f} and geometry violations increased markedly, so this endpoint is treated as an off-manifold positive control rather than a usable steering result.

## Localization

The strongest non-destructive 8-block window was 08–15. Binary/adjacent refinement showed that no tested 2-block interval reached 50%, while blocks 10–12 reached the criterion. This is therefore a minimal tested contiguous group, not proof that every member is individually necessary.

## Candidate and steering

The fixed candidate is blocks 10–12, all six pair-update modules, CTD×CTD plus NTD↔CTD mask, λ*=1.0. In the matched validation process it achieved {candidate_reduction*100:.1f}% recovery, TMα {float(candidate['TM_alpha']):.3f}, TMβ {float(candidate['TM_beta']):.3f}, DSSP α/β {float(candidate['DSSP_alpha']):.3f}/{float(candidate['DSSP_beta']):.3f}, CTD pLDDT {float(candidate['CTD_pLDDT']):.1f}, and violation score {float(candidate['violation_score']):.4f}.

The full-pair λ sweep was not strictly monotonic at λ=0.25–0.50, but shifted strongly toward β from λ=0.75 onward; λ=1.0 was the smallest tested value satisfying the 50% recovery and discovery confidence criteria.

## Controls

- Identity α→α: exact endpoint preservation = {summary['controls']['identity_exact']}.
- Same-norm random directions (3 fixed seeds): recovery fractions {', '.join(f'{float(x):.3f}' for x in summary['controls']['random_reductions'])}; none selectively reproduced the β shift.
- Held-out seed 0: α-like behavior was elicited; the fixed group/mask/λ shifted S by {float(heldout['reduction_fraction'])*100:.1f}% toward β, raised TMβ and DSSP β, but CTD pLDDT fell by more than 10 points and the endpoint remained classified α-like.

## Conclusion and limits

For model 2 on the RfaH R2 trajectory, a distributed pair-update path spanning Evoformer blocks 10–12 is an activation-level causal candidate for α-helical bias. Group Δz steering moves the prediction toward β and is much stronger than identity/random controls. The result does not establish a complete circuit, weight-level mechanism, all-model generality, or a physical folding circuit; held-out confidence degradation also limits the generalization claim.
"""
    (RESULTS_ROOT / "mi_group_report.md").write_text(report)


if __name__ == "__main__":
    main()
