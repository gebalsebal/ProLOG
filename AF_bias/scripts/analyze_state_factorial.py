#!/usr/bin/env python3
"""Analyze matched 2x2x2 AF2 recycling-state interventions."""

from __future__ import annotations

import csv
import json
from itertools import combinations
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
from analyze_contacts import upper_values
from paths import RESULTS_ROOT, ensure_results_root


FACTORIAL = RESULTS_ROOT / "state_factorial"
STATE_NAMES = ("prev_pos", "prev_pair", "prev_msa_first_row")
SHORT_NAMES = {
    "prev_pos": "pos",
    "prev_pair": "pair",
    "prev_msa_first_row": "msa",
}


def contact_probability(directory: Path) -> np.ndarray:
    logits = np.load(directory / "distogram_logits.npy").astype(float)
    edges = np.load(directory / "distogram_bin_edges.npy").astype(float)
    bins = np.append(0.0, edges)
    return softmax(logits)[..., bins < 8.0].sum(axis=-1)


def geometry_qc(residues: dict[int, object]) -> dict[str, float | int]:
    cn_lengths = []
    ca_lengths = []
    for index in range(1, len(QUERY)):
        if index not in residues or index + 1 not in residues:
            continue
        cn_lengths.append(float(np.linalg.norm(residues[index]["C"].coord - residues[index + 1]["N"].coord)))
        ca_lengths.append(float(np.linalg.norm(residues[index]["CA"].coord - residues[index + 1]["CA"].coord)))
    cn = np.asarray(cn_lengths)
    ca = np.asarray(ca_lengths)
    cn_outliers = (cn < 1.1) | (cn > 1.5)
    ca_outliers = (ca < 3.3) | (ca > 4.3)
    return {
        "peptide_cn_outlier_count": int(cn_outliers.sum()),
        "peptide_cn_outlier_fraction": float(cn_outliers.mean()),
        "consecutive_ca_outlier_count": int(ca_outliers.sum()),
        "consecutive_ca_outlier_fraction": float(ca_outliers.mean()),
    }


def condition_code(sources: dict[str, str]) -> str:
    return "".join(sources[name] for name in STATE_NAMES)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def factorial_effect(
    values: dict[tuple[int, int, int], float],
    selected: tuple[int, ...],
) -> float:
    """Balanced factorial contrast on alpha_bias; positive means alpha shift."""
    effect = 0.0
    for bits, value in values.items():
        sign = np.prod([1.0 if bits[index] else -1.0 for index in selected])
        effect += float(sign) * value
    return effect / (2 ** (3 - len(selected)))


def main() -> None:
    ensure_results_root()
    fragments = FACTORIAL / "analysis_fragments"
    fragments.mkdir(parents=True, exist_ok=True)
    refs = {
        "2OUG": structure_residues(ROOT / "data/references/2OUG_C.cif", "C"),
        "6C6S": structure_residues(ROOT / "data/references/6C6S_D.cif", "D"),
    }
    for name, residues in refs.items():
        write_ca_fragment(fragments / f"{name}_common_ctd.pdb", residues, COMMON_CTD)

    mask_root = RESULTS_ROOT / "contact_masks"
    masks = {
        "ctd_alpha": np.load(mask_root / "alpha_unique_ctd_internal_contacts.npy"),
        "ctd_beta": np.load(mask_root / "beta_unique_ctd_internal_contacts.npy"),
        "interface_alpha": np.load(mask_root / "alpha_unique_ntd_ctd_interface_contacts.npy"),
        "interface_beta": np.load(mask_root / "beta_unique_ntd_ctd_interface_contacts.npy"),
        "pseudo_beta_ctd_alpha": np.load(
            mask_root / "pseudo_beta_alpha_unique_ctd_internal_contacts.npy"
        ),
        "pseudo_beta_ctd_beta": np.load(
            mask_root / "pseudo_beta_beta_unique_ctd_internal_contacts.npy"
        ),
    }

    rows: list[dict[str, object]] = []
    donor_mask = np.array([amino_acid != "P" for amino_acid in QUERY])
    for recycle in (1, 2):
        for manifest_path in sorted((FACTORIAL / f"R{recycle}").glob("*/manifest.json")):
            directory = manifest_path.parent
            manifest = json.loads(manifest_path.read_text())
            sources = manifest["state_sources"]
            probability = contact_probability(directory)
            ctd_beta = upper_values(probability, masks["ctd_beta"])
            ctd_alpha = upper_values(probability, masks["ctd_alpha"])
            interface_beta = upper_values(probability, masks["interface_beta"])
            interface_alpha = upper_values(probability, masks["interface_alpha"])
            pseudo_beta_ctd_beta = upper_values(probability, masks["pseudo_beta_ctd_beta"])
            pseudo_beta_ctd_alpha = upper_values(probability, masks["pseudo_beta_ctd_alpha"])

            pdb = directory / "unrelaxed.pdb"
            predicted = structure_residues(pdb, "A")
            row: dict[str, object] = {
                "target_recycle": recycle,
                "condition": manifest["condition"],
                "condition_code": condition_code(sources),
                "prev_pos": sources["prev_pos"],
                "prev_pair": sources["prev_pair"],
                "prev_msa_first_row": sources["prev_msa_first_row"],
                "ctd_beta_unique_contact_score": float(ctd_beta.mean()),
                "ctd_alpha_unique_contact_score": float(ctd_alpha.mean()),
                "ctd_delta_contact": float(ctd_beta.mean() - ctd_alpha.mean()),
                "ctd_alpha_bias": float(ctd_alpha.mean() - ctd_beta.mean()),
                "interface_delta_contact": float(interface_beta.mean() - interface_alpha.mean()),
                "pseudo_beta_ctd_delta_contact": float(
                    pseudo_beta_ctd_beta.mean() - pseudo_beta_ctd_alpha.mean()
                ),
                "mean_plddt": manifest["metrics"]["mean_plddt"],
                "ptm": manifest["metrics"]["ptm"],
                "average_ctd_plddt": float(np.load(directory / "plddt.npy")[114:162].mean()),
            }

            predicted_backbone = coordinates(predicted, COMMON_CTD, BACKBONE)
            predicted_fragment = fragments / f"R{recycle}_{row['condition_code']}_common_ctd.pdb"
            write_ca_fragment(predicted_fragment, predicted, COMMON_CTD)
            for reference_name, reference_residues in refs.items():
                reference_backbone = coordinates(reference_residues, COMMON_CTD, BACKBONE)
                _, _, rmsd = kabsch(predicted_backbone, reference_backbone)
                row[f"ctd_backbone_rmsd_to_{reference_name}"] = rmsd
                tm = tmalign(
                    predicted_fragment,
                    fragments / f"{reference_name}_common_ctd.pdb",
                )
                row[f"ctd_tm_score_to_{reference_name}"] = tm[
                    "tm_score_normalized_by_reference"
                ]

            full_backbone = np.array(
                [[predicted[index][atom].coord for atom in BACKBONE] for index in range(1, 163)],
                dtype=float,
            )
            dssp_indices = np.argmax(pydssp_assign(full_backbone, donor_mask=donor_mask), axis=-1)
            ctd_dssp = dssp_indices[114:162]
            row["dssp_alpha_helix_fraction"] = float(np.mean(ctd_dssp == 1))
            row["dssp_beta_sheet_fraction"] = float(np.mean(ctd_dssp == 2))
            row["dssp_loop_fraction"] = float(np.mean(ctd_dssp == 0))
            row.update(geometry_qc(predicted))
            row["classification"] = classify(row)  # type: ignore[arg-type]
            row["output_directory"] = str(directory.relative_to(RESULTS_ROOT))
            rows.append(row)

    # Normalize every condition between its matched ZZZ and FFF endpoints.
    for recycle in (1, 2):
        subset = [row for row in rows if row["target_recycle"] == recycle]
        by_code = {str(row["condition_code"]): row for row in subset}
        zzz = float(by_code["ZZZ"]["ctd_delta_contact"])
        fff = float(by_code["FFF"]["ctd_delta_contact"])
        denominator = zzz - fff
        if denominator <= 0:
            raise AssertionError(f"R{recycle}: endpoints do not define a beta-to-alpha shift")
        for row in subset:
            row["alpha_recovery_fraction"] = (
                zzz - float(row["ctd_delta_contact"])
            ) / denominator

    code_order = {code: index for index, code in enumerate(
        ("ZZZ", "FZZ", "ZFZ", "ZZF", "FFZ", "FZF", "ZFF", "FFF")
    )}
    rows.sort(key=lambda row: (
        int(row["target_recycle"]),
        code_order[str(row["condition_code"])],
    ))
    write_csv(RESULTS_ROOT / "state_factorial_metrics.csv", rows)

    effects: list[dict[str, object]] = []
    for recycle in (1, 2):
        subset = [row for row in rows if row["target_recycle"] == recycle]
        values = {
            tuple(1 if row[name] == "F" else 0 for name in STATE_NAMES): float(row["ctd_alpha_bias"])
            for row in subset
        }
        by_code = {str(row["condition_code"]): row for row in subset}
        for order in (1, 2, 3):
            for selected in combinations(range(3), order):
                labels = [SHORT_NAMES[STATE_NAMES[index]] for index in selected]
                effects.append({
                    "target_recycle": recycle,
                    "effect": "×".join(labels),
                    "order": order,
                    "alpha_bias_factorial_effect": factorial_effect(values, selected),
                    "interpretation": "positive values shift the distogram toward alpha-specific CTD contacts",
                })
        for index, state_name in enumerate(STATE_NAMES):
            sufficient_code = ["Z", "Z", "Z"]
            sufficient_code[index] = "F"
            necessary_code = ["F", "F", "F"]
            necessary_code[index] = "Z"
            effects.append({
                "target_recycle": recycle,
                "effect": f"{SHORT_NAMES[state_name]}_candidate_summary",
                "order": 0,
                "alpha_bias_factorial_effect": "",
                "interpretation": json.dumps({
                    "sufficiency_condition": "".join(sufficient_code),
                    "sufficiency_alpha_recovery": by_code["".join(sufficient_code)]["alpha_recovery_fraction"],
                    "sufficiency_classification": by_code["".join(sufficient_code)]["classification"],
                    "necessity_ablation_condition": "".join(necessary_code),
                    "necessity_remaining_alpha_recovery": by_code["".join(necessary_code)]["alpha_recovery_fraction"],
                    "necessity_ablation_classification": by_code["".join(necessary_code)]["classification"],
                }),
            })
    write_csv(RESULTS_ROOT / "state_factorial_effects.csv", effects)

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    codes = ["ZZZ", "FZZ", "ZFZ", "ZZF", "FFZ", "FZF", "ZFF", "FFF"]
    for axis, recycle in zip(axes, (1, 2)):
        by_code = {
            str(row["condition_code"]): row
            for row in rows
            if row["target_recycle"] == recycle
        }
        values = [float(by_code[code]["ctd_delta_contact"]) for code in codes]
        colors = ["tab:blue" if value > 0 else "tab:orange" for value in values]
        axis.bar(codes, values, color=colors)
        axis.axhline(0, color="black", linewidth=0.8)
        axis.set_title(f"R{recycle} state interventions")
        axis.set_xlabel("prev_pos / prev_pair / prev_msa (Z or F)")
        axis.tick_params(axis="x", rotation=45)
        axis.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("CTD S_beta-alpha")
    figure.tight_layout()
    figure.savefig(RESULTS_ROOT / "state_factorial_contact_scores.png", dpi=220)
    plt.close(figure)

    summaries: dict[str, object] = {
        "experiment": "single-model single-seed exploratory state-factorial",
        "model": "alphafold2_ptm_model_2",
        "seed": 3,
        "candidate_thresholds_post_hoc": {
            "sufficiency": "alpha-like and alpha_recovery_fraction >= 0.8",
            "necessity": "ablation is not alpha-like and remaining alpha_recovery_fraction <= 0.5",
            "warning": "Continuous effects are primary; thresholds are exploratory and require multi-seed confirmation.",
        },
        "recycles": {},
    }
    for recycle in (1, 2):
        by_code = {
            str(row["condition_code"]): row
            for row in rows
            if row["target_recycle"] == recycle
        }
        recycle_effects = {
            str(row["effect"]): float(row["alpha_bias_factorial_effect"])
            for row in effects
            if row["target_recycle"] == recycle and row["order"] == 1
        }
        endpoint_span = (
            float(by_code["ZZZ"]["ctd_delta_contact"])
            - float(by_code["FFF"]["ctd_delta_contact"])
        )
        pair_only = by_code["ZFZ"]
        pair_ablation = by_code["FZF"]
        pair_msa = by_code["ZFF"]
        pair_msa_ablation = by_code["FZZ"]
        summaries["recycles"][f"R{recycle}"] = {  # type: ignore[index]
            "endpoint_ctd_delta_ZZZ": float(by_code["ZZZ"]["ctd_delta_contact"]),
            "endpoint_ctd_delta_FFF": float(by_code["FFF"]["ctd_delta_contact"]),
            "endpoint_alpha_shift": endpoint_span,
            "balanced_main_effects_on_alpha_bias": recycle_effects,
            "pair_main_effect_fraction_of_endpoint_shift": recycle_effects["pair"] / endpoint_span,
            "pair_only": {
                "alpha_recovery_fraction": pair_only["alpha_recovery_fraction"],
                "classification": pair_only["classification"],
                "average_ctd_plddt": pair_only["average_ctd_plddt"],
            },
            "pair_ablation": {
                "alpha_recovery_fraction": pair_ablation["alpha_recovery_fraction"],
                "classification": pair_ablation["classification"],
                "average_ctd_plddt": pair_ablation["average_ctd_plddt"],
            },
            "pair_plus_msa": {
                "alpha_recovery_fraction": pair_msa["alpha_recovery_fraction"],
                "classification": pair_msa["classification"],
                "average_ctd_plddt": pair_msa["average_ctd_plddt"],
            },
            "pair_plus_msa_ablation": {
                "alpha_recovery_fraction": pair_msa_ablation["alpha_recovery_fraction"],
                "classification": pair_msa_ablation["classification"],
                "average_ctd_plddt": pair_msa_ablation["average_ctd_plddt"],
            },
            "pair_sufficiency_candidate": (
                pair_only["classification"] == "alpha-like"
                and float(pair_only["alpha_recovery_fraction"]) >= 0.8
            ),
            "pair_necessity_candidate": (
                pair_ablation["classification"] != "alpha-like"
                and float(pair_ablation["alpha_recovery_fraction"]) <= 0.5
            ),
            "pair_plus_msa_joint_sufficiency_candidate": (
                pair_msa["classification"] == "alpha-like"
                and float(pair_msa["alpha_recovery_fraction"]) >= 0.8
            ),
            "pair_plus_msa_joint_necessity_candidate": (
                pair_msa_ablation["classification"] != "alpha-like"
                and float(pair_msa_ablation["alpha_recovery_fraction"]) <= 0.5
            ),
        }
    (RESULTS_ROOT / "state_factorial_summary.json").write_text(
        json.dumps(summaries, indent=2) + "\n"
    )

    report_lines = [
        "# AF2 RfaH recycling-state factorial analysis",
        "",
        "Positive CTD S_beta-alpha is beta-biased; negative is alpha-biased.",
        "F is the exact full-trajectory state and Z is the canonical zero state.",
        "",
    ]
    for recycle in (1, 2):
        report_lines.extend((
            f"## R{recycle}",
            "",
            "| condition | S_beta-alpha | recovery | CTD pLDDT | class |",
            "|---|---:|---:|---:|---|",
        ))
        for row in [row for row in rows if row["target_recycle"] == recycle]:
            report_lines.append(
                f"| {row['condition_code']} | {float(row['ctd_delta_contact']):.6f} | "
                f"{float(row['alpha_recovery_fraction']):.3f} | "
                f"{float(row['average_ctd_plddt']):.1f} | {row['classification']} |"
            )
        report_lines.append("")
    report_lines.extend((
        "## Exploratory interpretation",
        "",
        "- R1: prev_pair removal abolishes the alpha shift, but prev_pair alone has only partial contact recovery; prev_pair + prev_msa_first_row gives the robust early alpha shift.",
        "- R2: prev_pair alone reproduces essentially the full alpha shift, while removing prev_pair abolishes most of it.",
        "- prev_pos is not necessary at either pass; removing it preserves the alpha-like endpoint.",
        "- These are model_2/seed_3 candidate conclusions, not multi-seed necessity/sufficiency claims.",
        "",
    ))
    (RESULTS_ROOT / "state_factorial_report.md").write_text("\n".join(report_lines) + "\n")


if __name__ == "__main__":
    main()
