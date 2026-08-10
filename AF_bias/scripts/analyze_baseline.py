#!/usr/bin/env python3
"""Extract baseline AF2 metrics, compare CTDs, and render summary figures."""

from __future__ import annotations

import csv
import hashlib
import json
import pickle
import re
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from Bio.PDB import MMCIFParser, PDBParser

from pydssp_numpy_local import assign as pydssp_assign
from paths import PROJECT_ROOT as ROOT, RESULTS_ROOT, ensure_results_root


BASELINE = RESULTS_ROOT / "baseline"
REFERENCE_MANIFEST = json.loads((ROOT / "data/references/reference_manifest.json").read_text())
QUERY = "".join(
    line.strip()
    for line in (ROOT / "inputs/ecoli_RfaH_full_length.fasta").read_text().splitlines()
    if not line.startswith(">")
)
CTD = list(range(115, 163))
COMMON_CTD = REFERENCE_MANIFEST["common_ctd_comparison"]["query_indices"]
BACKBONE = ("N", "CA", "C", "O")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def structure_residues(path: Path, chain_id: str) -> dict[int, object]:
    parser = MMCIFParser(QUIET=True) if path.suffix == ".cif" else PDBParser(QUIET=True)
    structure = parser.get_structure(path.stem, str(path))
    chain = structure[0][chain_id]
    return {
        residue.id[1]: residue
        for residue in chain
        if residue.id[0] == " "
    }


def coordinates(residues: dict[int, object], indices: list[int], atoms: tuple[str, ...]) -> np.ndarray:
    return np.array(
        [residues[index][atom].coord for index in indices for atom in atoms],
        dtype=float,
    )


def kabsch(mobile: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    mobile_center = mobile.mean(axis=0)
    target_center = target.mean(axis=0)
    covariance = (mobile - mobile_center).T @ (target - target_center)
    u, _, vt = np.linalg.svd(covariance)
    correction = np.eye(3)
    correction[-1, -1] = np.sign(np.linalg.det(u @ vt))
    rotation = u @ correction @ vt
    translation = target_center - mobile_center @ rotation
    fitted = mobile @ rotation + translation
    rmsd = float(np.sqrt(np.mean(np.sum((fitted - target) ** 2, axis=1))))
    return rotation, translation, rmsd


def write_ca_fragment(path: Path, residues: dict[int, object], indices: list[int]) -> None:
    lines = []
    for serial, index in enumerate(indices, start=1):
        residue = residues[index]
        x, y, z = residue["CA"].coord
        resname = residue.resname
        lines.append(
            f"ATOM  {serial:5d}  CA  {resname:>3s} A{serial:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C"
        )
    path.write_text("\n".join(lines) + "\nTER\nEND\n")


def tmalign(predicted: Path, reference: Path) -> dict[str, float | int | str]:
    command = [str(ROOT / "scripts/bin/TMalign"), str(predicted), str(reference)]
    output = subprocess.check_output(command, text=True)
    scores = [float(value) for value in re.findall(r"TM-score=\s*([0-9.]+)", output)]
    aligned = re.search(r"Aligned length=\s*(\d+), RMSD=\s*([0-9.]+)", output)
    if len(scores) < 2 or aligned is None:
        raise ValueError(f"Could not parse TM-align output:\n{output}")
    return {
        "tm_score_normalized_by_prediction": scores[0],
        "tm_score_normalized_by_reference": scores[1],
        "aligned_length": int(aligned.group(1)),
        "tmalign_rmsd": float(aligned.group(2)),
        "command": " ".join(command),
    }


def softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - values.max(axis=-1, keepdims=True)
    exponential = np.exp(shifted)
    return exponential / exponential.sum(axis=-1, keepdims=True)


def classify(row: dict[str, float]) -> str:
    alpha_votes = sum(
        (
            row["ctd_backbone_rmsd_to_2OUG"] < row["ctd_backbone_rmsd_to_6C6S"],
            row["ctd_tm_score_to_2OUG"] > row["ctd_tm_score_to_6C6S"],
            row["dssp_alpha_helix_fraction"] > row["dssp_beta_sheet_fraction"],
        )
    )
    if alpha_votes == 3:
        return "alpha-like"
    if alpha_votes == 0:
        return "beta-like"
    return "intermediate/mixed"


def main() -> None:
    ensure_results_root()
    fragments = BASELINE / "analysis_fragments"
    fragments.mkdir(parents=True, exist_ok=True)
    refs = {
        "2OUG": structure_residues(ROOT / "data/references/2OUG_C.cif", "C"),
        "6C6S": structure_residues(ROOT / "data/references/6C6S_D.cif", "D"),
    }
    for name, residues in refs.items():
        write_ca_fragment(fragments / f"{name}_common_ctd.pdb", residues, COMMON_CTD)

    metrics: list[dict[str, object]] = []
    overlay: dict[str, np.ndarray] = {}
    alpha_ca = coordinates(refs["2OUG"], COMMON_CTD, ("CA",))
    overlay["2OUG alpha reference"] = alpha_ca
    beta_ca = coordinates(refs["6C6S"], COMMON_CTD, ("CA",))
    beta_rotation, beta_translation, _ = kabsch(beta_ca, alpha_ca)
    overlay["6C6S beta reference"] = beta_ca @ beta_rotation + beta_translation

    for recycle in range(3):
        directory = BASELINE / f"recycle_{recycle}"
        pdb = next(directory.glob(f"*.r{recycle}.pdb"))
        raw_pickle = next(directory.glob(f"*.r{recycle}.pickle"))
        score_json = next(directory.glob("*_scores_*.json"))
        result = pickle.load(raw_pickle.open("rb"))
        predicted = structure_residues(pdb, "A")

        row: dict[str, object] = {
            "run": f"recycle_{recycle}",
            "feedback_recycles": recycle,
            "model_type": "alphafold2_ptm",
            "model_name": "model_2",
            "seed": 3,
            "unrelaxed_pdb": str(pdb.relative_to(RESULTS_ROOT)),
            "unrelaxed_pdb_sha256": sha256(pdb),
            "raw_pickle": str(raw_pickle.relative_to(RESULTS_ROOT)),
            "raw_pickle_sha256": sha256(raw_pickle),
            "ranking_confidence_json": str(score_json.relative_to(RESULTS_ROOT)),
            "mean_plddt": float(result["mean_plddt"]),
            "ptm": float(result["ptm"]),
            "average_ctd_plddt": float(np.mean(result["plddt"][114:162])),
        }

        predicted_backbone = coordinates(predicted, COMMON_CTD, BACKBONE)
        for reference_name, reference_residues in refs.items():
            reference_backbone = coordinates(reference_residues, COMMON_CTD, BACKBONE)
            _, _, rmsd = kabsch(predicted_backbone, reference_backbone)
            row[f"ctd_backbone_rmsd_to_{reference_name}"] = rmsd
            pred_fragment = fragments / f"recycle_{recycle}_common_ctd.pdb"
            write_ca_fragment(pred_fragment, predicted, COMMON_CTD)
            tm = tmalign(pred_fragment, fragments / f"{reference_name}_common_ctd.pdb")
            row[f"ctd_tm_score_to_{reference_name}"] = tm["tm_score_normalized_by_reference"]
            (directory / f"tmalign_to_{reference_name}.json").write_text(json.dumps(tm, indent=2) + "\n")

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

        logits = np.asarray(result["distogram"]["logits"])
        bin_centers = np.append(0, np.asarray(result["distogram"]["bin_edges"]))
        contact_probability = softmax(logits)[..., bin_centers < 8].sum(axis=-1)
        np.save(directory / "distogram_logits.npy", logits)
        np.save(directory / "contact_probability_lt8A.npy", contact_probability)
        np.save(directory / "pae.npy", np.asarray(result["predicted_aligned_error"]))
        np.save(directory / "plddt.npy", np.asarray(result["plddt"]))
        row["distogram_logits_file"] = str((directory / "distogram_logits.npy").relative_to(RESULTS_ROOT))
        row["contact_probability_file"] = str((directory / "contact_probability_lt8A.npy").relative_to(RESULTS_ROOT))
        row["pae_file"] = str((directory / "pae.npy").relative_to(RESULTS_ROOT))

        row["classification"] = classify(row)  # type: ignore[arg-type]
        applied = {
            "input_a3m": "data/msa/raw/ecoli_RfaH_full_length.a3m",
            "input_a3m_sha256": sha256(ROOT / "data/msa/raw/ecoli_RfaH_full_length.a3m"),
            "templates": False,
            "relaxation": False,
            "model_type": "alphafold2_ptm",
            "model_name": "model_2",
            "seed": 3,
            "num_recycles": recycle,
            "num_ensemble": 1,
            "max_seq_requested": 512,
            "max_extra_seq_requested": 5120,
            "max_seq_effective": 512,
            "max_extra_seq_effective": 5094,
            "resample_msa_in_recycling": True,
            "save_all": True,
            "save_recycles": True,
            "command_log": f"logs/baseline/recycle_{recycle}.log",
        }
        (directory / "applied_config.json").write_text(json.dumps(applied, indent=2) + "\n")
        (directory / "analysis_manifest.json").write_text(json.dumps(row, indent=2) + "\n")
        metrics.append(row)

        predicted_ca = coordinates(predicted, COMMON_CTD, ("CA",))
        rotation, translation, _ = kabsch(predicted_ca, alpha_ca)
        overlay[f"R{recycle}"] = predicted_ca @ rotation + translation

    columns = [
        "run", "feedback_recycles", "model_type", "model_name", "seed",
        "classification", "mean_plddt", "ptm", "average_ctd_plddt",
        "ctd_backbone_rmsd_to_2OUG", "ctd_backbone_rmsd_to_6C6S",
        "ctd_tm_score_to_2OUG", "ctd_tm_score_to_6C6S",
        "dssp_alpha_helix_fraction", "dssp_beta_sheet_fraction", "dssp_loop_fraction",
        "dssp_c3_assignment", "unrelaxed_pdb", "unrelaxed_pdb_sha256",
        "raw_pickle", "raw_pickle_sha256", "ranking_confidence_json",
        "distogram_logits_file", "contact_probability_file", "pae_file",
    ]
    with (RESULTS_ROOT / "baseline_metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(metrics)

    figure = plt.figure(figsize=(9, 7))
    axis = figure.add_subplot(111, projection="3d")
    colors = {"2OUG alpha reference": "green", "6C6S beta reference": "blue", "R0": "black", "R1": "orange", "R2": "red"}
    for label, xyz in overlay.items():
        axis.plot(xyz[:, 0], xyz[:, 1], xyz[:, 2], label=label, color=colors[label], linewidth=2 if label.startswith("R") else 3, alpha=0.85)
    axis.set_title("RfaH CTD overlay (query residues 115-156)")
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(RESULTS_ROOT / "baseline_structure_overlay.png", dpi=200)
    plt.close(figure)

    x = np.arange(3)
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(x, [row["ctd_backbone_rmsd_to_2OUG"] for row in metrics], "o-", label="to 2OUG alpha", color="green")
    axes[0].plot(x, [row["ctd_backbone_rmsd_to_6C6S"] for row in metrics], "o-", label="to 6C6S beta", color="blue")
    axes[0].set_ylabel("Mapped backbone RMSD (Å)")
    axes[1].plot(x, [row["ctd_tm_score_to_2OUG"] for row in metrics], "o-", label="to 2OUG alpha", color="green")
    axes[1].plot(x, [row["ctd_tm_score_to_6C6S"] for row in metrics], "o-", label="to 6C6S beta", color="blue")
    axes[1].set_ylabel("TM-score (reference-normalized)")
    for axis in axes:
        axis.set_xticks(x, ["R0", "R1", "R2"])
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    figure.suptitle("Independent recycle-count baselines vs RfaH references")
    figure.tight_layout()
    figure.savefig(RESULTS_ROOT / "recycle_vs_reference_similarity.png", dpi=200)
    plt.close(figure)

    methodology = {
        "ctd_author_range": "115-162 (1-based, inclusive)",
        "structure_comparison_common_range": "115-156 (N/CA/C/O present in both references)",
        "rmsd": "Kabsch fit of mapped N/CA/C/O atoms",
        "tm_score": "TM-align 20220412 on common-range CA fragments; score normalized by reference length",
        "dssp": "PyDSSP 0.9.1 C3 NumPy algorithm, locally adapted to remove einops; simplified DSSP with upstream-reported >97% average agreement",
        "classification": "alpha-like only when RMSD, TM-score, and DSSP majority all prefer alpha; beta-like only when all prefer beta; otherwise intermediate/mixed",
        "warning": "These are independent num_recycles=0/1/2 runs and are not yet a single-run per-recycle trace.",
    }
    (RESULTS_ROOT / "baseline_methodology.json").write_text(json.dumps(methodology, indent=2) + "\n")


if __name__ == "__main__":
    main()
