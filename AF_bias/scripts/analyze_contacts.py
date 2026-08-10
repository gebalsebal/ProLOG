#!/usr/bin/env python3
"""Build state-specific RfaH reference contacts and score AF2 distograms."""

from __future__ import annotations

import csv
import hashlib
import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze_baseline import ROOT, softmax, structure_residues
from paths import RESULTS_ROOT, ensure_results_root


LENGTH = 162
CUTOFF_ANGSTROM = 8.0
MIN_SEQUENCE_SEPARATION = 4  # author code removes |i-j| <= 3
COMMON_CTD = set(range(115, 157))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def heavy_coordinates(residue: object) -> np.ndarray:
    return np.array(
        [atom.coord for atom in residue.get_atoms() if str(atom.element).upper() != "H"],
        dtype=float,
    )


def contact_mask(
    residues: dict[int, object],
    allowed_indices: set[int],
    cutoff: float = CUTOFF_ANGSTROM,
) -> np.ndarray:
    mask = np.zeros((LENGTH, LENGTH), dtype=bool)
    indices = sorted(allowed_indices)
    coordinates = {index: heavy_coordinates(residues[index]) for index in indices}
    for position, first in enumerate(indices):
        for second in indices[position + 1:]:
            if second - first < MIN_SEQUENCE_SEPARATION:
                continue
            delta = coordinates[first][:, None, :] - coordinates[second][None, :, :]
            if np.any(np.sqrt(np.sum(delta * delta, axis=-1)) <= cutoff):
                mask[first - 1, second - 1] = True
                mask[second - 1, first - 1] = True
    return mask


def pseudo_beta_contact_mask(
    residues: dict[int, object],
    allowed_indices: set[int],
    cutoff: float = CUTOFF_ANGSTROM,
) -> np.ndarray:
    """Build an AF2-distogram-compatible C-beta (C-alpha for glycine) mask."""
    mask = np.zeros((LENGTH, LENGTH), dtype=bool)
    indices = sorted(allowed_indices)
    coordinates = {
        index: residues[index]["CA" if residues[index].resname == "GLY" else "CB"].coord
        for index in indices
    }
    for position, first in enumerate(indices):
        for second in indices[position + 1:]:
            if second - first < MIN_SEQUENCE_SEPARATION:
                continue
            if np.linalg.norm(coordinates[first] - coordinates[second]) < cutoff:
                mask[first - 1, second - 1] = True
                mask[second - 1, first - 1] = True
    return mask


def restrict_mask(mask: np.ndarray, scope: str) -> np.ndarray:
    """Restrict contacts to CTD-internal or NTD-CTD interface pairs."""
    residue_indices = np.arange(1, LENGTH + 1)
    is_ctd = np.isin(residue_indices, sorted(COMMON_CTD))
    if scope == "ctd_internal":
        allowed = is_ctd[:, None] & is_ctd[None, :]
    elif scope == "ntd_ctd_interface":
        allowed = is_ctd[:, None] ^ is_ctd[None, :]
    else:
        raise ValueError(f"Unknown contact scope: {scope}")
    return mask & allowed


def pickle_contact_probability(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open("rb") as handle:
        result = pickle.load(handle)
    logits = np.asarray(result["distogram"]["logits"], dtype=float)
    bins = np.append(0.0, np.asarray(result["distogram"]["bin_edges"], dtype=float))
    probabilities = softmax(logits)
    contacts = probabilities[..., bins < CUTOFF_ANGSTROM].sum(axis=-1)
    mode_distance = bins[np.argmax(logits, axis=-1)]
    return contacts, mode_distance


def upper_values(matrix: np.ndarray, mask: np.ndarray) -> np.ndarray:
    upper = np.triu(mask, k=MIN_SEQUENCE_SEPARATION)
    return matrix[upper]


def render_maps(
    path: Path,
    matrices: list[np.ndarray],
    labels: list[str],
    title: str,
    overlay: np.ndarray | None = None,
    overlay_color: str = "cyan",
) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.7), sharex=True, sharey=True)
    image = None
    for axis, matrix, label in zip(axes, matrices, labels):
        image = axis.imshow(matrix, origin="lower", cmap="Greys", vmin=0, vmax=1)
        if overlay is not None:
            y, x = np.where(np.triu(overlay, k=MIN_SEQUENCE_SEPARATION))
            axis.scatter(x, y, s=5, facecolors="none", edgecolors=overlay_color, linewidths=0.45)
        axis.axvline(113.5, color="tab:red", alpha=0.35, linewidth=0.8)
        axis.axhline(113.5, color="tab:red", alpha=0.35, linewidth=0.8)
        axis.set_title(label)
        axis.set_xlabel("Query residue index")
    axes[0].set_ylabel("Query residue index")
    figure.suptitle(title)
    figure.colorbar(image, ax=axes, label="P(distance < 8 Å)", fraction=0.025, pad=0.03)
    figure.subplots_adjust(left=0.06, right=0.9, bottom=0.11, top=0.86, wspace=0.12)
    figure.savefig(path, dpi=220)
    plt.close(figure)


def main() -> None:
    ensure_results_root()
    masks_dir = RESULTS_ROOT / "contact_masks"
    masks_dir.mkdir(parents=True, exist_ok=True)
    refs = {
        "alpha": structure_residues(ROOT / "data/references/2OUG_C.cif", "C"),
        "beta": structure_residues(ROOT / "data/references/6C6S_D.cif", "D"),
    }
    common_observed = set(refs["alpha"]) & set(refs["beta"])
    alpha = contact_mask(refs["alpha"], common_observed)
    beta = contact_mask(refs["beta"], common_observed)
    common = alpha & beta
    alpha_unique = alpha & ~beta
    beta_unique = beta & ~alpha
    alpha_unique_ctd = restrict_mask(alpha_unique, "ctd_internal")
    beta_unique_ctd = restrict_mask(beta_unique, "ctd_internal")
    alpha_unique_interface = restrict_mask(alpha_unique, "ntd_ctd_interface")
    beta_unique_interface = restrict_mask(beta_unique, "ntd_ctd_interface")

    pseudo_beta_alpha = pseudo_beta_contact_mask(refs["alpha"], common_observed)
    pseudo_beta_beta = pseudo_beta_contact_mask(refs["beta"], common_observed)
    pseudo_beta_alpha_unique = pseudo_beta_alpha & ~pseudo_beta_beta
    pseudo_beta_beta_unique = pseudo_beta_beta & ~pseudo_beta_alpha
    pseudo_beta_alpha_unique_ctd = restrict_mask(pseudo_beta_alpha_unique, "ctd_internal")
    pseudo_beta_beta_unique_ctd = restrict_mask(pseudo_beta_beta_unique, "ctd_internal")
    masks = {
        "alpha_contacts": alpha,
        "beta_contacts": beta,
        "common_contacts": common,
        "alpha_unique_contacts": alpha_unique,
        "beta_unique_contacts": beta_unique,
        "alpha_unique_ctd_internal_contacts": alpha_unique_ctd,
        "beta_unique_ctd_internal_contacts": beta_unique_ctd,
        "alpha_unique_ntd_ctd_interface_contacts": alpha_unique_interface,
        "beta_unique_ntd_ctd_interface_contacts": beta_unique_interface,
        "pseudo_beta_alpha_unique_ctd_internal_contacts": pseudo_beta_alpha_unique_ctd,
        "pseudo_beta_beta_unique_ctd_internal_contacts": pseudo_beta_beta_unique_ctd,
    }
    for name, values in masks.items():
        np.save(masks_dir / f"{name}.npy", values)

    trace_base = RESULTS_ROOT / "recycle_trace/full_run"
    trace_pickles = [next(trace_base.glob(f"*.r{i}.pickle")) for i in range(3)]
    replay_pickles = [
        next((RESULTS_ROOT / f"msa_replay/MSA_R{i}.0").glob("*.r0.pickle"))
        for i in range(3)
    ]
    runs: list[tuple[str, str, Path]] = [
        *( (f"R{i}", "single_full_recycling_run", path) for i, path in enumerate(trace_pickles) ),
        *( (f"MSA_R{i}.0", "saved_msa_independent_zero_feedback", path) for i, path in enumerate(replay_pickles) ),
    ]
    rows: list[dict[str, object]] = []
    probabilities: dict[str, np.ndarray] = {}
    mode_distances: dict[str, np.ndarray] = {}
    for label, experiment, path in runs:
        probability, mode_distance = pickle_contact_probability(path)
        probabilities[label] = probability
        mode_distances[label] = mode_distance
        np.save(path.parent / "distogram_mode_distance.npy", mode_distance)
        beta_values = upper_values(probability, beta_unique)
        alpha_values = upper_values(probability, alpha_unique)
        ctd_beta_values = upper_values(probability, beta_unique_ctd)
        ctd_alpha_values = upper_values(probability, alpha_unique_ctd)
        interface_beta_values = upper_values(probability, beta_unique_interface)
        interface_alpha_values = upper_values(probability, alpha_unique_interface)
        pseudo_beta_ctd_beta_values = upper_values(probability, pseudo_beta_beta_unique_ctd)
        pseudo_beta_ctd_alpha_values = upper_values(probability, pseudo_beta_alpha_unique_ctd)
        rows.append({
            "run": label,
            "experiment": experiment,
            "beta_unique_contact_score": float(beta_values.mean()),
            "alpha_unique_contact_score": float(alpha_values.mean()),
            "delta_contact": float(beta_values.mean() - alpha_values.mean()),
            "beta_unique_contact_count": int(beta_values.size),
            "alpha_unique_contact_count": int(alpha_values.size),
            "ctd_beta_unique_contact_score": float(ctd_beta_values.mean()),
            "ctd_alpha_unique_contact_score": float(ctd_alpha_values.mean()),
            "ctd_delta_contact": float(ctd_beta_values.mean() - ctd_alpha_values.mean()),
            "ctd_beta_unique_contact_count": int(ctd_beta_values.size),
            "ctd_alpha_unique_contact_count": int(ctd_alpha_values.size),
            "interface_beta_unique_contact_score": float(interface_beta_values.mean()),
            "interface_alpha_unique_contact_score": float(interface_alpha_values.mean()),
            "interface_delta_contact": float(interface_beta_values.mean() - interface_alpha_values.mean()),
            "interface_beta_unique_contact_count": int(interface_beta_values.size),
            "interface_alpha_unique_contact_count": int(interface_alpha_values.size),
            "pseudo_beta_ctd_beta_unique_contact_score": float(pseudo_beta_ctd_beta_values.mean()),
            "pseudo_beta_ctd_alpha_unique_contact_score": float(pseudo_beta_ctd_alpha_values.mean()),
            "pseudo_beta_ctd_delta_contact": float(
                pseudo_beta_ctd_beta_values.mean() - pseudo_beta_ctd_alpha_values.mean()
            ),
            "distogram_pickle": str(path.relative_to(RESULTS_ROOT)),
            "distogram_pickle_sha256": sha256(path),
        })

    columns = list(rows[0])
    with (RESULTS_ROOT / "contact_scores.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    trace_labels = [f"R{i}" for i in range(3)]
    replay_labels = [f"MSA_R{i}.0" for i in range(3)]
    render_maps(
        RESULTS_ROOT / "recycle_trace_distograms.png",
        [probabilities[x] for x in trace_labels], trace_labels,
        "Single-run recycle trace distograms (contact probability)",
    )
    render_maps(
        RESULTS_ROOT / "msa_replay_distograms.png",
        [probabilities[x] for x in replay_labels], replay_labels,
        "Exact-MSA zero-feedback replay distograms (contact probability)",
    )
    render_maps(
        RESULTS_ROOT / "beta_specific_contact_overlay.png",
        [probabilities[x] for x in trace_labels], trace_labels,
        "β-specific reference contacts over recycle trace", beta_unique, "deepskyblue",
    )
    render_maps(
        RESULTS_ROOT / "alpha_specific_contact_overlay.png",
        [probabilities[x] for x in trace_labels], trace_labels,
        "α-specific reference contacts over recycle trace", alpha_unique, "orange",
    )

    figure, axis = plt.subplots(figsize=(7.5, 4.5))
    trace_delta = [float(row["ctd_delta_contact"]) for row in rows[:3]]
    replay_delta = [float(row["ctd_delta_contact"]) for row in rows[3:]]
    axis.plot(range(3), trace_delta, "o-", linewidth=2, label="full recycle trace")
    axis.plot(range(3), replay_delta, "s--", linewidth=2, label="saved MSA, zero feedback")
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set_xticks(range(3), ["R0", "R1", "R2"])
    axis.set_ylabel("CTD delta_contact = β score − α score")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(RESULTS_ROOT / "recycle_delta_contact.png", dpi=220)
    plt.close(figure)

    def pair_count(mask: np.ndarray) -> int:
        return int(np.triu(mask, k=MIN_SEQUENCE_SEPARATION).sum())

    methodology = {
        "reference_mapping_scope": "query indices observed in both 2OUG_C and 6C6S_D",
        "common_observed_query_indices": sorted(common_observed),
        "contact_definition": "minimum distance between any non-hydrogen atom pair <= 8 Angstrom",
        "cutoff_angstrom": CUTOFF_ANGSTROM,
        "sequence_separation": "|i-j| >= 4 (author implementation masks |i-j| <= 3)",
        "author_code": "data/author_code/AF2_benchmark/plots/figure_s12/coevolution_v_dist.py:13-78,196-198",
        "author_code_commit": (ROOT / "data/author_code/AF2_benchmark_commit.txt").read_text().strip(),
        "score_definition": "mean AF2 P(distance < 8A) over upper-triangle state-unique reference pairs",
        "primary_score": "ctd_delta_contact using heavy-atom reference contacts with both residues in query 115-156",
        "secondary_score": "interface_delta_contact using contacts with exactly one residue in query 115-156",
        "sensitivity_score": "pseudo_beta_ctd_delta_contact using C-beta coordinates (C-alpha for glycine)",
        "ctd_common_query_indices": sorted(COMMON_CTD),
        "pair_counts": {name: pair_count(mask) for name, mask in masks.items()},
        "missing_residue_guard": "Only jointly observed mapped residues were eligible, preventing absent 2OUG residues from becoming false beta-unique contacts.",
        "distogram_visualization": "sum softmax probability for bins with lower-edge value <8A; modal-distance arrays also saved",
    }
    (masks_dir / "contact_manifest.json").write_text(json.dumps(methodology, indent=2) + "\n")


if __name__ == "__main__":
    main()
