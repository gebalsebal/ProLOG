#!/usr/bin/env python3
"""Final reproducibility and non-mutation checks for the RfaH experiment."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

from paths import PROJECT_ROOT as ROOT, RESULTS_ROOT, ensure_results_root


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    ensure_results_root()
    inventory = json.loads((ROOT / "configs/environment_inventory.json").read_text())
    source_integrity: dict[str, object] = {}
    for filename, evidence in inventory["installed_source_evidence"].items():
        observed = sha256(Path(filename))
        expected = evidence["sha256"]
        source_integrity[filename] = {
            "expected_sha256": expected,
            "observed_sha256": observed,
            "unchanged": observed == expected,
        }
        assert observed == expected, filename

    msa = json.loads((ROOT / "data/msa/manifest.json").read_text())
    raw_a3m = ROOT / msa["files"]["raw_a3m"]
    assert sha256(raw_a3m) == msa["files"]["raw_a3m_sha256"]
    sequence = json.loads((ROOT / "data/sequence_validation.json").read_text())
    query = "".join(
        line.strip()
        for line in (ROOT / "inputs/ecoli_RfaH_full_length.fasta").read_text().splitlines()
        if not line.startswith(">")
    )
    assert len(query) == 162
    assert (
        hashlib.sha256(query.encode()).hexdigest()
        == sequence["query_sha256_ungapped_uppercase_sequence"]
    )

    baseline = csv_rows(RESULTS_ROOT / "baseline_metrics.csv")
    trace = csv_rows(RESULTS_ROOT / "recycle_trace_metrics.csv")
    replay = csv_rows(RESULTS_ROOT / "msa_replay_metrics.csv")
    expanded = csv_rows(RESULTS_ROOT / "expanded_metrics.csv")
    factorial = csv_rows(RESULTS_ROOT / "state_factorial_metrics.csv")
    assert [row["classification"] for row in baseline] == ["beta-like", "alpha-like", "alpha-like"]
    assert [row["classification"] for row in trace] == ["beta-like", "alpha-like", "alpha-like"]
    assert [row["classification"] for row in replay] == ["beta-like", "beta-like", "beta-like"]
    assert len(expanded) == 75
    assert len(factorial) == 16
    expanded_summary = json.loads((RESULTS_ROOT / "expanded_summary.json").read_text())
    assert expanded_summary["trajectory_count"] == 25
    assert expanded_summary["exact_beta_alpha_alpha_trajectories"] == 22
    factorial_by_key = {
        (int(row["target_recycle"]), row["condition_code"]): row
        for row in factorial
    }
    for recycle in (1, 2):
        assert factorial_by_key[(recycle, "ZZZ")]["classification"] == "beta-like"
        assert factorial_by_key[(recycle, "FFF")]["classification"] == "alpha-like"
    assert factorial_by_key[(2, "ZFZ")]["classification"] == "alpha-like"
    assert factorial_by_key[(2, "FZF")]["classification"] != "alpha-like"
    feature_identity = json.loads(
        (RESULTS_ROOT / "state_factorial/feature_identity.json").read_text()
    )
    assert all(
        value["all_saved_msa_features_exact"] and value["sub_key_exact"]
        for value in feature_identity.values()
    )

    required_figures = [
        "baseline_structure_overlay.png",
        "recycle_vs_reference_similarity.png",
        "trace_vs_msa_replay_similarity.png",
        "recycle_trace_distograms.png",
        "msa_replay_distograms.png",
        "beta_specific_contact_overlay.png",
        "alpha_specific_contact_overlay.png",
        "recycle_delta_contact.png",
        "expanded_state_heatmap.png",
        "state_factorial_contact_scores.png",
    ]
    for name in required_figures:
        path = RESULTS_ROOT / name
        assert path.is_file() and path.stat().st_size > 0, name

    report = {
        "status": "passed",
        "query_length": len(query),
        "query_sequence_sha256": hashlib.sha256(query.encode()).hexdigest(),
        "raw_a3m_sha256": sha256(raw_a3m),
        "results_root": str(RESULTS_ROOT),
        "site_packages_unchanged": all(x["unchanged"] for x in source_integrity.values()),
        "site_package_source_integrity": source_integrity,
        "classification_checks": {
            "independent_baseline": [row["classification"] for row in baseline],
            "single_run_trace": [row["classification"] for row in trace],
            "exact_msa_zero_feedback_replay": [row["classification"] for row in replay],
            "expanded_exact_beta_alpha_alpha_trajectories": 22,
            "expanded_trajectory_count": 25,
            "state_factorial_condition_count": len(factorial),
            "R2_pair_only_classification": factorial_by_key[(2, "ZFZ")]["classification"],
            "R2_pair_ablation_classification": factorial_by_key[(2, "FZF")]["classification"],
        },
        "required_figures_present": required_figures,
        "zenodo_archived_msa_used": False,
        "reason_zenodo_not_used": "Current remote-MMseqs2 MSA reproduced both the recycle transition and all-beta exact-MSA replays.",
    }
    (RESULTS_ROOT / "final_verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
