import json

import numpy as np
import pandas as pd
import pytest

from esmfold_experiment.analysis import (
    bootstrap_associations,
    classify_evolutionary_signal_ood,
    merge_analysis_inputs,
    rank_candidates,
    robust_z_within_length_bins,
)


def _inputs():
    proteins = pd.DataFrame(
        {
            "protein_id": ["p1", "p2", "p3"],
            "sequence": ["A" * 100, "A" * 150, "A" * 200],
            "length": [100, 150, 200],
            "status": ["ok", "ok", "ok"],
            "failure_reason": ["", "", ""],
        }
    )
    structures = pd.DataFrame(
        {"protein_id": ["p1", "p2", "p3"], "status": ["ok"] * 3, "failure_reason": [""] * 3}
    )
    msa = pd.DataFrame(
        {"protein_id": ["p1", "p2", "p3"], "neff": [40.0, 20.0, 80.0], "neff_per_length": [0.4, 0.133, 0.4], "status": ["ok"] * 3, "failure_reason": [""] * 3}
    )
    mmseqs = pd.DataFrame(
        {
            "query": ["p1", "p2", "p3"],
            "uniref50_hit_count": [0, 2, 5],
            "uniref90_hit_count": [0, 4, 8],
            "uniref50_max_identity_primary": [np.nan, 0.2, 0.4],
            "uniref90_max_identity_primary": [np.nan, 0.25, 0.45],
            "uniref50_selected_qcov": [np.nan, 0.8, 0.9],
            "uniref90_selected_qcov": [np.nan, 0.85, 0.95],
            "strict_proxy_ood": [True, True, False],
        }
    )
    esm2 = pd.DataFrame(
        [
            {"protein_id": "p1", "model_name": "esm2_t30_150M_UR50D", "length": 100, "pseudo_perplexity": 9.0, "long_range_precision_at_l": 0.1, "contact_selected_count": 100, "contact_correct_count": 10, "status": "ok", "reason": ""},
            {"protein_id": "p2", "model_name": "esm2_t30_150M_UR50D", "length": 150, "pseudo_perplexity": 3.0, "long_range_precision_at_l": 0.8, "contact_selected_count": 150, "contact_correct_count": 120, "status": "ok", "reason": ""},
        ]
    )
    dca = pd.DataFrame(
        [
            {"protein_id": "p1", "evolutionary_signal": {"status": "ok", "neff_per_length": 0.4, "top_l_apc_mean": 1.0, "background_median": 0.2, "top_l_background_gap": 0.8, "bootstrap_top_l_jaccard": 0.7}},
            {"protein_id": "p2", "evolutionary_signal": {"status": "dca_insufficient_depth", "neff_per_length": 0.133, "top_l_apc_mean": None, "background_median": None, "top_l_background_gap": None, "bootstrap_top_l_jaccard": None}},
            {"protein_id": "p3", "evolutionary_signal": {"status": "ok", "neff_per_length": 0.4, "top_l_apc_mean": 2.0, "background_median": 0.3, "top_l_background_gap": 1.7, "bootstrap_top_l_jaccard": 0.8}},
        ]
    )
    return proteins, structures, msa, mmseqs, esm2, dca


def test_merge_rejects_duplicate_primary_and_pair_keys():
    values = list(_inputs())
    values[2] = pd.concat([values[2], values[2].iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate.*protein_id"):
        merge_analysis_inputs(*values)

    values = list(_inputs())
    values[4] = pd.concat([values[4], values[4].iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate.*protein_id.*model_name"):
        merge_analysis_inputs(*values)


def test_merge_preserves_expected_protein_model_rows_and_missingness():
    protein_metrics, model_pairs = merge_analysis_inputs(*_inputs())
    assert protein_metrics["protein_id"].tolist() == ["p1", "p2", "p3"]
    assert model_pairs["protein_id"].tolist() == [
        "p1", "p1", "p2", "p2", "p3", "p3",
    ]
    missing = model_pairs.loc[
        (model_pairs.protein_id == "p3")
        & (model_pairs.model_name == "esm2_t30_150M_UR50D")
    ].iloc[0]
    assert missing["model_name"] == "esm2_t30_150M_UR50D"
    assert missing["status"] == "missing_esm2_result"
    assert "missing" in missing["failure_reason"]
    assert pd.isna(missing["pseudo_perplexity"])
    assert model_pairs.loc[0, "sequence_ood"] == True
    assert not model_pairs["model_name"].str.contains("700M").any()


def test_bootstrap_associations_are_reproducible_and_report_complete_case_n():
    frame = pd.DataFrame({"x": np.arange(20.0), "y": np.arange(20.0) ** 2})
    first = bootstrap_associations(frame, "x", "y", replicates=200, seed=17)
    second = bootstrap_associations(frame, "x", "y", replicates=200, seed=17)
    assert first == second
    assert first["n"] == 20
    assert first["pearson"] > 0.9
    assert first["spearman"] == pytest.approx(1.0)
    assert first["pearson_ci_low"] <= first["pearson"] <= first["pearson_ci_high"]


def test_robust_z_scores_are_length_bin_specific_and_zero_mad_is_zero():
    frame = pd.DataFrame({"protein_id": ["a", "b", "c", "d"], "sequence_length": [100, 110, 150, 160], "value": [1.0, 3.0, 9.0, 9.0]})
    result = robust_z_within_length_bins(frame, "value")
    assert result.tolist() == pytest.approx([-0.67448975, 0.67448975, 0.0, 0.0])


def test_evolutionary_ood_uses_only_signal_features_and_marks_small_strata_unknown():
    rows = []
    for index in range(20):
        rows.append({"protein_id": f"p{index:02d}", "sequence_length": 100, "neff": 40.0, "dca_status": "ok", "dca_top_l_apc_mean": float(index), "dca_top_l_background_gap": float(index), "dca_rank_stability": float(index), "dca_baseline_contact_p_at_l": 1.0 - index / 20})
    rows.append({"protein_id": "small", "sequence_length": 150, "neff": 70.0, "dca_status": "ok", "dca_top_l_apc_mean": 1.0, "dca_top_l_background_gap": 1.0, "dca_rank_stability": 1.0, "dca_baseline_contact_p_at_l": 0.0})
    labeled, strata = classify_evolutionary_signal_ood(pd.DataFrame(rows), minimum_stratum_size=20)
    assert labeled.loc[labeled.protein_id.isin(["p00", "p01"]), "evolutionary_signal_ood"].tolist() == [True, True]
    assert labeled.loc[labeled.protein_id == "p02", "evolutionary_signal_ood"].item() == False
    assert pd.isna(labeled.loc[labeled.protein_id == "small", "evolutionary_signal_ood"].item())
    assert labeled.loc[labeled.protein_id == "small", "evolutionary_ood_status"].item() == "insufficient_stratum"
    assert strata.loc[strata.eligible_count == 20, "ood_count"].item() == 2


def test_candidate_ranks_cover_all_three_cautious_model_specific_scores():
    frame = pd.DataFrame(
        {
            "protein_id": ["a", "b", "c"], "model_name": ["esm2_t30_150M_UR50D"] * 3,
            "sequence_length": [100, 100, 100], "pseudo_perplexity": [10.0, 1.0, 2.0],
            "long_range_p_at_l": [0.1, 0.9, 0.5], "neff": [100.0, 1.0, 50.0],
            "max_identity_primary": [0.8, 0.1, 0.5], "status": ["ok"] * 3,
        }
    )
    ranked = rank_candidates(frame, top_fraction=1 / 3)
    assert set(ranked["candidate_type"]) == {"high_ppl_low_p_at_l", "low_depth_low_ppl", "low_identity_low_ppl"}
    winners = ranked.loc[ranked.memorization_candidate].set_index("candidate_type")
    assert winners.loc["high_ppl_low_p_at_l", "protein_id"] == "a"
    assert winners.loc["low_depth_low_ppl", "protein_id"] == "b"
    assert winners.loc["low_identity_low_ppl", "protein_id"] == "b"
    assert {"component_x_z", "component_y_z", "candidate_score", "rank", "threshold"}.issubset(ranked.columns)
