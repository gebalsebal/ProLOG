import runpy
from pathlib import Path

import pandas as pd
import pytest

import esmfold_experiment.analysis as analysis
from esmfold_experiment.analysis import (
    classify_evolutionary_signal_ood,
    merge_analysis_inputs,
    rank_candidates,
)
from test_analysis import _inputs


def test_default_models_include_fully_missing_650m_rows():
    _, pairs = merge_analysis_inputs(*_inputs())

    assert len(pairs) == 6
    assert set(pairs["model_name"]) == {
        "esm2_t30_150M_UR50D",
        "esm2_t33_650M_UR50D",
    }
    missing = pairs.loc[pairs.model_name == "esm2_t33_650M_UR50D"]
    assert len(missing) == 3
    assert missing["status"].eq("missing_esm2_result").all()


@pytest.mark.parametrize("model_name", [
    "esm2_t33_700M_UR50D",
    "esm2_t12_35M_UR50D",
    "arbitrary-model",
])
def test_merge_rejects_non_contract_model_names(model_name):
    values = list(_inputs())
    values[4] = values[4].copy()
    values[4].loc[0, "model_name"] = model_name
    with pytest.raises(ValueError, match="supported ESM-2 model_name"):
        merge_analysis_inputs(*values)

    with pytest.raises(ValueError, match="supported ESM-2 model_name"):
        merge_analysis_inputs(*_inputs(), expected_models=[model_name])


def test_cli_defaults_to_both_contract_models():
    script = Path(__file__).parents[1] / "scripts" / "analyze_results.py"
    parser = runpy.run_path(str(script))["_parser"]()
    args = parser.parse_args([
        "--proteins", "proteins.tsv",
        "--structures", "structures.tsv",
        "--msa-depth", "msa.tsv",
        "--mmseqs-summary", "mmseqs.tsv",
        "--esm2-results", "esm2.jsonl",
        "--dca-results", "dca.jsonl",
        "--output-dir", "analysis",
    ])

    assert args.models == [
        "esm2_t30_150M_UR50D",
        "esm2_t33_650M_UR50D",
    ]


def test_cli_explicit_model_replaces_default_models():
    script = Path(__file__).parents[1] / "scripts" / "analyze_results.py"
    parser = runpy.run_path(str(script))["_parser"]()
    args = parser.parse_args([
        "--proteins", "proteins.tsv",
        "--structures", "structures.tsv",
        "--msa-depth", "msa.tsv",
        "--mmseqs-summary", "mmseqs.tsv",
        "--esm2-results", "esm2.jsonl",
        "--dca-results", "dca.jsonl",
        "--output-dir", "analysis",
        "--model", "esm2_t30_150M_UR50D",
    ])

    assert args.models == ["esm2_t30_150M_UR50D"]


@pytest.mark.parametrize(("count", "expected_ood_count"), [
    (21, 2),
    (29, 2),
    (30, 3),
])
def test_evolutionary_ood_bottom_decile_uses_ordinal_rank_boundary(
    count, expected_ood_count
):
    rows = [{
        "protein_id": f"p{index:02d}",
        "sequence_length": 100,
        "neff": 40.0,
        "dca_status": "ok",
        "dca_top_l_apc_mean": float(index),
        "dca_top_l_background_gap": float(index),
        "dca_rank_stability": float(index),
    } for index in range(count)]

    labeled, strata = classify_evolutionary_signal_ood(pd.DataFrame(rows))

    assert labeled["evolutionary_signal_ood"].sum() == expected_ood_count
    assert labeled.loc[
        labeled.evolutionary_signal_ood.fillna(False), "protein_id"
    ].tolist() == [f"p{index:02d}" for index in range(expected_ood_count)]
    assert strata.loc[0, "ood_count"] == expected_ood_count


@pytest.mark.parametrize(("sequence", "evolutionary", "expected"), [
    (False, False, False),
    (False, True, False),
    (False, pd.NA, False),
    (True, False, False),
    (True, True, True),
    (True, pd.NA, pd.NA),
    (pd.NA, False, False),
    (pd.NA, True, pd.NA),
    (pd.NA, pd.NA, pd.NA),
])
def test_strict_ood_uses_nullable_boolean_kleene_and(
    sequence, evolutionary, expected
):
    result = analysis.combine_strict_ood(
        pd.Series([sequence], dtype="boolean"),
        pd.Series([evolutionary], dtype="boolean"),
    ).item()

    if pd.isna(expected):
        assert pd.isna(result)
    else:
        assert bool(result) is expected


def test_candidate_output_publishes_recalculation_statistics():
    frame = pd.DataFrame({
        "protein_id": ["a", "b", "c"],
        "model_name": ["esm2_t30_150M_UR50D"] * 3,
        "sequence_length": [100, 100, 100],
        "pseudo_perplexity": [10.0, 1.0, 2.0],
        "long_range_p_at_l": [0.1, 0.9, 0.5],
        "neff": [100.0, 1.0, 50.0],
        "max_identity_primary": [0.8, 0.1, 0.5],
        "status": ["ok"] * 3,
    })

    ranked = rank_candidates(frame, top_fraction=1 / 3)
    high_ppl = ranked.loc[
        ranked.candidate_type == "high_ppl_low_p_at_l"
    ]

    assert high_ppl["component_x_median"].eq(2.0).all()
    assert high_ppl["component_x_mad"].eq(1.0).all()
    assert high_ppl["component_y_median"].eq(0.5).all()
    assert high_ppl["component_y_mad"].eq(0.4).all()
    recalculated = analysis.ROBUST_Z_SCALE * (
        high_ppl["raw_component_x"] - high_ppl["component_x_median"]
    ) / high_ppl["component_x_mad"]
    assert high_ppl["component_x_z"].tolist() == pytest.approx(
        recalculated.tolist()
    )


def test_candidate_output_publishes_zero_mad_handling_by_component():
    frame = pd.DataFrame({
        "protein_id": ["a", "b"],
        "model_name": ["esm2_t30_150M_UR50D"] * 2,
        "sequence_length": [100, 110],
        "pseudo_perplexity": [2.0, 2.0],
        "long_range_p_at_l": [0.5, 0.5],
        "neff": [40.0, 40.0],
        "max_identity_primary": [0.2, 0.2],
        "status": ["ok", "ok"],
    })

    ranked = rank_candidates(frame)

    assert ranked["component_x_zero_mad"].all()
    assert ranked["component_y_zero_mad"].all()
    assert ranked["component_x_z"].eq(0.0).all()
    assert ranked["component_y_z"].eq(0.0).all()
