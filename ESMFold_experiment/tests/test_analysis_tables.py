import pandas as pd

from esmfold_experiment.analysis import build_summary_tables


def test_summary_tables_include_model_size_and_dca_associations():
    pairs = pd.DataFrame({
        "protein_id": ["a", "b", "c"],
        "model_name": ["esm2_t30_150M_UR50D"] * 3,
        "sequence_length": [100, 110, 120],
        "pseudo_perplexity": [1.0, 2.0, 3.0],
        "long_range_p_at_l": [0.9, 0.6, 0.2],
        "dca_top_l_apc_mean": [0.2, 0.4, 0.8],
        "dca_top_l_background_gap": [0.1, 0.2, 0.5],
        "dca_rank_stability": [0.3, 0.5, 0.7],
        "structure_contact_density": [0.1, 0.2, 0.3],
        "uniref50_hit_count": [0, 1, 2],
        "uniref90_hit_count": [0, 1, 2],
        "max_identity_primary": [0.1, 0.2, 0.3],
        "qcov_primary": [0.8, 0.8, 0.8],
        "neff": [40, 50, 60],
        "status": ["ok"] * 3,
        "failure_reason": [""] * 3,
    })
    tables = build_summary_tables(pairs, bootstrap_replicates=10, seed=3)
    assert tables["model_size_summary"].loc[0, "model_parameter_count"] == 150_000_000
    pairs_tested = set(zip(
        tables["associations"]["x"], tables["associations"]["y"]
    ))
    assert ("pseudo_perplexity", "long_range_p_at_l") in pairs_tested
    assert ("dca_top_l_apc_mean", "pseudo_perplexity") in pairs_tested
    assert tables["partial_associations"].loc[0, "controls"] == (
        "sequence_length,structure_contact_density"
    )
    sensitivity = tables["coverage_sensitivity"]
    assert sensitivity["sequence_ood_count"].eq(0).all()
    assert sensitivity["unknown_count"].eq(3).all()
