from pathlib import Path

import pandas as pd

from esmfold_experiment.plots import prepare_plot_source, write_scatter_plots


def test_plot_source_retains_exact_ids_models_and_coordinates(tmp_path: Path):
    pairs = pd.DataFrame(
        {
            "protein_id": ["stable-A", "stable-B"],
            "model_name": ["esm2_t30_150M_UR50D", "esm2_t33_650M_UR50D"],
            "pseudo_perplexity": [2.5, 8.0], "long_range_p_at_l": [0.7, 0.2],
            "uniref50_hit_count": [1, 10], "uniref90_hit_count": [2, 20],
            "max_identity_primary": [0.1, 0.5], "sequence_ood": [True, False],
            "evolutionary_signal_ood": [False, True], "status": ["ok", "ok"],
        }
    )
    candidates = pd.DataFrame({"protein_id": ["stable-B"], "model_name": ["esm2_t33_650M_UR50D"], "candidate_type": ["high_ppl_low_p_at_l"], "memorization_candidate": [True], "rank": [1]})
    source = prepare_plot_source(pairs, candidates)
    assert source[["protein_id", "model_name", "pseudo_perplexity", "long_range_p_at_l"]].to_dict("records") == pairs[["protein_id", "model_name", "pseudo_perplexity", "long_range_p_at_l"]].to_dict("records")
    assert source.loc[source.protein_id == "stable-B", "annotate_candidate"].item() == True
    paths = write_scatter_plots(source, tmp_path)
    assert len(paths) == 8
    assert all(path.stat().st_size > 0 for path in paths)
    assert {path.suffix for path in paths} == {".png", ".pdf"}
