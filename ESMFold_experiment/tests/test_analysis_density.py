from pathlib import Path

import numpy as np

from test_analysis import _inputs
from esmfold_experiment.analysis import merge_analysis_inputs


def test_merge_derives_long_range_structure_contact_density(tmp_path: Path):
    inputs = list(_inputs())
    contacts = np.zeros((30, 30), dtype=bool)
    valid = np.ones((30, 30), dtype=bool)
    contacts[0, 24] = contacts[24, 0] = True
    artifact = tmp_path / "truth.npz"
    np.savez(artifact, contacts=contacts, valid_mask=valid)
    structures = inputs[1].copy()
    structures["artifact_path"] = ""
    structures.loc[structures.protein_id == "p1", "artifact_path"] = str(artifact)
    inputs[1] = structures

    protein_metrics, _ = merge_analysis_inputs(*inputs)

    density = protein_metrics.loc[
        protein_metrics.protein_id == "p1", "structure_contact_density"
    ].item()
    assert density == 1 / 21
