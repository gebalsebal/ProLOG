from pathlib import Path

import numpy as np
import pytest

from esmfold_experiment.structure import build_contact_truth, load_ca_coordinates


FIXTURE = Path(__file__).parent / "fixtures" / "trrosetta"


def test_load_ca_coordinates_maps_missing_residues_without_shifting() -> None:
    structure = load_ca_coordinates(FIXTURE / "pdb" / "protA.pdb", "ACDE")

    np.testing.assert_array_equal(structure.coordinate_mask, [True, True, False, True])
    np.testing.assert_allclose(structure.coordinates[[0, 1, 3], 0], [0.0, 7.0, 15.0])
    assert np.isnan(structure.coordinates[2]).all()
    assert structure.query_positions == (0, 1, 3)
    assert structure.pdb_residue_ids == ("A:1", "A:2", "A:4")


def test_load_ca_coordinates_rejects_ambiguous_or_inconsistent_mapping(
    tmp_path: Path,
) -> None:
    pdb = tmp_path / "ambiguous.pdb"
    pdb.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="ambiguous"):
        load_ca_coordinates(pdb, "AAA")


def test_build_contact_truth_masks_missing_coordinates_and_uses_strict_cutoff() -> None:
    structure = load_ca_coordinates(FIXTURE / "pdb" / "protA.pdb", "ACDE")
    truth = build_contact_truth(
        structure.coordinates, structure.coordinate_mask, distance_angstrom=8.0
    )

    assert truth.valid_mask[0, 1]
    assert truth.contacts[0, 1]
    assert truth.valid_mask[1, 3]
    assert truth.distances[1, 3] == pytest.approx(8.0)
    assert not truth.contacts[1, 3]
    assert not truth.valid_mask[0, 2]
    assert np.isnan(truth.distances[0, 2])
