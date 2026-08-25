from pathlib import Path

import numpy as np
import pytest

from esmfold_experiment.msa import compute_neff, normalize_a3m_to_query


FIXTURE = Path(__file__).parent / "fixtures" / "trrosetta"


def test_normalize_a3m_removes_insertions_deduplicates_and_rejects_short_rows() -> None:
    normalized = normalize_a3m_to_query(FIXTURE / "a3m" / "protA.a3m")

    assert normalized.query_sequence == "ACDE"
    assert normalized.raw_depth == 6
    assert normalized.unique_depth == 3
    assert normalized.rejected_depth == 1
    assert normalized.rejected_rows[0].header == "malformed short row"
    assert "3 query-aligned columns; expected 4" in normalized.rejected_rows[0].reason
    assert ["".join(row) for row in normalized.msa] == ["ACDE", "A-DE", "WC-E"]


def test_normalize_a3m_rejects_a_query_with_gaps(tmp_path: Path) -> None:
    path = tmp_path / "bad-query.a3m"
    path.write_text(">query\nA-DE\n>row\nACDE\n", encoding="utf-8")

    with pytest.raises(ValueError, match="query.*gap"):
        normalize_a3m_to_query(path)


def test_compute_neff_uses_fractional_identity_over_comparable_non_gap_positions() -> None:
    normalized = normalize_a3m_to_query(FIXTURE / "a3m" / "protA.a3m")

    neff = compute_neff(normalized.msa, identity_cutoff=0.8)

    assert neff == pytest.approx(2.0)
    assert normalized.neff == pytest.approx(2.0)
    assert normalized.neff_per_length == pytest.approx(0.5)


def test_compute_neff_treats_zero_comparable_pairs_as_non_neighbors() -> None:
    msa = np.asarray([list("---"), list("AAA")], dtype="U1")

    assert compute_neff(msa, identity_cutoff=0.8) == pytest.approx(2.0)


def test_compute_neff_validates_rectangular_input_and_fractional_cutoff() -> None:
    with pytest.raises(ValueError, match="two-dimensional"):
        compute_neff(np.asarray(list("ACDE")), identity_cutoff=0.8)
    with pytest.raises(ValueError, match="fraction"):
        compute_neff(np.asarray([list("ACDE")]), identity_cutoff=80.0)
