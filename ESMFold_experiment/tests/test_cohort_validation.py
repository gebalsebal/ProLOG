from pathlib import Path

import pytest

from esmfold_experiment.dataset import (
    CohortValidationError,
    load_cohort,
    load_expected_ids,
)


def test_load_cohort_lists_missing_and_unexpected_canonical_ids(tmp_path: Path) -> None:
    fasta = tmp_path / "observed.fasta"
    fasta.write_text(">protA\nACDE\n>protX\nGHIK\n", encoding="utf-8")
    expected = tmp_path / "expected_ids.txt"
    expected.write_text("protA\nprotB\n", encoding="utf-8")

    with pytest.raises(CohortValidationError) as caught:
        load_cohort(fasta, expected_ids=load_expected_ids(expected))

    assert "missing IDs: protB" in caught.value.diagnostic
    assert "unexpected IDs: protX" in caught.value.diagnostic
    assert caught.value.cohort["protein_id"].tolist() == ["protA", "protX"]


def test_load_expected_ids_rejects_duplicates_and_invalid_ids(tmp_path: Path) -> None:
    expected = tmp_path / "expected_ids.txt"
    expected.write_text("protA\nprotA\nbad*id\n", encoding="utf-8")

    with pytest.raises(ValueError, match="duplicate expected ID.*protA"):
        load_expected_ids(expected)
