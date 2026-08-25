from pathlib import Path

import pytest

from esmfold_experiment.dataset import CohortValidationError, load_cohort


FIXTURE = Path(__file__).parent / "fixtures" / "trrosetta"


def test_load_cohort_extracts_stable_ids_and_sequences() -> None:
    cohort = load_cohort(FIXTURE / "cohort.fasta", expected_count=3)

    assert cohort["protein_id"].tolist() == ["protA", "protB", "protC"]
    assert cohort["sequence"].tolist() == ["ACDE", "GHIK", "LMNP"]
    assert cohort["length"].tolist() == [4, 4, 4]
    assert cohort["status"].tolist() == ["ok", "ok", "ok"]
    assert cohort["failure_reason"].tolist() == ["", "", ""]


def test_load_cohort_reports_duplicate_and_malformed_records() -> None:
    with pytest.raises(CohortValidationError) as caught:
        load_cohort(FIXTURE / "malformed.fasta", expected_count=3)

    cohort = caught.value.cohort
    assert cohort.loc[cohort["protein_id"] == "dup", "status"].item() == "failed"
    assert "duplicate" in cohort.loc[
        cohort["protein_id"] == "dup", "failure_reason"
    ].item()
    assert cohort.loc[cohort["protein_id"] == "empty", "status"].item() == "failed"
    assert "empty sequence" in cohort.loc[
        cohort["protein_id"] == "empty", "failure_reason"
    ].item()
    assert "invalid protein ID" in caught.value.diagnostic


def test_load_cohort_defaults_to_canonical_id_validation() -> None:
    with pytest.raises(CohortValidationError) as caught:
        load_cohort(FIXTURE / "cohort.fasta")

    assert "missing IDs:" in caught.value.diagnostic
    assert "unexpected IDs: protA, protB, protC" in caught.value.diagnostic
