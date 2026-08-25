import numpy as np
import pytest

from esmfold_experiment.msa import normalize_encoded_msa_to_query


def test_normalize_encoded_msa_decodes_official_alphabet_and_deduplicates() -> None:
    # Official trRosetta alphabet: ARNDCQEGHILKMFPSTWYV-
    encoded = np.asarray(
        [
            [0, 4, 3, 6],
            [0, 4, 3, 6],
            [0, 20, 3, 6],
        ],
        dtype=np.uint8,
    )

    normalized = normalize_encoded_msa_to_query(encoded, "ACDE")

    assert normalized.raw_depth == 3
    assert normalized.unique_depth == 2
    assert ["".join(row) for row in normalized.msa] == ["ACDE", "A-DE"]


def test_normalize_encoded_msa_rejects_out_of_range_codes_or_query_mismatch() -> None:
    with pytest.raises(ValueError, match="outside the official 21-state alphabet"):
        normalize_encoded_msa_to_query(np.asarray([[0, 21]], dtype=np.uint8), "AR")
    with pytest.raises(ValueError, match="does not exactly match"):
        normalize_encoded_msa_to_query(np.asarray([[0, 1]], dtype=np.uint8), "AC")
