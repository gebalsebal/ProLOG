import hashlib

from esmfold_experiment.dataset import (
    CANONICAL_TRROSETTA_IDS_PATH,
    load_expected_ids,
)


def test_canonical_trrosetta_manifest_has_provenance_locked_ids() -> None:
    payload = CANONICAL_TRROSETTA_IDS_PATH.read_bytes()

    assert hashlib.sha256(payload).hexdigest() == (
        "d2d1272ded95f7d2cd80e7e9c2e87b4261caceec208a15c6ac21bdd5c0e12222"
    )
    assert len(load_expected_ids(CANONICAL_TRROSETTA_IDS_PATH)) == 15_051
