import json
from pathlib import Path

import numpy as np
import pytest

from esmfold_experiment.dca import (
    DcaBackendProvenance,
    DcaRunSettings,
    PydcaMfDcaAdapter,
    apc_correct,
    bootstrap_rank_stability,
    eligible_long_range_pairs,
    run_dca_record,
    summarize_dca_signal,
)


def _scores(length: int = 26) -> np.ndarray:
    scores = np.zeros((length, length), dtype=np.float64)
    scores[0, 24] = scores[24, 0] = 9.0
    scores[0, 25] = scores[25, 0] = 5.0
    scores[1, 25] = scores[25, 1] = 1.0
    return scores


def _msa(depth: int = 40, length: int = 26) -> np.ndarray:
    alphabet = np.asarray(list("ACDEFGHIKLMNPQRSTVWY"), dtype="U1")
    rows = [alphabet[(np.arange(length) + row) % len(alphabet)] for row in range(depth)]
    return np.asarray(rows, dtype="U1")


def test_apc_correct_uses_row_and_column_marginals_without_mutating_input() -> None:
    raw = np.asarray([[0.0, 2.0, 4.0], [2.0, 0.0, 6.0], [4.0, 6.0, 0.0]])
    original = raw.copy()

    corrected = apc_correct(raw)

    expected = np.asarray([[0.0, -1.0, 0.25], [-1.0, 0.0, 1.0], [0.25, 1.0, 0.0]])
    np.testing.assert_allclose(corrected, expected)
    np.testing.assert_array_equal(raw, original)


def test_eligible_pairs_are_upper_triangle_and_respect_inclusive_separation() -> None:
    pair_i, pair_j, values = eligible_long_range_pairs(_scores(), separation=24)

    assert list(zip(pair_i.tolist(), pair_j.tolist())) == [(0, 24), (0, 25), (1, 25)]
    assert values.tolist() == [9.0, 5.0, 1.0]


def test_signal_summary_keeps_top_l_mean_background_median_and_gap_distinct() -> None:
    signal = summarize_dca_signal(_scores(), neff=52.0, length=26, separation=24)

    assert signal.status == "ok"
    assert signal.neff_per_length == pytest.approx(2.0)
    assert signal.top_l_apc_mean == pytest.approx(5.0)
    assert signal.background_median == pytest.approx(5.0)
    assert signal.top_l_background_gap == pytest.approx(0.0)
    assert signal.eligible_pair_count == 3
    assert signal.top_l_pair_count == 3


def test_shallow_or_pairless_signal_is_explicit_and_has_null_coupling_features() -> None:
    shallow = summarize_dca_signal(_scores(), neff=31.999, length=26, separation=24)
    pairless = summarize_dca_signal(
        np.zeros((23, 23), dtype=np.float64), neff=40.0, length=23, separation=24
    )

    assert shallow.status == "dca_insufficient_depth"
    assert shallow.neff_per_length == pytest.approx(31.999 / 26)
    assert shallow.top_l_apc_mean is None
    assert shallow.background_median is None
    assert shallow.top_l_background_gap is None
    assert shallow.bootstrap_top_l_jaccard is None
    assert pairless.status == "no_valid_long_range_pairs"
    assert pairless.top_l_apc_mean is None


def test_run_settings_lock_binding_scientific_thresholds() -> None:
    with pytest.raises(ValueError, match="pseudocount exactly 0.5"):
        DcaRunSettings(pseudocount=0.4)
    with pytest.raises(ValueError, match="long_range_separation exactly 24"):
        DcaRunSettings(long_range_separation=12)


def test_bootstrap_recomputes_scores_and_returns_pairwise_top_l_jaccard() -> None:
    msa = _msa(depth=5, length=26)
    calls = []
    ranked_pairs = [[(0, 24), (0, 25)], [(0, 24), (1, 25)], [(0, 24), (0, 25)]]

    def scorer(sample: np.ndarray) -> np.ndarray:
        calls.append(sample.copy())
        scores = np.zeros((26, 26), dtype=np.float64)
        for rank, (left, right) in enumerate(ranked_pairs[len(calls) - 1]):
            scores[left, right] = scores[right, left] = 2.0 - rank
        return scores

    stability = bootstrap_rank_stability(
        msa, replicates=3, seed=7, scorer=scorer, separation=24, top_count=2
    )

    assert len(calls) == 3
    assert stability == pytest.approx((1 / 3 + 1.0 + 1 / 3) / 3)
    assert all(np.array_equal(sample[0], msa[0]) for sample in calls)


def test_bootstrap_is_deterministic_and_resamples_nonquery_rows_with_replacement() -> None:
    msa = _msa(depth=8, length=26)

    def sampled_rows(seed: int) -> list[list[str]]:
        observed = []

        def scorer(sample: np.ndarray) -> np.ndarray:
            observed.append(["".join(row) for row in sample[1:]])
            return _scores()

        bootstrap_rank_stability(msa, replicates=4, seed=seed, scorer=scorer)
        return observed

    first = sampled_rows(1234)
    second = sampled_rows(1234)

    assert first == second
    assert first[0] != first[1]
    assert all(len(replicate) == msa.shape[0] - 1 for replicate in first)


class FakeMeanFieldDca:
    init_calls = []

    def __init__(self, msa_file, biomolecule, pseudocount, seqid):
        self.init_calls.append((Path(msa_file), biomolecule, pseudocount, seqid))

    def compute_sorted_FN_APC(self):
        return [((0, 1), 1.5)]


def test_pydca_adapter_writes_normalized_fasta_and_returns_symmetric_finite_scores(
    tmp_path: Path,
) -> None:
    msa = np.asarray([list("AC"), list("A-")], dtype="U1")
    adapter = PydcaMfDcaAdapter(
        mean_field_dca_class=FakeMeanFieldDca,
        version="1.24",
        work_root=tmp_path,
    )

    scores = adapter.score(msa, run_name="p1")

    assert FakeMeanFieldDca.init_calls[-1][1:] == ("protein", 0.5, 0.8)
    assert FakeMeanFieldDca.init_calls[-1][0].read_text().splitlines() == [
        ">sequence_0",
        "AC",
        ">sequence_1",
        "A-",
    ]
    np.testing.assert_allclose(scores, scores.T)
    assert scores.shape == (2, 2)
    assert np.isfinite(scores).all()
    assert scores[0, 1] == pytest.approx(1.5)


class FakeAdapter:
    backend = "pydca.meanfield_dca.MeanFieldDCA"
    version = "1.24"

    def __init__(self):
        self.calls = 0

    def score(self, msa: np.ndarray, *, run_name: str) -> np.ndarray:
        self.calls += 1
        return _scores(msa.shape[1])


def test_atomic_record_separates_evolutionary_signal_from_structure_baseline_and_ood(
    tmp_path: Path,
) -> None:
    msa = _msa()
    msa_path = tmp_path / "p1.a3m"
    msa_path.write_text(
        "".join(f">s{i}\n{''.join(row)}\n" for i, row in enumerate(msa)),
        encoding="utf-8",
    )
    contacts = np.zeros((26, 26), dtype=bool)
    valid = np.ones((26, 26), dtype=bool)
    contacts[0, 24] = contacts[24, 0] = True
    truth_path = tmp_path / "p1.npz"
    np.savez(truth_path, contacts=contacts, valid_mask=valid)
    output = tmp_path / "dca.jsonl"
    adapter = FakeAdapter()

    row = run_dca_record(
        protein_id="p1",
        normalized_msa_path=msa_path,
        neff=40.0,
        structure_truth_path=truth_path,
        output_path=output,
        adapter=adapter,
        settings=DcaRunSettings(bootstrap_replicates=0, seed=11),
        provenance=DcaBackendProvenance(
            backend=adapter.backend,
            version=adapter.version,
            code_version="test-v1",
        ),
        resume=False,
    )

    assert set(row["evolutionary_signal"]) == {
        "status",
        "neff_per_length",
        "top_l_apc_mean",
        "background_median",
        "top_l_background_gap",
        "bootstrap_top_l_jaccard",
        "eligible_pair_count",
        "top_l_pair_count",
    }
    assert row["baseline_contact"]["long_range_precision_at_l"] == pytest.approx(1 / 3)
    assert row["baseline_contact"]["structure_truth_sha256"]
    assert not any("ood" in key.lower() for key in row)
    assert not any("precision" in key.lower() for key in row["evolutionary_signal"])
    persisted = [json.loads(line) for line in output.read_text().splitlines()]
    assert persisted == [row]

    resumed = run_dca_record(
        protein_id="p1",
        normalized_msa_path=msa_path,
        neff=40.0,
        structure_truth_path=truth_path,
        output_path=output,
        adapter=adapter,
        settings=DcaRunSettings(bootstrap_replicates=0, seed=11),
        provenance=DcaBackendProvenance(adapter.backend, adapter.version, "test-v1"),
        resume=True,
    )
    assert resumed == row
    assert adapter.calls == 1
    assert set(row["resume_inputs"]) >= {
        "protein_id",
        "normalized_msa_sha256",
        "neff",
        "structure_truth_sha256",
        "backend",
        "backend_version",
        "pseudocount",
        "sequence_identity",
        "bootstrap_seed",
        "schema_version",
        "code_version",
    }


def test_atomic_record_does_not_run_backend_or_fabricate_baseline_when_shallow(
    tmp_path: Path,
) -> None:
    msa = _msa(depth=4)
    msa_path = tmp_path / "shallow.a3m"
    msa_path.write_text(
        "".join(f">s{i}\n{''.join(row)}\n" for i, row in enumerate(msa)),
        encoding="utf-8",
    )
    contacts = np.zeros((26, 26), dtype=bool)
    valid = np.ones((26, 26), dtype=bool)
    truth_path = tmp_path / "shallow.npz"
    np.savez(truth_path, contacts=contacts, valid_mask=valid)
    adapter = FakeAdapter()

    row = run_dca_record(
        protein_id="shallow",
        normalized_msa_path=msa_path,
        neff=4.0,
        structure_truth_path=truth_path,
        output_path=tmp_path / "dca.jsonl",
        adapter=adapter,
        settings=DcaRunSettings(bootstrap_replicates=10, seed=11),
        provenance=DcaBackendProvenance(adapter.backend, adapter.version, "test-v1"),
        resume=False,
    )

    assert adapter.calls == 0
    assert row["evolutionary_signal"]["status"] == "dca_insufficient_depth"
    assert row["evolutionary_signal"]["bootstrap_top_l_jaccard"] is None
    assert row["baseline_contact"]["status"] == "dca_insufficient_depth"
    assert row["baseline_contact"]["long_range_precision_at_l"] is None
