import importlib.util
import json
import sys
import types
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import esmfold_experiment.dca as dca_module
from esmfold_experiment.dca import (
    DCA_RUNTIME_DEPENDENCIES,
    DcaRunSettings,
    PydcaMfDcaAdapter,
    PYDCA_UPSTREAM_COMMIT,
    VerifiedPydcaRuntime,
    _run_dca_record_for_test,
    _verify_mean_field_dca_class,
    apc_correct,
    bootstrap_rank_stability,
    compact_dca_records,
    deterministic_package_sha256,
    eligible_long_range_pairs,
    pydca_pairs_to_matrix,
    run_dca_record,
    safe_alignment_path,
    summarize_dca_signal,
    verify_pydca_runtime,
)


def _scores(length: int = 26) -> np.ndarray:
    scores = np.zeros((length, length), dtype=np.float64)
    scores[0, 24] = scores[24, 0] = 9.0
    scores[0, 25] = scores[25, 0] = 5.0
    scores[1, 25] = scores[25, 1] = 1.0
    return scores


def _msa(depth: int = 40, length: int = 26) -> np.ndarray:
    alphabet = np.asarray(list("ACDEFGHIKLMNPQRSTVWY"), dtype="U1")
    rows = [
        alphabet[
            (
                np.arange(length) * (row % (len(alphabet) - 1) + 1)
                + row // (len(alphabet) - 1)
            )
            % len(alphabet)
        ]
        for row in range(depth)
    ]
    return np.asarray(rows, dtype="U1")


REAL_DCA_ATTESTATION = (
    Path(__file__).parents[1] / ".venv-dca" / "dca-runtime-attestation.json"
)
HAS_REAL_PYDCA = (
    REAL_DCA_ATTESTATION.exists() and importlib.util.find_spec("pydca") is not None
)


def _write_msa(path: Path, msa: np.ndarray) -> None:
    path.write_text(
        "".join(f">s{i}\n{''.join(row)}\n" for i, row in enumerate(msa)),
        encoding="utf-8",
    )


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
    for invalid in (0, 1, 1.5, True):
        with pytest.raises(ValueError, match="bootstrap_replicates.*integer.*at least 2"):
            DcaRunSettings(bootstrap_replicates=invalid)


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


def _verified_runtime(tmp_path: Path) -> VerifiedPydcaRuntime:
    return VerifiedPydcaRuntime(
        backend="pydca.meanfield_dca.meanfield_dca.MeanFieldDCA",
        version=PYDCA_UPSTREAM_COMMIT,
        package_sha256="a" * 64,
        module_root=tmp_path / "site-packages" / "pydca",
        class_file=tmp_path / "site-packages" / "pydca" / "meanfield_dca.py",
        class_file_sha256="b" * 64,
        class_runtime_sha256="c" * 64,
        attestation_path=tmp_path / "attestation.json",
        _verification_token=dca_module._VERIFIED_RUNTIME_TOKEN,
    )


def test_pydca_pair_list_parser_returns_complete_symmetric_finite_matrix() -> None:
    ranked = [((0, 1), 1.5), ((0, 2), -0.25), ((1, 2), 2.0)]

    scores = pydca_pairs_to_matrix(ranked, length=3)

    np.testing.assert_allclose(scores, scores.T)
    assert scores.shape == (3, 3)
    assert np.isfinite(scores).all()
    assert scores[0, 1] == pytest.approx(1.5)
    assert scores[0, 2] == pytest.approx(-0.25)
    assert scores[1, 2] == pytest.approx(2.0)


def test_pydca_pair_list_parser_rejects_missing_duplicate_or_invalid_pairs() -> None:
    with pytest.raises(ValueError, match="every residue pair"):
        pydca_pairs_to_matrix([((0, 1), 1.0)], length=3)
    with pytest.raises(ValueError, match="invalid or duplicate"):
        pydca_pairs_to_matrix([((0, 1), 1.0), ((0, 1), 2.0)], length=2)
    with pytest.raises(ValueError, match="non-finite"):
        pydca_pairs_to_matrix([((0, 1), np.nan)], length=2)


def test_canonical_code_digest_ignores_file_and_line_metadata() -> None:
    def example(value: int = 3) -> int:
        return value + 2

    relocated = example.__code__.replace(
        co_filename="/unrelated/runtime/path.py", co_firstlineno=9999
    )

    assert dca_module._canonical_code_object(example.__code__) == (
        dca_module._canonical_code_object(relocated)
    )


def test_canonical_code_digest_fails_closed_on_unsupported_constant() -> None:
    def example() -> None:
        return None

    unsupported = example.__code__.replace(co_consts=(None, object()))

    with pytest.raises(ValueError, match="unsupported immutable code constant"):
        dca_module._canonical_code_object(unsupported)


@pytest.mark.skipif(not HAS_REAL_PYDCA, reason="requires the attested .venv-dca runtime")
def test_real_pydca_class_fingerprint_is_stable_after_repeated_scores(
    tmp_path: Path,
) -> None:
    from pydca.meanfield_dca.meanfield_dca import MeanFieldDCA

    adapter = PydcaMfDcaAdapter(
        work_root=tmp_path / "work", attestation_path=REAL_DCA_ATTESTATION
    )
    msa = _msa(depth=40, length=26)

    before = dca_module.mean_field_dca_class_fingerprint(MeanFieldDCA)
    first = adapter.score(msa, run_name="fingerprint-first")
    after_first = dca_module.mean_field_dca_class_fingerprint(MeanFieldDCA)
    second = adapter.score(msa, run_name="fingerprint-second")
    after_second = dca_module.mean_field_dca_class_fingerprint(MeanFieldDCA)

    assert before == after_first == after_second
    np.testing.assert_allclose(first, first.T)
    np.testing.assert_allclose(second, second.T)


@pytest.mark.skipif(not HAS_REAL_PYDCA, reason="requires the attested .venv-dca runtime")
def test_real_run_dca_record_recomputes_two_bootstraps_with_finite_stability(
    tmp_path: Path,
) -> None:
    msa = _msa(depth=40, length=26)
    assert len({"".join(row) for row in msa}) == 40
    msa_path = tmp_path / "real.a3m"
    _write_msa(msa_path, msa)
    adapter = PydcaMfDcaAdapter(
        work_root=tmp_path / "work", attestation_path=REAL_DCA_ATTESTATION
    )

    row = run_dca_record(
        protein_id="real-eligible",
        normalized_msa_path=msa_path,
        neff=40.0,
        structure_truth_path=None,
        output_path=tmp_path / "dca.jsonl",
        adapter=adapter,
        settings=DcaRunSettings(bootstrap_replicates=2, seed=711),
        code_version="real-runtime-regression-v1",
        resume=False,
    )

    signal = row["evolutionary_signal"]
    assert signal["status"] == "ok"
    assert signal["bootstrap_top_l_jaccard"] is not None
    assert np.isfinite(signal["bootstrap_top_l_jaccard"])


@pytest.mark.parametrize("protein_id", ["../../escaped", "/tmp/task7-absolute-escape"])
def test_adapter_hashes_hostile_protein_ids_and_never_writes_outside_work_root(
    tmp_path: Path, protein_id: str
) -> None:
    work_root = tmp_path / "work"
    alignment = safe_alignment_path(work_root, protein_id)
    alignment.parent.mkdir(parents=True)
    alignment.write_text("safe\n", encoding="utf-8")

    alignment.resolve().relative_to(work_root.resolve())
    assert protein_id not in str(alignment)
    assert alignment.exists()
    assert not (tmp_path / "escaped").exists()


class NotPydca:
    backend = "pydca.meanfield_dca.meanfield_dca.MeanFieldDCA"
    version = PYDCA_UPSTREAM_COMMIT
    package_sha256 = dca_module.PYDCA_PACKAGE_SHA256
    pseudocount = 0.5
    sequence_identity = 0.8

    def score(self, msa: np.ndarray, *, run_name: str) -> np.ndarray:
        return np.full((msa.shape[1], msa.shape[1]), 123.0)


def test_production_adapter_cannot_inject_not_pydca_and_class_binding_rejects_it(
    tmp_path: Path,
) -> None:
    with pytest.raises(TypeError):
        PydcaMfDcaAdapter(
            work_root=tmp_path,
            attestation_path=tmp_path / "valid-attestation.json",
            mean_field_dca_class=NotPydca,
        )
    with pytest.raises(ValueError, match="MeanFieldDCA.*module|source path"):
        _verify_mean_field_dca_class(_verified_runtime(tmp_path), NotPydca)


def test_spoofed_official_module_class_is_rejected_by_runtime_code_fingerprint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module_name = "pydca.meanfield_dca.meanfield_dca"
    fake_module = types.ModuleType(module_name)
    fake_module.__file__ = __file__
    monkeypatch.setitem(sys.modules, module_name, fake_module)
    spoofed = type(
        "MeanFieldDCA",
        (),
        {
            "__module__": module_name,
            "compute_sorted_FN_APC": lambda self: [((0, 1), 123.0)],
        },
    )
    runtime = replace(
        _verified_runtime(Path(__file__).parent),
        class_file=Path(__file__).resolve(),
        class_file_sha256=dca_module._sha256(Path(__file__)),
        class_runtime_sha256="0" * 64,
    )

    with pytest.raises(ValueError, match="source path"):
        _verify_mean_field_dca_class(_verified_runtime(Path(__file__).parent), spoofed)
    with pytest.raises(ValueError, match="source hash"):
        _verify_mean_field_dca_class(
            replace(runtime, class_file_sha256="0" * 64), spoofed
        )
    with pytest.raises(ValueError, match="runtime code fingerprint"):
        _verify_mean_field_dca_class(runtime, spoofed)


def _write_attestation_fixture(tmp_path: Path) -> tuple[Path, Path, Path, str]:
    source_repo = tmp_path / "source"
    source_package = source_repo / "pydca"
    installed = tmp_path / "venv" / "lib" / "python3.10" / "site-packages" / "pydca"
    for root in (source_package, installed):
        (root / "meanfield_dca").mkdir(parents=True)
        (root / "__init__.py").write_text("", encoding="utf-8")
        (root / "meanfield_dca" / "meanfield_dca.py").write_text(
            "class MeanFieldDCA:\n    pass\n", encoding="utf-8"
        )
    package_hash = deterministic_package_sha256(source_package)
    attestation = tmp_path / "attestation.json"
    attestation.write_text(
        json.dumps(
            {
                "schema_version": dca_module.ATTESTATION_SCHEMA_VERSION,
                "backend": "pydca.meanfield_dca.meanfield_dca.MeanFieldDCA",
                "source_commit": PYDCA_UPSTREAM_COMMIT,
                "source_repository": "https://github.com/KIT-MBS/pydca.git",
                "source_repository_root": str(source_repo),
                "source_package_sha256": package_hash,
                "installed_module_root": str(installed),
                "installed_package_sha256": package_hash,
                "class_file_relative": "meanfield_dca/meanfield_dca.py",
                "class_file_sha256": dca_module._sha256(
                    installed / "meanfield_dca" / "meanfield_dca.py"
                ),
                "class_runtime_sha256": "c" * 64,
                "python_version": "3.10.20",
                "python_implementation": dca_module.platform.python_implementation(),
                "dependencies": DCA_RUNTIME_DEPENDENCIES,
                "installed_distributions": {"fixture": "1.0"},
                "installed_distributions_sha256": dca_module._canonical_digest(
                    {"distributions": {"fixture": "1.0"}}
                ),
            }
        ),
        encoding="utf-8",
    )
    return attestation, source_repo, installed, package_hash


def test_runtime_attestation_verifies_commit_hash_import_path_and_dependencies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    attestation, source_repo, installed, package_hash = _write_attestation_fixture(tmp_path)
    monkeypatch.setattr(dca_module, "PYDCA_PACKAGE_SHA256", package_hash)

    verified = verify_pydca_runtime(
        attestation,
        module_root=installed,
        class_file=installed / "meanfield_dca" / "meanfield_dca.py",
        python_version="3.10.20",
        dependency_versions=DCA_RUNTIME_DEPENDENCIES,
        installed_distributions={"fixture": "1.0"},
        git_identity=lambda root: (PYDCA_UPSTREAM_COMMIT, True),
    )

    assert verified.package_sha256 == package_hash
    assert verified.version == PYDCA_UPSTREAM_COMMIT
    assert verified.module_root == installed.resolve()
    assert source_repo.exists()


def test_runtime_attestation_fails_closed_when_absent_tampered_or_wrong_module(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    attestation, _, installed, package_hash = _write_attestation_fixture(tmp_path)
    monkeypatch.setattr(dca_module, "PYDCA_PACKAGE_SHA256", package_hash)
    kwargs = {
        "python_version": "3.10.20",
        "dependency_versions": DCA_RUNTIME_DEPENDENCIES,
        "installed_distributions": {"fixture": "1.0"},
        "git_identity": lambda root: (PYDCA_UPSTREAM_COMMIT, True),
    }
    with pytest.raises(FileNotFoundError):
        verify_pydca_runtime(tmp_path / "missing.json", **kwargs)

    with pytest.raises(ValueError, match="dirty or at the wrong commit"):
        verify_pydca_runtime(
            attestation,
            module_root=installed,
            class_file=installed / "meanfield_dca" / "meanfield_dca.py",
            git_identity=lambda root: (PYDCA_UPSTREAM_COMMIT, False),
            python_version="3.10.20",
            dependency_versions=DCA_RUNTIME_DEPENDENCIES,
            installed_distributions={"fixture": "1.0"},
        )

    with pytest.raises(ValueError, match="Python version"):
        verify_pydca_runtime(
            attestation,
            module_root=installed,
            class_file=installed / "meanfield_dca" / "meanfield_dca.py",
            python_version="3.10.19",
            dependency_versions=DCA_RUNTIME_DEPENDENCIES,
            installed_distributions={"fixture": "1.0"},
            git_identity=lambda root: (PYDCA_UPSTREAM_COMMIT, True),
        )

    wrong = tmp_path / "other" / "pydca"
    wrong.mkdir(parents=True)
    wrong_class = wrong / "meanfield_dca.py"
    wrong_class.write_text("class MeanFieldDCA: pass\n", encoding="utf-8")
    with pytest.raises(ValueError, match="imported pydca module root"):
        verify_pydca_runtime(
            attestation, module_root=wrong, class_file=wrong_class, **kwargs
        )

    (installed / "__init__.py").write_text("# tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="installed pydca package hash"):
        verify_pydca_runtime(
            attestation,
            module_root=installed,
            class_file=installed / "meanfield_dca" / "meanfield_dca.py",
            **kwargs,
        )


class FakeScoreBackend:
    def __init__(self, tmp_path: Path):
        self.calls = 0
        self.work_root = tmp_path / "backend-work"

    def score(self, msa: np.ndarray, *, run_name: str) -> np.ndarray:
        self.calls += 1
        return _scores(msa.shape[1])

    def alignment_path(self, run_name: str) -> Path:
        return safe_alignment_path(self.work_root, run_name)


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
    backend = FakeScoreBackend(tmp_path)

    row = _run_dca_record_for_test(
        protein_id="p1",
        normalized_msa_path=msa_path,
        neff=40.0,
        structure_truth_path=truth_path,
        output_path=output,
        score_function=backend.score,
        alignment_path_function=backend.alignment_path,
        settings=DcaRunSettings(bootstrap_replicates=2, seed=11),
        code_version="test-v1",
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
    assert row["backend"] == "test-only.dca.ScoreFunction"
    assert "pydca" not in row["backend"]
    assert not any("ood" in key.lower() for key in row)
    assert not any("precision" in key.lower() for key in row["evolutionary_signal"])
    assert np.isfinite(row["evolutionary_signal"]["bootstrap_top_l_jaccard"])
    assert row["execution_provenance"]["backend_alignment_key_sha256"] == (
        dca_module._run_key_digest("p1")
    )
    assert "p1" not in row["execution_provenance"]["backend_alignment_path"]
    persisted = [json.loads(line) for line in output.read_text().splitlines()]
    assert persisted == [row]

    resumed = _run_dca_record_for_test(
        protein_id="p1",
        normalized_msa_path=msa_path,
        neff=40.0,
        structure_truth_path=truth_path,
        output_path=output,
        score_function=backend.score,
        alignment_path_function=backend.alignment_path,
        settings=DcaRunSettings(bootstrap_replicates=2, seed=11),
        code_version="test-v1",
        resume=True,
    )
    assert resumed == row
    assert backend.calls == 3
    assert set(row["resume_inputs"]) >= {
        "protein_id",
        "normalized_msa_sha256",
        "neff",
        "structure_truth_sha256",
        "backend",
        "backend_version",
        "backend_package_sha256",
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
    backend = FakeScoreBackend(tmp_path)

    row = _run_dca_record_for_test(
        protein_id="shallow",
        normalized_msa_path=msa_path,
        neff=4.0,
        structure_truth_path=truth_path,
        output_path=tmp_path / "dca.jsonl",
        score_function=backend.score,
        alignment_path_function=backend.alignment_path,
        settings=DcaRunSettings(bootstrap_replicates=10, seed=11),
        code_version="test-v1",
        resume=False,
    )

    assert backend.calls == 0
    assert row["evolutionary_signal"]["status"] == "dca_insufficient_depth"
    assert row["evolutionary_signal"]["bootstrap_top_l_jaccard"] is None
    assert row["baseline_contact"]["status"] == "dca_insufficient_depth"
    assert row["baseline_contact"]["long_range_precision_at_l"] is None


def test_production_runner_rejects_metadata_forgery_adapter_before_scoring(
    tmp_path: Path,
) -> None:
    msa = _msa()
    msa_path = tmp_path / "p1.a3m"
    msa_path.write_text(
        "".join(f">s{i}\n{''.join(row)}\n" for i, row in enumerate(msa)),
        encoding="utf-8",
    )
    adapter = NotPydca()

    with pytest.raises(TypeError, match="exact verified PydcaMfDcaAdapter"):
        run_dca_record(
            protein_id="p1",
            normalized_msa_path=msa_path,
            neff=40.0,
            structure_truth_path=None,
            output_path=tmp_path / "dca.jsonl",
            adapter=adapter,
            settings=DcaRunSettings(bootstrap_replicates=2),
            code_version="test-v1",
            resume=False,
        )


def test_compaction_exports_only_exact_expected_cohort_and_leaves_stale_records_inert(
    tmp_path: Path,
) -> None:
    output = tmp_path / "dca.jsonl"
    backend = FakeScoreBackend(tmp_path)
    for protein_id in ("p1", "p2"):
        msa_path = tmp_path / f"{protein_id}.a3m"
        msa = _msa()
        msa_path.write_text(
            "".join(f">s{i}\n{''.join(row)}\n" for i, row in enumerate(msa)),
            encoding="utf-8",
        )
        _run_dca_record_for_test(
            protein_id=protein_id,
            normalized_msa_path=msa_path,
            neff=40.0,
            structure_truth_path=None,
            output_path=output,
            score_function=backend.score,
            alignment_path_function=backend.alignment_path,
            settings=DcaRunSettings(bootstrap_replicates=2),
            code_version="test-v1",
            resume=False,
            compact=False,
        )

    rows = compact_dca_records(output, ["p1"])

    assert [row["protein_id"] for row in rows] == ["p1"]
    assert [json.loads(line)["protein_id"] for line in output.read_text().splitlines()] == [
        "p1"
    ]
    manifest = json.loads(output.with_suffix(".manifest.json").read_text())
    assert manifest["ordered_protein_ids"] == ["p1"]
    assert manifest["input_digest"]
