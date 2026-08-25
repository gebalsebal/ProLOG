import json
from pathlib import Path

import numpy as np
import pytest

import esmfold_experiment.dca as dca_module
from esmfold_experiment.dca import (
    DCA_RUNTIME_DEPENDENCIES,
    DcaBackendProvenance,
    DcaRunSettings,
    PydcaMfDcaAdapter,
    PYDCA_UPSTREAM_COMMIT,
    VerifiedPydcaRuntime,
    apc_correct,
    bootstrap_rank_stability,
    compact_dca_records,
    deterministic_package_sha256,
    eligible_long_range_pairs,
    run_dca_record,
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


class FakeMeanFieldDca:
    init_calls = []

    def __init__(self, msa_file, biomolecule, pseudocount, seqid):
        self.init_calls.append((Path(msa_file), biomolecule, pseudocount, seqid))

    def compute_sorted_FN_APC(self):
        return [((0, 1), 1.5)]


def _verified_runtime(tmp_path: Path) -> VerifiedPydcaRuntime:
    return VerifiedPydcaRuntime(
        backend="pydca.meanfield_dca.meanfield_dca.MeanFieldDCA",
        version=PYDCA_UPSTREAM_COMMIT,
        package_sha256="a" * 64,
        module_root=tmp_path / "site-packages" / "pydca",
        class_file=tmp_path / "site-packages" / "pydca" / "meanfield_dca.py",
        attestation_path=tmp_path / "attestation.json",
        _verification_token=dca_module._VERIFIED_RUNTIME_TOKEN,
    )


def test_pydca_adapter_writes_normalized_fasta_and_returns_symmetric_finite_scores(
    tmp_path: Path,
) -> None:
    msa = np.asarray([list("AC"), list("A-")], dtype="U1")
    adapter = PydcaMfDcaAdapter(
        mean_field_dca_class=FakeMeanFieldDca,
        attestation=_verified_runtime(tmp_path),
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


@pytest.mark.parametrize("protein_id", ["../../escaped", "/tmp/task7-absolute-escape"])
def test_adapter_hashes_hostile_protein_ids_and_never_writes_outside_work_root(
    tmp_path: Path, protein_id: str
) -> None:
    work_root = tmp_path / "work"
    adapter = PydcaMfDcaAdapter(
        mean_field_dca_class=FakeMeanFieldDca,
        attestation=_verified_runtime(tmp_path),
        work_root=work_root,
    )

    adapter.score(np.asarray([list("AC"), list("A-")]), run_name=protein_id)
    alignment = adapter.alignment_path(protein_id)

    alignment.resolve().relative_to(work_root.resolve())
    assert protein_id not in str(alignment)
    assert alignment.exists()
    assert not (tmp_path / "escaped").exists()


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
                "schema_version": 1,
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


class FakeAdapter:
    def __init__(self, tmp_path: Path):
        self.calls = 0
        self.work_root = tmp_path / "backend-work"
        self.runtime = _verified_runtime(tmp_path)
        self.backend = self.runtime.backend
        self.version = self.runtime.version
        self.package_sha256 = self.runtime.package_sha256
        self.pseudocount = 0.5
        self.sequence_identity = 0.8

    def score(self, msa: np.ndarray, *, run_name: str) -> np.ndarray:
        self.calls += 1
        return _scores(msa.shape[1])

    def alignment_path(self, run_name: str) -> Path:
        digest = dca_module._run_key_digest(run_name)
        return self.work_root / digest[:2] / digest / "normalized_msa.fasta"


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
    adapter = FakeAdapter(tmp_path)

    row = run_dca_record(
        protein_id="p1",
        normalized_msa_path=msa_path,
        neff=40.0,
        structure_truth_path=truth_path,
        output_path=output,
        adapter=adapter,
        settings=DcaRunSettings(bootstrap_replicates=2, seed=11),
        provenance=DcaBackendProvenance(
            backend=adapter.backend,
            version=adapter.version,
            package_sha256=adapter.package_sha256,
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
    assert np.isfinite(row["evolutionary_signal"]["bootstrap_top_l_jaccard"])
    assert row["execution_provenance"]["backend_alignment_key_sha256"] == (
        dca_module._run_key_digest("p1")
    )
    assert "p1" not in row["execution_provenance"]["backend_alignment_path"]
    persisted = [json.loads(line) for line in output.read_text().splitlines()]
    assert persisted == [row]

    resumed = run_dca_record(
        protein_id="p1",
        normalized_msa_path=msa_path,
        neff=40.0,
        structure_truth_path=truth_path,
        output_path=output,
        adapter=adapter,
        settings=DcaRunSettings(bootstrap_replicates=2, seed=11),
        provenance=DcaBackendProvenance(
            adapter.backend, adapter.version, adapter.package_sha256, "test-v1"
        ),
        resume=True,
    )
    assert resumed == row
    assert adapter.calls == 3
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
    adapter = FakeAdapter(tmp_path)

    row = run_dca_record(
        protein_id="shallow",
        normalized_msa_path=msa_path,
        neff=4.0,
        structure_truth_path=truth_path,
        output_path=tmp_path / "dca.jsonl",
        adapter=adapter,
        settings=DcaRunSettings(bootstrap_replicates=10, seed=11),
        provenance=DcaBackendProvenance(
            adapter.backend, adapter.version, adapter.package_sha256, "test-v1"
        ),
        resume=False,
    )

    assert adapter.calls == 0
    assert row["evolutionary_signal"]["status"] == "dca_insufficient_depth"
    assert row["evolutionary_signal"]["bootstrap_top_l_jaccard"] is None
    assert row["baseline_contact"]["status"] == "dca_insufficient_depth"
    assert row["baseline_contact"]["long_range_precision_at_l"] is None


def test_runner_rejects_backend_provenance_that_disagrees_with_attestation(
    tmp_path: Path,
) -> None:
    msa = _msa()
    msa_path = tmp_path / "p1.a3m"
    msa_path.write_text(
        "".join(f">s{i}\n{''.join(row)}\n" for i, row in enumerate(msa)),
        encoding="utf-8",
    )
    adapter = FakeAdapter(tmp_path)

    with pytest.raises(ValueError, match="backend provenance does not match"):
        run_dca_record(
            protein_id="p1",
            normalized_msa_path=msa_path,
            neff=40.0,
            structure_truth_path=None,
            output_path=tmp_path / "dca.jsonl",
            adapter=adapter,
            settings=DcaRunSettings(bootstrap_replicates=2),
            provenance=DcaBackendProvenance(
                adapter.backend, "wrong", adapter.package_sha256, "test-v1"
            ),
            resume=False,
        )


def test_compaction_exports_only_exact_expected_cohort_and_leaves_stale_records_inert(
    tmp_path: Path,
) -> None:
    output = tmp_path / "dca.jsonl"
    adapter = FakeAdapter(tmp_path)
    provenance = DcaBackendProvenance(
        adapter.backend, adapter.version, adapter.package_sha256, "test-v1"
    )
    for protein_id in ("p1", "p2"):
        msa_path = tmp_path / f"{protein_id}.a3m"
        msa = _msa()
        msa_path.write_text(
            "".join(f">s{i}\n{''.join(row)}\n" for i, row in enumerate(msa)),
            encoding="utf-8",
        )
        run_dca_record(
            protein_id=protein_id,
            normalized_msa_path=msa_path,
            neff=40.0,
            structure_truth_path=None,
            output_path=output,
            adapter=adapter,
            settings=DcaRunSettings(bootstrap_replicates=2),
            provenance=provenance,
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
