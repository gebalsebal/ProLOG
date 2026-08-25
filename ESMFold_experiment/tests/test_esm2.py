import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from esmfold_experiment.config import load_config
from esmfold_experiment.esm2 import (
    ESM2_SCHEMA_VERSION,
    Esm2RecordStore,
    Esm2Provenance,
    Esm2RunSettings,
    LoadedEsm2,
    compact_esm2_records,
    model_token_limit,
    resolve_model_name,
    run_esm2_records,
)


class FakeCudaOom(RuntimeError):
    pass


class FakeAlphabet:
    cls_idx = 0
    padding_idx = 1
    eos_idx = 2
    mask_idx = 3

    def get_batch_converter(self):
        def convert(records):
            labels = [record[0] for record in records]
            sequences = [record[1] for record in records]
            encoded = []
            for sequence in sequences:
                encoded.append([self.cls_idx, *range(4, 4 + len(sequence)), self.eos_idx])
            return labels, sequences, np.asarray(encoded, dtype=np.int64)

        return convert


class FakeModel:
    cls_idx = 0
    padding_idx = 1
    eos_idx = 2
    mask_idx = 3

    def __init__(self, *, max_positions=32, ppl_oom_above=None, contact_error=None):
        self.max_positions = max_positions
        self.ppl_oom_above = ppl_oom_above
        self.contact_error = contact_error
        self.contact_calls = 0
        self.forward_batch_sizes = []
        self.eval_calls = 0

    def eval(self):
        self.eval_calls += 1
        return self

    def predict_contacts(self, tokens):
        self.contact_calls += 1
        if self.contact_error is not None:
            raise self.contact_error
        length = tokens.shape[1] - 2
        scores = np.zeros((1, length, length), dtype=np.float64)
        if length >= 25:
            scores[0, 0, 24] = scores[0, 24, 0] = 0.9
        return scores

    def __call__(self, tokens):
        batch_size, token_count = tokens.shape
        self.forward_batch_sizes.append(batch_size)
        if self.ppl_oom_above is not None and batch_size > self.ppl_oom_above:
            raise FakeCudaOom("CUDA out of memory")
        vocabulary_size = 64
        logits = np.zeros((batch_size, token_count, vocabulary_size), dtype=np.float64)
        for row in range(batch_size):
            masked = np.flatnonzero(tokens[row] == self.mask_idx)
            assert masked.size == 1
            position = int(masked[0])
            logits[row, position, position + 3] = 2.0
        return {"logits": logits}


def _truth(path: Path, length: int = 25) -> Path:
    contacts = np.zeros((length, length), dtype=bool)
    valid = np.ones((length, length), dtype=bool)
    if length >= 25:
        contacts[0, 24] = contacts[24, 0] = True
    np.savez(path, contacts=contacts, valid_mask=valid)
    return path


def _provenance(**updates) -> Esm2Provenance:
    values = {
        "fair_esm_version": "2.0.0",
        "torch_version": "2.7.1+cu128",
        "cuda_version": "12.8",
        "checkpoint_url": "https://example.invalid/model.pt",
        "checkpoint_sha256": "a" * 64,
        "contact_head_sha256": "b" * 64,
        "code_version": "test-code-v1",
    }
    values.update(updates)
    return Esm2Provenance(**values)


def _settings(**updates) -> Esm2RunSettings:
    values = {
        "position_batch_size": 4,
        "minimum_position_batch_size": 1,
        "ppl_oom_retry_limit": 4,
        "contact_distance_angstrom": 8.0,
        "long_range_separation": 24,
        "seed": 17,
    }
    values.update(updates)
    return Esm2RunSettings(**values)


def _inputs(tmp_path: Path, sequence="A" * 25):
    artifact = _truth(tmp_path / "protein.npz", len(sequence))
    proteins = pd.DataFrame(
        [{"protein_id": "p1", "sequence": sequence, "length": len(sequence)}]
    )
    structures = pd.DataFrame(
        [{"protein_id": "p1", "status": "ok", "artifact_path": str(artifact)}]
    )
    return proteins, structures, artifact


def _run(tmp_path: Path, model: FakeModel, **updates):
    proteins, structures, _ = _inputs(tmp_path)
    arguments = {
        "proteins": proteins,
        "structures": structures,
        "model_name": "esm2_t30_150M_UR50D",
        "loaded": LoadedEsm2(model=model, alphabet=FakeAlphabet(), device="cpu"),
        "output_path": tmp_path / "esm2.jsonl",
        "settings": _settings(),
        "provenance": _provenance(),
        "resume": False,
        "clear_cuda_cache": lambda: None,
        "is_cuda_oom": lambda error: isinstance(error, FakeCudaOom),
    }
    arguments.update(updates)
    return run_esm2_records(**arguments)


def test_machine_model_names_are_exact_and_700m_is_report_only() -> None:
    assert resolve_model_name("150M") == "esm2_t30_150M_UR50D"
    assert resolve_model_name("650M") == "esm2_t33_650M_UR50D"
    assert resolve_model_name("esm2_t33_650M_UR50D") == "esm2_t33_650M_UR50D"
    with pytest.raises(ValueError, match="700M-class is a report alias"):
        resolve_model_name("700M-class")


def test_contact_and_ppl_are_separate_passes_and_emit_complete_row(tmp_path: Path) -> None:
    model = FakeModel()
    rows = _run(tmp_path, model)

    assert model.contact_calls == 1
    assert model.forward_batch_sizes == [4, 4, 4, 4, 4, 4, 1]
    assert len(rows) == 1
    row = rows[0]
    assert row["protein_id"] == "p1"
    assert row["model_name"] == "esm2_t30_150M_UR50D"
    assert "model_report_alias" not in row
    assert row["length"] == 25
    assert row["pseudo_perplexity"] > 1.0
    assert row["total_nll"] > 0.0
    assert row["scored_positions"] == 25
    assert row["long_range_precision_at_l"] == 1.0
    assert row["contact_correct_count"] == 1
    assert row["contact_selected_count"] == 1
    assert row["contact_eligible_count"] == 1
    assert row["effective_position_batch_size"] == 4
    assert row["status"] == "ok"
    assert row["reason"] == ""
    assert row["schema_version"] == ESM2_SCHEMA_VERSION
    assert len(row["sequence_sha256"]) == 64
    assert len(row["structure_truth_sha256"]) == 64
    assert row["checkpoint_sha256"] == "a" * 64
    assert row["contact_head_sha256"] == "b" * 64
    persisted = [json.loads(line) for line in (tmp_path / "esm2.jsonl").read_text().splitlines()]
    assert persisted == rows


def test_each_completed_protein_is_committed_before_later_failure(tmp_path: Path) -> None:
    proteins, structures, artifact = _inputs(tmp_path)
    proteins = pd.concat(
        [proteins, pd.DataFrame([{"protein_id": "p2", "sequence": "A" * 25, "length": 25}])],
        ignore_index=True,
    )
    structures = pd.concat(
        [
            structures,
            pd.DataFrame(
                [{"protein_id": "p2", "status": "ok", "artifact_path": str(artifact)}]
            ),
        ],
        ignore_index=True,
    )
    model = FakeModel()
    original_predict = model.predict_contacts

    def fail_second(tokens):
        if model.contact_calls == 1:
            raise ValueError("unexpected contact failure")
        return original_predict(tokens)

    model.predict_contacts = fail_second
    with pytest.raises(ValueError, match="unexpected contact failure"):
        run_esm2_records(
            proteins=proteins,
            structures=structures,
            model_name="esm2_t30_150M_UR50D",
            loaded=LoadedEsm2(model, FakeAlphabet(), "cpu"),
            output_path=tmp_path / "esm2.jsonl",
            settings=_settings(),
            provenance=_provenance(),
            resume=False,
            clear_cuda_cache=lambda: None,
            is_cuda_oom=lambda error: isinstance(error, FakeCudaOom),
        )
    output = tmp_path / "esm2.jsonl"
    assert not output.exists()
    record_files = sorted((tmp_path / "esm2.jsonl.records").glob("*.json"))
    assert len(record_files) == 1
    persisted = json.loads(record_files[0].read_text(encoding="utf-8"))
    assert (persisted["protein_id"], persisted["status"]) == ("p1", "ok")


def test_resume_skips_matching_row_and_reruns_stale_digest(tmp_path: Path) -> None:
    model = FakeModel()
    _run(tmp_path, model)
    calls_after_first_run = (model.contact_calls, list(model.forward_batch_sizes))
    _run(tmp_path, model, resume=True)
    assert (model.contact_calls, model.forward_batch_sizes) == calls_after_first_run

    _run(tmp_path, model, resume=True, provenance=_provenance(code_version="test-code-v2"))
    assert model.contact_calls == calls_after_first_run[0] + 1
    persisted = [json.loads(line) for line in (tmp_path / "esm2.jsonl").read_text().splitlines()]
    assert len(persisted) == 1
    assert persisted[0]["code_version"] == "test-code-v2"


def test_resume_signature_binds_sequence_truth_model_thresholds_and_schema(tmp_path: Path) -> None:
    model = FakeModel()
    rows = _run(tmp_path, model)
    row = rows[0]
    expected_inputs = {
        "sequence_sha256",
        "structure_truth_sha256",
        "checkpoint_sha256",
        "contact_head_sha256",
        "contact_distance_angstrom",
        "long_range_separation",
        "position_batch_size",
        "minimum_position_batch_size",
        "ppl_oom_retry_limit",
        "seed",
        "schema_version",
        "code_version",
        "model_name",
        "fair_esm_version",
        "torch_version",
        "cuda_version",
        "checkpoint_url",
        "contact_head_url",
        "maximum_token_count",
    }
    assert expected_inputs <= set(row["resume_inputs"])
    canonical = json.dumps(row["resume_inputs"], sort_keys=True, separators=(",", ":"))
    assert row["resume_signature"] == hashlib.sha256(canonical.encode()).hexdigest()


def test_unsupported_length_records_explicit_status_without_truncation(tmp_path: Path) -> None:
    proteins, structures, _ = _inputs(tmp_path, sequence="A" * 7)
    model = FakeModel(max_positions=8)
    rows = run_esm2_records(
        proteins=proteins,
        structures=structures,
        model_name="esm2_t30_150M_UR50D",
        loaded=LoadedEsm2(model, FakeAlphabet(), "cpu"),
        output_path=tmp_path / "esm2.jsonl",
        settings=_settings(),
        provenance=_provenance(),
        resume=False,
        clear_cuda_cache=lambda: None,
        is_cuda_oom=lambda error: isinstance(error, FakeCudaOom),
    )
    assert rows[0]["status"] == "unsupported_length"
    assert rows[0]["token_count"] == 9
    assert "maximum token count 8" in rows[0]["reason"]
    assert model.contact_calls == 0
    assert model.forward_batch_sizes == []


def test_ppl_cuda_oom_halves_only_position_batch_and_clears_cache(tmp_path: Path) -> None:
    model = FakeModel(ppl_oom_above=2)
    clears = []
    rows = _run(
        tmp_path,
        model,
        settings=_settings(position_batch_size=8, minimum_position_batch_size=2),
        clear_cuda_cache=lambda: clears.append(True),
    )
    assert model.contact_calls == 1
    assert model.forward_batch_sizes[:3] == [8, 4, 2]
    assert rows[0]["effective_position_batch_size"] == 2
    assert rows[0]["status"] == "ok"
    assert len(clears) == 2


def test_contact_oom_is_distinct_and_non_oom_errors_escape(tmp_path: Path) -> None:
    oom_rows = _run(tmp_path, FakeModel(contact_error=FakeCudaOom("CUDA out of memory")))
    assert oom_rows[0]["status"] == "contact_oom"
    assert oom_rows[0]["scored_positions"] == 0

    other_dir = tmp_path / "other"
    other_dir.mkdir()
    with pytest.raises(RuntimeError, match="kernel launch failed"):
        _run(other_dir, FakeModel(contact_error=RuntimeError("kernel launch failed")))


def test_ppl_oom_retry_limit_records_failure_at_effective_batch(tmp_path: Path) -> None:
    model = FakeModel(ppl_oom_above=0)
    rows = _run(
        tmp_path,
        model,
        settings=_settings(
            position_batch_size=8,
            minimum_position_batch_size=2,
            ppl_oom_retry_limit=2,
        ),
    )
    assert model.forward_batch_sizes == [8, 4, 2]
    assert rows[0]["status"] == "ppl_oom"
    assert rows[0]["effective_position_batch_size"] == 2
    assert "after 2 retries" in rows[0]["reason"]


def test_primary_config_pins_esm2_cache_and_oom_policy() -> None:
    config = load_config(Path(__file__).parents[1] / "configs" / "experiment1.yaml")
    assert config.esm2.model_cache == Path("/home/nas/ESMFold_experiment/models")
    assert config.esm2.models == (
        "esm2_t30_150M_UR50D",
        "esm2_t33_650M_UR50D",
    )
    assert config.esm2.position_batch_size == 32
    assert config.esm2.minimum_position_batch_size == 1
    assert config.esm2.ppl_oom_retry_limit == 5
    assert config.esm2.seed == 17


def test_released_esm2_models_use_checkpoint_validated_1024_token_limit() -> None:
    assert model_token_limit("esm2_t30_150M_UR50D") == 1024
    assert model_token_limit("esm2_t33_650M_UR50D") == 1024


def test_resume_reruns_when_fair_esm_version_changes(tmp_path: Path) -> None:
    model = FakeModel()
    _run(tmp_path, model)
    contact_calls = model.contact_calls
    _run(
        tmp_path,
        model,
        resume=True,
        provenance=_provenance(fair_esm_version="2.0.1"),
    )
    assert model.contact_calls == contact_calls + 1


@pytest.mark.parametrize(
    ("field", "changed"),
    [
        ("fair_esm_version", "2.0.1"),
        ("torch_version", "2.7.2+cu128"),
        ("cuda_version", "12.9"),
        ("checkpoint_url", "https://example.invalid/repacked-model.pt"),
        ("checkpoint_sha256", "c" * 64),
        ("contact_head_url", "https://example.invalid/repacked-head.pt"),
        ("contact_head_sha256", "d" * 64),
        ("code_version", "test-code-v2"),
    ],
)
def test_resume_reruns_when_authoritative_software_provenance_changes(
    tmp_path: Path, field: str, changed: str
) -> None:
    model = FakeModel()
    _run(tmp_path, model)
    contact_calls = model.contact_calls

    _run(
        tmp_path,
        model,
        resume=True,
        provenance=_provenance(**{field: changed}),
    )

    assert model.contact_calls == contact_calls + 1


def test_malformed_unterminated_legacy_results_are_rejected(tmp_path: Path) -> None:
    (tmp_path / "esm2.jsonl").write_text(
        '{"protein_id":"p1","model_name":"esm2_t30_150M_UR50D"',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="legacy|malformed|corrupt"):
        _run(tmp_path, FakeModel(), resume=True)


def test_runtime_manifest_contains_no_machine_readable_report_alias() -> None:
    manifest_path = Path(__file__).parents[1] / "configs" / "esm2-runtime.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert "report_alias" not in json.dumps(manifest, sort_keys=True)


def _record_row(protein_id: str, model_name: str, marker: int) -> dict:
    return {
        "protein_id": protein_id,
        "model_name": model_name,
        "resume_signature": f"{marker:064x}",
        "schema_version": ESM2_SCHEMA_VERSION,
        "status": "ok",
        "marker": marker,
    }


def test_pair_write_does_not_read_or_rewrite_prior_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = Esm2RecordStore(tmp_path / "results.jsonl")
    first = _record_row("p1", "esm2_t30_150M_UR50D", 1)
    second = _record_row("p2", "esm2_t30_150M_UR50D", 2)
    store.write(first)
    first_path = store.record_path(first["protein_id"], first["model_name"])
    first_stat = first_path.stat()
    original_read_text = Path.read_text

    def reject_prior_read(path: Path, *args, **kwargs):
        if path == first_path:
            raise AssertionError("a new pair write reread the prior record")
        return original_read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", reject_prior_read)
    store.write(second)

    unchanged = first_path.stat()
    assert (unchanged.st_ino, unchanged.st_mtime_ns, unchanged.st_size) == (
        first_stat.st_ino,
        first_stat.st_mtime_ns,
        first_stat.st_size,
    )


def test_deterministic_compaction_exports_one_current_row_per_pair(tmp_path: Path) -> None:
    output = tmp_path / "results.jsonl"
    store = Esm2RecordStore(output)
    store.write(_record_row("p2", "esm2_t33_650M_UR50D", 2))
    store.write(_record_row("p1", "esm2_t30_150M_UR50D", 1))
    store.write(_record_row("p2", "esm2_t33_650M_UR50D", 3))

    rows = compact_esm2_records(output)

    assert [(row["protein_id"], row["model_name"], row["marker"]) for row in rows] == [
        ("p1", "esm2_t30_150M_UR50D", 1),
        ("p2", "esm2_t33_650M_UR50D", 3),
    ]
    exported = [json.loads(line) for line in output.read_text().splitlines()]
    assert exported == rows
    assert len(list(store.records_directory.glob("*.json"))) == 2


def test_corrupt_pair_record_is_never_silently_discarded(tmp_path: Path) -> None:
    output = tmp_path / "results.jsonl"
    store = Esm2RecordStore(output)
    row = _record_row("p1", "esm2_t30_150M_UR50D", 1)
    store.write(row)
    store.record_path(row["protein_id"], row["model_name"]).write_text(
        '{"protein_id":"p1"', encoding="utf-8"
    )

    with pytest.raises(ValueError, match="corrupt"):
        store.read(row["protein_id"], row["model_name"])
    with pytest.raises(ValueError, match="corrupt"):
        compact_esm2_records(output)


def test_compaction_rejects_record_filename_key_mismatch(tmp_path: Path) -> None:
    output = tmp_path / "results.jsonl"
    store = Esm2RecordStore(output)
    row = _record_row("p1", "esm2_t30_150M_UR50D", 1)
    store.write(row)
    expected = store.record_path(row["protein_id"], row["model_name"])
    expected.rename(store.records_directory / ("0" * 64 + ".json"))

    with pytest.raises(ValueError, match="key|filename"):
        compact_esm2_records(output)


def test_distinct_model_process_keys_never_overwrite_each_other(tmp_path: Path) -> None:
    output = tmp_path / "results.jsonl"
    store_a = Esm2RecordStore(output)
    store_b = Esm2RecordStore(output)
    row_a = _record_row("p1", "esm2_t30_150M_UR50D", 1)
    row_b = _record_row("p1", "esm2_t33_650M_UR50D", 2)

    store_a.write(row_a)
    store_b.write(row_b)
    rows = compact_esm2_records(output)

    assert store_a.record_path("p1", row_a["model_name"]) != store_b.record_path(
        "p1", row_b["model_name"]
    )
    assert [(row["model_name"], row["marker"]) for row in rows] == [
        ("esm2_t30_150M_UR50D", 1),
        ("esm2_t33_650M_UR50D", 2),
    ]


def test_resume_uses_pair_record_when_compacted_export_is_stale(tmp_path: Path) -> None:
    model = FakeModel()
    _run(tmp_path, model)
    calls = model.contact_calls
    (tmp_path / "esm2.jsonl").write_text('{"stale":true}\n', encoding="utf-8")

    _run(tmp_path, model, resume=True)

    assert model.contact_calls == calls
    exported = [
        json.loads(line)
        for line in (tmp_path / "esm2.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [(row["protein_id"], row["model_name"]) for row in exported] == [
        ("p1", "esm2_t30_150M_UR50D")
    ]


def test_model_pass_can_checkpoint_without_compacting_until_stage_end(tmp_path: Path) -> None:
    output = tmp_path / "esm2.jsonl"

    rows = _run(tmp_path, FakeModel(), compact=False)

    assert len(rows) == 1
    assert not output.exists()
    assert len(list((tmp_path / "esm2.jsonl.records").glob("*.json"))) == 1
    compacted = compact_esm2_records(output)
    assert compacted == rows
