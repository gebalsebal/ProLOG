import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from esmfold_experiment.io import (
    atomic_write_json,
    atomic_write_tsv,
    read_completed_ids,
    require_free_space,
)


def test_atomic_write_tsv_replaces_destination_with_complete_table(
    tmp_path: Path,
) -> None:
    destination = tmp_path / "nested" / "metrics.tsv"
    frame = pd.DataFrame(
        {"protein_id": ["T0001", "T0002"], "identity": [0.12, 0.27]}
    )

    atomic_write_tsv(frame, destination)

    actual = pd.read_csv(destination, sep="\t")
    pd.testing.assert_frame_equal(actual, frame)
    assert list(destination.parent.glob(f".{destination.name}.*.tmp")) == []


def test_atomic_write_tsv_preserves_existing_file_when_serialization_fails(
    tmp_path: Path,
) -> None:
    destination = tmp_path / "metrics.tsv"
    destination.write_text("previous\n", encoding="utf-8")

    class BrokenFrame(pd.DataFrame):
        def to_csv(self, *args: object, **kwargs: object) -> None:
            raise RuntimeError("serialization failed")

    with pytest.raises(RuntimeError, match="serialization failed"):
        atomic_write_tsv(BrokenFrame(), destination)

    assert destination.read_text(encoding="utf-8") == "previous\n"
    assert list(destination.parent.glob(f".{destination.name}.*.tmp")) == []


def test_atomic_write_json_round_trips_payload(tmp_path: Path) -> None:
    destination = tmp_path / "manifests" / "run.json"
    payload = {"run_id": "experiment1", "completed": ["T0001", "T0002"]}

    atomic_write_json(payload, destination)

    assert json.loads(destination.read_text(encoding="utf-8")) == payload
    assert list(destination.parent.glob(f".{destination.name}.*.tmp")) == []


def test_require_free_space_accepts_exact_reserve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gib = 1024**3
    monkeypatch.setattr(
        "esmfold_experiment.io.shutil.disk_usage",
        lambda path: SimpleNamespace(total=20 * gib, used=12 * gib, free=8 * gib),
    )

    require_free_space(tmp_path / "not-created-yet", 8.0)


def test_require_free_space_rejects_insufficient_reserve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gib = 1024**3
    monkeypatch.setattr(
        "esmfold_experiment.io.shutil.disk_usage",
        lambda path: SimpleNamespace(total=20 * gib, used=13 * gib, free=7 * gib),
    )

    with pytest.raises(OSError, match="8.00 GiB"):
        require_free_space(tmp_path / "not-created-yet", 8.0)


@pytest.mark.parametrize("minimum_free_gib", [7.99, float("nan"), float("inf")])
def test_require_free_space_enforces_finite_eight_gib_reserve(
    tmp_path: Path, minimum_free_gib: float
) -> None:
    with pytest.raises(ValueError, match="minimum_free_gib.*8"):
        require_free_space(tmp_path, minimum_free_gib)


def test_read_completed_ids_recovers_from_truncated_final_record(
    tmp_path: Path,
) -> None:
    manifest = tmp_path / "stage.jsonl"
    manifest.write_text(
        '{"protein_id": "T0001", "status": "ok"}\n'
        '{"protein_id": "T0002", "status": "unsupported"}\n'
        '{"protein_id": "T0003"',
        encoding="utf-8",
    )

    assert read_completed_ids(manifest) == {"T0001", "T0002"}


def test_read_completed_ids_rejects_newline_terminated_corruption(
    tmp_path: Path,
) -> None:
    manifest = tmp_path / "stage.jsonl"
    manifest.write_text(
        '{"protein_id": "T0001", "status": "ok"}\n'
        '{"protein_id": "T0002"\n',
        encoding="utf-8",
    )

    with pytest.raises(json.JSONDecodeError):
        read_completed_ids(manifest)


def test_read_completed_ids_returns_empty_set_for_missing_manifest(
    tmp_path: Path,
) -> None:
    assert read_completed_ids(tmp_path / "missing.jsonl") == set()
