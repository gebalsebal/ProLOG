import subprocess
from pathlib import Path

import pytest

from esmfold_experiment.config import load_config


def _write_config(path: Path, *, identity: float = 0.3) -> None:
    path.write_text(
        f"""
paths:
  data_root: ../data
  results_root: ../results
  manifests_root: ../manifests
thresholds:
  identity: {identity}
  query_coverage: 0.8
  e_value: 1.0
  contact_distance_angstrom: 8.0
  long_range_separation: 24
runtime:
  minimum_free_gib: 8.0
dca:
  pseudocount: 0.5
  minimum_neff: 32.0
  bootstrap_replicates: 20
""",
        encoding="utf-8",
    )


def test_load_config_resolves_paths_relative_to_config_file(tmp_path: Path) -> None:
    config_path = tmp_path / "configs" / "experiment.yaml"
    config_path.parent.mkdir()
    _write_config(config_path)

    config = load_config(config_path)

    assert config.paths.data_root == (tmp_path / "data").resolve()
    assert config.paths.results_root == (tmp_path / "results").resolve()
    assert config.paths.manifests_root == (tmp_path / "manifests").resolve()
    assert config.thresholds.identity == 0.3
    assert config.thresholds.query_coverage == 0.8


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("identity", 30.0),
        ("query_coverage", 0.0),
        ("e_value", 0.0),
        ("contact_distance_angstrom", -1.0),
        ("long_range_separation", 0),
    ],
)
def test_load_config_rejects_invalid_thresholds(
    tmp_path: Path, field: str, value: float
) -> None:
    config_path = tmp_path / "experiment.yaml"
    _write_config(config_path)
    text = config_path.read_text(encoding="utf-8")
    current_values = {
        "identity": "0.3",
        "query_coverage": "0.8",
        "e_value": "1.0",
        "contact_distance_angstrom": "8.0",
        "long_range_separation": "24",
    }
    config_path.write_text(
        text.replace(f"{field}: {current_values[field]}", f"{field}: {value}"),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=field):
        load_config(config_path)


@pytest.mark.parametrize(
    ("field", "current", "invalid"),
    [
        ("identity", "0.3", ".nan"),
        ("e_value", "1.0", ".inf"),
    ],
)
def test_load_config_rejects_non_finite_numbers(
    tmp_path: Path, field: str, current: str, invalid: str
) -> None:
    config_path = tmp_path / "experiment.yaml"
    _write_config(config_path)
    config_path.write_text(
        config_path.read_text(encoding="utf-8").replace(
            f"{field}: {current}", f"{field}: {invalid}"
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=field):
        load_config(config_path)


@pytest.mark.parametrize(
    ("minimum_free_gib", "message"),
    [(7.99, "minimum_free_gib.*8"), (".nan", "finite"), (".inf", "finite")],
)
def test_load_config_enforces_finite_eight_gib_reserve(
    tmp_path: Path, minimum_free_gib: object, message: str
) -> None:
    config_path = tmp_path / "experiment.yaml"
    _write_config(config_path)
    config_path.write_text(
        config_path.read_text(encoding="utf-8").replace(
            "minimum_free_gib: 8.0",
            f"minimum_free_gib: {minimum_free_gib}",
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=message):
        load_config(config_path)


def test_primary_config_uses_fractional_scientific_defaults() -> None:
    config_path = Path(__file__).parents[1] / "configs" / "experiment1.yaml"

    config = load_config(config_path)

    assert config.paths.data_root == Path("/home/nas/ESMFold_experiment/data")
    assert config.thresholds.identity == 0.30
    assert config.thresholds.query_coverage == 0.80
    assert config.thresholds.e_value == 1.0
    assert config.thresholds.contact_distance_angstrom == 8.0
    assert config.thresholds.long_range_separation == 24
    assert config.runtime.minimum_free_gib == 8.0
    assert config.dca.pseudocount == 0.5
    assert config.dca.minimum_neff == 32.0
    assert config.dca.bootstrap_replicates == 20
    assert config.mmseqs.binary == (config_path.parent / ".." / ".tools" / "mmseqs-18-8cc5c" / "mmseqs" / "bin" / "mmseqs").resolve()
    assert config.mmseqs.batch_size == 128
    assert config.mmseqs.threads == 8
    assert config.mmseqs.reclaim_temp is True


def test_generated_results_are_ignored_but_compact_final_outputs_are_trackable() -> None:
    project_root = Path(__file__).parents[1]

    generated = subprocess.run(
        ["git", "check-ignore", "--no-index", "-q", "results/generated/bulk.tsv"],
        cwd=project_root,
        check=False,
    )
    compact = subprocess.run(
        ["git", "check-ignore", "--no-index", "-q", "results/final/summary.tsv"],
        cwd=project_root,
        check=False,
    )

    assert generated.returncode == 0
    assert compact.returncode == 1
