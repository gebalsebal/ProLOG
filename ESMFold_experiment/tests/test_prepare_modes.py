from pathlib import Path
import subprocess
import sys


FIXTURE = Path(__file__).parent / "fixtures" / "trrosetta"
PROJECT = Path(__file__).parents[1]


def _command(output_root: Path) -> list[str]:
    return [
        sys.executable,
        "scripts/prepare_trrosetta.py",
        "--config", "configs/experiment1.yaml",
        "--fasta", str(FIXTURE / "cohort.fasta"),
        "--pdb-dir", str(FIXTURE / "pdb"),
        "--a3m-dir", str(FIXTURE / "a3m"),
        "--output-root", str(output_root),
        "--expected-count", "3",
    ]


def test_prepare_cli_rejects_expected_count_override_in_production(tmp_path: Path) -> None:
    result = subprocess.run(
        _command(tmp_path / "production"),
        cwd=PROJECT,
        capture_output=True,
        text=True,
    )

    assert result.returncode != 0
    assert "--expected-count requires --fixture-mode" in result.stderr


def test_prepare_cli_allows_expected_count_in_explicit_fixture_mode(tmp_path: Path) -> None:
    result = subprocess.run(
        [*_command(tmp_path / "fixture"), "--fixture-mode"],
        cwd=PROJECT,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert (tmp_path / "fixture" / "tables" / "proteins.tsv").exists()


def test_prepare_cli_fixture_mode_accepts_expected_id_manifest(tmp_path: Path) -> None:
    command = _command(tmp_path / "fixture-ids")
    count_index = command.index("--expected-count")
    del command[count_index : count_index + 2]
    result = subprocess.run(
        [
            *command,
            "--fixture-mode",
            "--expected-ids",
            str(FIXTURE / "expected_ids.txt"),
        ],
        cwd=PROJECT,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
