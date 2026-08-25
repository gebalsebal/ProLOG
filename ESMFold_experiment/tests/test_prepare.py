from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest


FIXTURE = Path(__file__).parent / "fixtures" / "trrosetta"


def test_prepare_cli_emits_status_tables_and_normalized_artifacts(tmp_path: Path) -> None:
    output_root = tmp_path / "prepared"
    config = tmp_path / "fixture.yaml"
    config.write_text(
        "\n".join(
            [
                "paths:",
                f"  data_root: {tmp_path / 'data'}",
                f"  results_root: {tmp_path / 'results'}",
                f"  manifests_root: {tmp_path / 'manifests'}",
                "thresholds:",
                "  identity: 0.30",
                "  query_coverage: 0.80",
                "  e_value: 1.0",
                "  contact_distance_angstrom: 8.0",
                "  long_range_separation: 24",
                "runtime:",
                "  minimum_free_gib: 8.0",
                "dca:",
                "  pseudocount: 0.5",
                "  minimum_neff: 32",
                "  bootstrap_replicates: 20",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    subprocess.run(
        [
            sys.executable,
            "scripts/prepare_trrosetta.py",
            "--config", str(config),
            "--fasta", str(FIXTURE / "cohort.fasta"),
            "--pdb-dir", str(FIXTURE / "pdb"),
            "--a3m-dir", str(FIXTURE / "a3m"),
            "--output-root", str(output_root),
            "--fixture-mode",
            "--expected-count", "3",
        ],
        check=True,
        cwd=Path(__file__).parents[1],
    )

    proteins = pd.read_csv(output_root / "tables" / "proteins.tsv", sep="\t")
    structures = pd.read_csv(output_root / "tables" / "structures.tsv", sep="\t")
    msa_depth = pd.read_csv(output_root / "tables" / "msa_depth.tsv", sep="\t")
    assert proteins.columns.tolist() == [
        "protein_id", "sequence", "length", "status", "failure_reason"
    ]
    assert structures.columns.tolist() == [
        "protein_id", "status", "failure_reason", "pdb_path", "artifact_path",
        "ca_count", "missing_ca_count"
    ]
    assert msa_depth.columns.tolist() == [
        "protein_id", "status", "failure_reason", "source_a3m_path",
        "normalized_a3m_path", "raw_depth", "unique_depth", "rejected_depth",
        "neff", "neff_per_length"
    ]
    assert structures["status"].tolist() == ["ok", "ok", "ok"]
    assert msa_depth["status"].tolist() == ["partial", "ok", "partial"]
    prot_a_msa = msa_depth.loc[msa_depth["protein_id"] == "protA"].iloc[0]
    assert prot_a_msa["neff"] == pytest.approx(2.0)
    assert Path(prot_a_msa["normalized_a3m_path"]).read_text().splitlines()[1] == "ACDE"
    artifact = np.load(
        structures.loc[structures["protein_id"] == "protA", "artifact_path"].item()
    )
    np.testing.assert_array_equal(artifact["coordinate_mask"], [True, True, False, True])
