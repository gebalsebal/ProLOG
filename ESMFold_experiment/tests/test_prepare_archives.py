import io
from pathlib import Path
import subprocess
import sys
import tarfile

import numpy as np
import pandas as pd


FIXTURE = Path(__file__).parent / "fixtures" / "trrosetta"
ALPHABET = "ARNDCQEGHILKMFPSTWYV-"


def _add_bytes(archive: tarfile.TarFile, name: str, payload: bytes) -> None:
    member = tarfile.TarInfo(name)
    member.size = len(payload)
    archive.addfile(member, io.BytesIO(payload))


def _encoded(sequence: str) -> np.ndarray:
    return np.asarray([[ALPHABET.index(residue) for residue in sequence]], dtype=np.uint8)


def test_prepare_cli_reads_official_sequence_pdb_and_npz_archives(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    raw = data_root / "raw" / "trrosetta"
    raw.mkdir(parents=True)
    with tarfile.open(raw / "15051.tar.bz2", "w:bz2") as archive:
        _add_bytes(archive, "15051.fasta", (FIXTURE / "cohort.fasta").read_bytes())
    with tarfile.open(raw / "pdb.tar.bz2", "w:bz2") as archive:
        for path in sorted((FIXTURE / "pdb").glob("*.pdb")):
            _add_bytes(archive, f"pdb/{path.name}", path.read_bytes())
    with tarfile.open(raw / "npz.tar.bz2", "w:bz2") as archive:
        for protein_id, sequence in (("protA", "ACDE"), ("protB", "GHIK"), ("protC", "LMNP")):
            payload = io.BytesIO()
            np.savez_compressed(payload, msa=_encoded(sequence))
            _add_bytes(archive, f"npz/{protein_id}.npz", payload.getvalue())
    config = tmp_path / "fixture.yaml"
    config.write_text(
        f"""paths:
  data_root: {data_root}
  results_root: {tmp_path / 'results'}
  manifests_root: {tmp_path / 'manifests'}
thresholds:
  identity: 0.30
  query_coverage: 0.80
  e_value: 1.0
  contact_distance_angstrom: 8.0
  long_range_separation: 24
runtime:
  minimum_free_gib: 8.0
dca:
  pseudocount: 0.5
  minimum_neff: 32
  bootstrap_replicates: 20
""",
        encoding="utf-8",
    )

    subprocess.run(
        [
            sys.executable,
            "scripts/prepare_trrosetta.py",
            "--config", str(config),
            "--fixture-mode",
            "--expected-count", "3",
        ],
        check=True,
        cwd=Path(__file__).parents[1],
    )

    tables = data_root / "work" / "trrosetta" / "tables"
    structures = pd.read_csv(tables / "structures.tsv", sep="\t")
    msa_depth = pd.read_csv(tables / "msa_depth.tsv", sep="\t")
    assert structures["status"].tolist() == ["ok", "ok", "ok"]
    assert msa_depth["status"].tolist() == ["ok", "ok", "ok"]
    assert all(Path(path).exists() for path in structures["pdb_path"])
    assert all(Path(path).exists() for path in msa_depth["normalized_a3m_path"])
