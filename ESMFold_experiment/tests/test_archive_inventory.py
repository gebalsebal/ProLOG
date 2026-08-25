import io
from pathlib import Path
import tarfile

import numpy as np

from esmfold_experiment.trrosetta_archive import (
    extract_pdb_archive,
    prepare_npz_msa_archive,
)


def _add(archive: tarfile.TarFile, name: str, payload: bytes) -> None:
    member = tarfile.TarInfo(name)
    member.size = len(payload)
    archive.addfile(member, io.BytesIO(payload))


def test_pdb_archive_reports_unexpected_cohort_ids(tmp_path: Path) -> None:
    archive_path = tmp_path / "pdb.tar.bz2"
    with tarfile.open(archive_path, "w:bz2") as archive:
        _add(archive, "pdb/protA.pdb", b"END\n")
        _add(archive, "pdb/protX.pdb", b"END\n")

    inventory = extract_pdb_archive(archive_path, ["protA"], tmp_path / "pdb")

    assert inventory.directory == tmp_path / "pdb"
    assert inventory.unexpected_ids == ("protX",)


def test_npz_archive_emits_failed_status_for_unexpected_id(tmp_path: Path) -> None:
    archive_path = tmp_path / "npz.tar.bz2"
    encoded = np.asarray([[0, 4, 3, 6]], dtype=np.uint8)
    with tarfile.open(archive_path, "w:bz2") as archive:
        for protein_id in ("protA", "protX"):
            payload = io.BytesIO()
            np.savez_compressed(payload, msa=encoded)
            _add(archive, f"npz/{protein_id}.npz", payload.getvalue())

    rows = prepare_npz_msa_archive(
        archive_path, {"protA": "ACDE"}, tmp_path / "msa"
    )

    unexpected = rows.loc[rows["protein_id"] == "protX"].iloc[0]
    assert unexpected["status"] == "failed"
    assert unexpected["failure_reason"] == "unexpected NPZ archive member"
