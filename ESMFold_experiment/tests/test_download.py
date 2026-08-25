import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import pytest

from esmfold_experiment.download import (
    download_atomic,
    extract_members_atomic,
    stream_extract_members_atomic,
)
from esmfold_experiment.sources import Source


def _source(path: Path, *, expected_bytes: Optional[int] = None) -> Source:
    return Source(
        name="fixture",
        url=path.resolve().as_uri(),
        expected_bytes=expected_bytes,
    )


def _tar_gz(path: Path, members: list[tuple[str, bytes]]) -> bytes:
    with tarfile.open(path, "w:gz") as archive:
        for name, payload in members:
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
    return path.read_bytes()


def test_download_atomic_resumes_a_partial_file_and_renames_it(
    tmp_path: Path,
) -> None:
    payload = b"0123456789" * 100
    origin = tmp_path / "origin.bin"
    origin.write_bytes(payload)
    destination = tmp_path / "downloads" / "artifact.bin"
    destination.parent.mkdir()
    partial = destination.with_name(f"{destination.name}.partial")
    partial.write_bytes(payload[:317])

    record = download_atomic(_source(origin, expected_bytes=len(payload)), destination, 8.0)

    assert destination.read_bytes() == payload
    assert not partial.exists()
    assert record.observed_bytes == 1000
    assert record.resumed_from_bytes == 317
    assert record.checksum == hashlib.sha256(payload).hexdigest()


def test_download_atomic_rejects_wrong_expected_size_without_replacing_destination(
    tmp_path: Path,
) -> None:
    origin = tmp_path / "origin.bin"
    origin.write_bytes(b"new content")
    destination = tmp_path / "artifact.bin"
    destination.write_bytes(b"previous content")

    with pytest.raises(ValueError, match="Expected 999 bytes"):
        download_atomic(_source(origin, expected_bytes=999), destination, 8.0)

    assert destination.read_bytes() == b"previous content"
    assert not destination.with_name("artifact.bin.partial").exists()


def test_download_atomic_refuses_when_download_would_consume_free_space_reserve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    origin = tmp_path / "origin.bin"
    origin.write_bytes(b"0123456789")
    gib = 1024**3
    monkeypatch.setattr(
        "esmfold_experiment.download.shutil.disk_usage",
        lambda path: SimpleNamespace(total=20 * gib, used=12 * gib, free=8 * gib + 9),
    )

    with pytest.raises(OSError, match="preserve.*8.00 GiB"):
        download_atomic(_source(origin, expected_bytes=10), tmp_path / "artifact.bin", 8.0)

    assert not (tmp_path / "artifact.bin.partial").exists()


def test_extract_members_atomic_selects_exact_basenames_and_records_resolved_names(
    tmp_path: Path,
) -> None:
    archive = tmp_path / "fixture.tar.gz"
    _tar_gz(
        archive,
        [
            ("release/uniref50/chosen50.fasta", b">50\nAAAA\n"),
            ("release/uniref90/chosen90.fasta", b">90\nCCCC\n"),
            ("release/uniref100/not-wanted.fasta", b">100\nGGGG\n"),
            ("release/uniref90/uniref90.xml", b"<xml/>")
        ],
    )
    destination50 = tmp_path / "selected" / "uniref50.fasta"
    destination90 = tmp_path / "selected" / "uniref90.fasta"

    records = extract_members_atomic(
        archive,
        {"chosen50.fasta": destination50, "chosen90.fasta": destination90},
    )

    assert destination50.read_bytes() == b">50\nAAAA\n"
    assert destination90.read_bytes() == b">90\nCCCC\n"
    assert {record.member_name for record in records} == {
        "release/uniref50/chosen50.fasta",
        "release/uniref90/chosen90.fasta",
    }
    assert not (tmp_path / "selected" / "not-wanted.fasta").exists()
    assert list((tmp_path / "selected").glob("*.partial")) == []


@pytest.mark.parametrize(
    ("members", "message"),
    [
        ([('release/one/target.fasta', b'a'), ('release/two/target.fasta', b'b')], "Duplicate"),
        ([('../target.fasta', b'a')], "Unsafe"),
    ],
)
def test_extract_members_atomic_rejects_duplicate_or_unsafe_members_and_cleans_partials(
    tmp_path: Path, members: list[tuple[str, bytes]], message: str
) -> None:
    archive = tmp_path / "fixture.tar.gz"
    _tar_gz(archive, members)
    destination = tmp_path / "target.fasta"
    destination.write_bytes(b"previous")

    with pytest.raises(ValueError, match=message):
        extract_members_atomic(archive, {"target.fasta": destination})

    assert destination.read_bytes() == b"previous"
    assert list(tmp_path.glob("*.partial")) == []


def test_extract_members_atomic_rejects_missing_member_and_cleans_partials(
    tmp_path: Path,
) -> None:
    archive = tmp_path / "fixture.tar.gz"
    _tar_gz(archive, [("release/chosen50.fasta", b">50\nAAAA\n")])
    destination50 = tmp_path / "uniref50.fasta"
    destination90 = tmp_path / "uniref90.fasta"

    with pytest.raises(ValueError, match="Missing.*chosen90.fasta"):
        extract_members_atomic(
            archive,
            {"chosen50.fasta": destination50, "chosen90.fasta": destination90},
        )

    assert not destination50.exists()
    assert not destination90.exists()
    assert list(tmp_path.glob("*.partial")) == []


def test_extract_members_atomic_cleans_partials_when_final_replace_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = tmp_path / "fixture.tar.gz"
    _tar_gz(
        archive,
        [("release/one.fasta", b"one"), ("release/two.fasta", b"two")],
    )
    destination_one = tmp_path / "one.fasta"
    destination_two = tmp_path / "two.fasta"

    def fail_replace(source: Path, destination: Path) -> None:
        raise OSError("replace failed")

    monkeypatch.setattr("esmfold_experiment.download.os.replace", fail_replace)

    with pytest.raises(OSError, match="replace failed"):
        extract_members_atomic(
            archive,
            {"one.fasta": destination_one, "two.fasta": destination_two},
        )

    assert list(tmp_path.glob("*.partial")) == []


def test_stream_extract_hashes_complete_archive_without_materializing_it(
    tmp_path: Path,
) -> None:
    archive = tmp_path / "fixture.tar.gz"
    compressed = _tar_gz(
        archive,
        [
            ("release/chosen50.fasta", b">50\nAAAA\n"),
            ("release/uniref100.xml", b"x" * 100_000),
            ("release/chosen90.fasta", b">90\nCCCC\n"),
        ],
    )
    source = Source(
        name="uniref-fixture",
        url=archive.resolve().as_uri(),
        expected_bytes=len(compressed),
        checksum_algorithm="md5",
        checksum=hashlib.md5(compressed).hexdigest(),
    )
    archive.unlink()
    # Recreate the source outside the destination tree so no archive can appear there.
    source_archive = tmp_path / "source.tar.gz"
    source_archive.write_bytes(compressed)
    source = Source(**{**source.__dict__, "url": source_archive.resolve().as_uri()})
    output_root = tmp_path / "outputs"

    download_record, extraction_records = stream_extract_members_atomic(
        source,
        {
            "chosen50.fasta": output_root / "uniref50.fasta",
            "chosen90.fasta": output_root / "uniref90.fasta",
        },
        8.0,
    )

    assert download_record.observed_bytes == len(compressed)
    assert download_record.checksum == hashlib.md5(compressed).hexdigest()
    assert download_record.final_path is None
    assert {record.member_name for record in extraction_records} == {
        "release/chosen50.fasta",
        "release/chosen90.fasta",
    }
    assert sorted(path.name for path in output_root.iterdir()) == [
        "uniref50.fasta",
        "uniref90.fasta",
    ]


def test_download_cli_uses_local_sources_and_writes_jsonl_provenance(
    tmp_path: Path,
) -> None:
    archive = tmp_path / "fixture.tar.gz"
    compressed = _tar_gz(
        archive,
        [
            ("release/exact50.fasta", b">50\nAAAA\n"),
            ("release/exact90.fasta", b">90\nCCCC\n"),
        ],
    )
    config = tmp_path / "config.yaml"
    config.write_text(
        """paths:
  data_root: data
  results_root: results
  manifests_root: manifests
thresholds:
  identity: 0.3
  query_coverage: 0.8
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
    script = Path(__file__).parents[1] / "scripts" / "download_data.py"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).parents[1] / "src")

    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--config",
            str(config),
            "--dataset",
            "uniref",
            "--source-url",
            archive.resolve().as_uri(),
            "--expected-bytes",
            str(len(compressed)),
            "--checksum-algorithm",
            "md5",
            "--checksum",
            hashlib.md5(compressed).hexdigest(),
            "--uniref50-member-basename",
            "exact50.fasta",
            "--uniref90-member-basename",
            "exact90.fasta",
        ],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )

    assert result.returncode == 0, result.stderr
    assert (tmp_path / "data" / "raw" / "uniref" / "uniref50.fasta").read_bytes() == b">50\nAAAA\n"
    assert (tmp_path / "data" / "raw" / "uniref" / "uniref90.fasta").read_bytes() == b">90\nCCCC\n"
    records = [
        json.loads(line)
        for line in (tmp_path / "manifests" / "downloads.jsonl").read_text().splitlines()
    ]
    assert records[0]["url"] == archive.resolve().as_uri()
    assert records[0]["expected_bytes"] == len(compressed)
    assert records[0]["observed_bytes"] == len(compressed)
    assert records[0]["checksum"] == hashlib.md5(compressed).hexdigest()
    assert records[0]["final_path"] is None
    assert {record["member_name"] for record in records[1:]} == {
        "release/exact50.fasta",
        "release/exact90.fasta",
    }
