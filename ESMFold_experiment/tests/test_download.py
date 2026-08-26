import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Iterator, List, Optional, Tuple

import pytest

from esmfold_experiment.download import (
    append_jsonl_atomic,
    download_atomic,
    extract_members_atomic,
    stream_extract_members_atomic,
    stream_extract_nested_members_atomic,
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


def _tar_bytes(members: list[tuple[str, bytes]]) -> bytes:
    payload = io.BytesIO()
    with tarfile.open(fileobj=payload, mode="w") as archive:
        for name, content in members:
            info = tarfile.TarInfo(name)
            info.size = len(content)
            archive.addfile(info, io.BytesIO(content))
    return payload.getvalue()


@contextmanager
def _http_source(payload: bytes) -> Iterator[Tuple[str, List[Optional[str]]]]:
    requests: List[Optional[str]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            range_header = self.headers.get("Range")
            requests.append(range_header)
            if range_header == f"bytes={len(payload)}-":
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{len(payload)}")
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        yield f"http://{host}:{port}/fixture.bin", requests
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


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


def test_download_atomic_commits_a_complete_valid_partial_without_eof_range(
    tmp_path: Path,
) -> None:
    payload = b"complete partial"
    destination = tmp_path / "artifact.bin"
    partial = destination.with_name("artifact.bin.partial")
    partial.write_bytes(payload)

    with _http_source(payload) as (url, requests):
        record = download_atomic(
            Source(
                name="fixture",
                url=url,
                expected_bytes=len(payload),
                checksum_algorithm="sha256",
                checksum=hashlib.sha256(payload).hexdigest(),
            ),
            destination,
            8.0,
        )

    assert requests == []
    assert destination.read_bytes() == payload
    assert not partial.exists()
    assert record.resumed_from_bytes == len(payload)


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


def test_download_atomic_requires_expected_size_for_materialized_downloads(
    tmp_path: Path,
) -> None:
    origin = tmp_path / "origin.bin"
    origin.write_bytes(b"unknown length")

    with pytest.raises(ValueError, match="expected_bytes.*materialized"):
        download_atomic(_source(origin), tmp_path / "artifact.bin", 8.0)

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


def test_extract_members_atomic_rolls_back_when_second_replace_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = tmp_path / "fixture.tar.gz"
    _tar_gz(
        archive,
        [("release/one.fasta", b"new one"), ("release/two.fasta", b"new two")],
    )
    destination_one = tmp_path / "one.fasta"
    destination_two = tmp_path / "two.fasta"
    destination_one.write_bytes(b"old one")
    destination_two.write_bytes(b"old two")
    real_replace = os.replace
    replacement_count = 0

    def fail_second_replacement(source: Path, destination: Path) -> None:
        nonlocal replacement_count
        if str(source).endswith(".partial"):
            replacement_count += 1
            if replacement_count == 2:
                raise OSError("second replace failed")
        real_replace(source, destination)

    monkeypatch.setattr(
        "esmfold_experiment.download.os.replace", fail_second_replacement
    )

    with pytest.raises(OSError, match="second replace failed"):
        extract_members_atomic(
            archive,
            {"one.fasta": destination_one, "two.fasta": destination_two},
        )

    assert destination_one.read_bytes() == b"old one"
    assert destination_two.read_bytes() == b"old two"
    assert list(tmp_path.glob("*.partial")) == []
    assert list(tmp_path.glob("*.backup")) == []


def test_append_jsonl_atomic_repairs_truncated_tail_before_appending(
    tmp_path: Path,
) -> None:
    manifest = tmp_path / "downloads.jsonl"
    manifest.write_text(
        '{"run": "complete"}\n{"run": "interrupted"', encoding="utf-8"
    )

    append_jsonl_atomic(manifest, [{"run": "replacement"}, {"run": "member"}])

    records = [json.loads(line) for line in manifest.read_text().splitlines()]
    assert records == [
        {"run": "complete"},
        {"run": "replacement"},
        {"run": "member"},
    ]


def test_append_jsonl_atomic_preserves_manifest_when_replace_is_interrupted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = tmp_path / "downloads.jsonl"
    manifest.write_text('{"run": "previous"}\n', encoding="utf-8")

    def fail_replace(source: Path, destination: Path) -> None:
        raise OSError("interrupted")

    monkeypatch.setattr("esmfold_experiment.download.os.replace", fail_replace)

    with pytest.raises(OSError, match="interrupted"):
        append_jsonl_atomic(manifest, [{"run": "new"}])

    assert manifest.read_text(encoding="utf-8") == '{"run": "previous"}\n'
    assert list(tmp_path.glob(".*.tmp")) == []


def test_append_jsonl_atomic_serializes_concurrent_complete_transactions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = tmp_path / "downloads.jsonl"
    manifest.write_text('{"run": "previous"}\n', encoding="utf-8")
    real_read_text = Path.read_text
    first_read = threading.Event()
    second_read = threading.Event()
    read_guard = threading.Lock()
    read_count = 0

    def coordinated_read(path: Path, *args: object, **kwargs: object) -> str:
        nonlocal read_count
        text = real_read_text(path, *args, **kwargs)
        if path == manifest:
            with read_guard:
                read_count += 1
                current_read = read_count
            if current_read == 1:
                first_read.set()
                second_read.wait(timeout=0.25)
            elif current_read == 2:
                second_read.set()
        return text

    monkeypatch.setattr(Path, "read_text", coordinated_read)
    errors = []

    def append(run: str) -> None:
        try:
            append_jsonl_atomic(manifest, [{"run": run}])
        except BaseException as error:
            errors.append(error)

    alpha = threading.Thread(target=append, args=("alpha",))
    beta = threading.Thread(target=append, args=("beta",))
    alpha.start()
    assert first_read.wait(timeout=1.0)
    beta.start()
    alpha.join(timeout=2.0)
    beta.join(timeout=2.0)

    assert not alpha.is_alive()
    assert not beta.is_alive()
    assert errors == []
    assert [json.loads(line) for line in manifest.read_text().splitlines()] == [
        {"run": "previous"},
        {"run": "alpha"},
        {"run": "beta"},
    ]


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


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("unsafe_outer", "Unsafe outer"),
        ("duplicate_outer", "Duplicate outer"),
        ("missing_outer", "Missing outer"),
        ("unsafe_inner", "Unsafe archive member"),
        ("duplicate_inner", "Duplicate archive member"),
        ("missing_inner", "Missing archive member"),
    ],
)
def test_stream_nested_rejects_invalid_member_chains_and_preserves_outputs(
    tmp_path: Path, case: str, message: str
) -> None:
    valid50 = _tar_bytes([("uniref50.fasta.gz", b"new 50")])
    valid90 = _tar_bytes([("uniref90.fasta.gz", b"new 90")])
    outer_members = [("uniref50.tar", valid50), ("uniref90.tar", valid90)]
    if case == "unsafe_outer":
        outer_members[0] = ("../uniref50.tar", valid50)
    elif case == "duplicate_outer":
        outer_members.insert(1, ("release/uniref50.tar", valid50))
    elif case == "missing_outer":
        outer_members.pop()
    elif case == "unsafe_inner":
        outer_members[0] = (
            "uniref50.tar",
            _tar_bytes([("../uniref50.fasta.gz", b"new 50")]),
        )
    elif case == "duplicate_inner":
        outer_members[0] = (
            "uniref50.tar",
            _tar_bytes(
                [
                    ("one/uniref50.fasta.gz", b"first"),
                    ("two/uniref50.fasta.gz", b"second"),
                ]
            ),
        )
    elif case == "missing_inner":
        outer_members[0] = (
            "uniref50.tar",
            _tar_bytes([("not-uniref50.fasta.gz", b"new 50")]),
        )

    archive = tmp_path / "fixture.tar.gz"
    compressed = _tar_gz(archive, outer_members)
    output50 = tmp_path / "outputs" / "uniref50.fasta.gz"
    output90 = tmp_path / "outputs" / "uniref90.fasta.gz"
    output50.parent.mkdir()
    output50.write_bytes(b"old 50")
    output90.write_bytes(b"old 90")

    with pytest.raises(ValueError, match=message):
        stream_extract_nested_members_atomic(
            _source(archive, expected_bytes=len(compressed)),
            {
                "uniref50.tar": ("uniref50.fasta.gz", output50),
                "uniref90.tar": ("uniref90.fasta.gz", output90),
            },
            8.0,
        )

    assert output50.read_bytes() == b"old 50"
    assert output90.read_bytes() == b"old 90"
    assert list(output50.parent.glob("*.partial")) == []


def test_stream_nested_validates_complete_outer_before_committing_outputs(
    tmp_path: Path,
) -> None:
    archive = tmp_path / "fixture.tar.gz"
    compressed = _tar_gz(
        archive,
        [
            (
                "uniref50.tar",
                _tar_bytes([("uniref50.fasta.gz", b"new 50")]),
            ),
            (
                "uniref90.tar",
                _tar_bytes([("uniref90.fasta.gz", b"new 90")]),
            ),
        ],
    )
    source = Source(
        name="nested-fixture",
        url=archive.resolve().as_uri(),
        expected_bytes=len(compressed),
        checksum_algorithm="md5",
        checksum="0" * 32,
    )
    output50 = tmp_path / "outputs" / "uniref50.fasta.gz"
    output90 = tmp_path / "outputs" / "uniref90.fasta.gz"
    output50.parent.mkdir()
    output50.write_bytes(b"old 50")
    output90.write_bytes(b"old 90")

    with pytest.raises(ValueError, match="Expected md5 checksum"):
        stream_extract_nested_members_atomic(
            source,
            {
                "uniref50.tar": ("uniref50.fasta.gz", output50),
                "uniref90.tar": ("uniref90.fasta.gz", output90),
            },
            8.0,
        )

    assert output50.read_bytes() == b"old 50"
    assert output90.read_bytes() == b"old 90"
    assert list(output50.parent.glob("*.partial")) == []


def test_download_cli_uses_local_sources_and_writes_jsonl_provenance(
    tmp_path: Path,
) -> None:
    archive = tmp_path / "fixture.tar.gz"
    inner50 = _tar_bytes(
        [("release/uniref50/uniref50.fasta.gz", b">50\nAAAA\n")]
    )
    inner90 = _tar_bytes(
        [("release/uniref90/uniref90.fasta.gz", b">90\nCCCC\n")]
    )
    compressed = _tar_gz(
        archive,
        [
            (
                "uniref100.tar",
                _tar_bytes([("uniref100.xml.gz", b"not retained")]),
            ),
            ("uniref50.tar", inner50),
            ("uniref90.tar", inner90),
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
        ],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )

    assert result.returncode == 0, result.stderr
    assert (
        tmp_path / "data" / "raw" / "uniref" / "uniref50.fasta.gz"
    ).read_bytes() == b">50\nAAAA\n"
    assert (
        tmp_path / "data" / "raw" / "uniref" / "uniref90.fasta.gz"
    ).read_bytes() == b">90\nCCCC\n"
    records = [
        json.loads(line)
        for line in (tmp_path / "manifests" / "downloads.jsonl").read_text().splitlines()
    ]
    assert records[0]["url"] == archive.resolve().as_uri()
    assert sorted(
        path.name
        for path in (tmp_path / "data" / "raw" / "uniref").iterdir()
    ) == ["uniref50.fasta.gz", "uniref90.fasta.gz"]
    assert records[0]["expected_bytes"] == len(compressed)
    assert records[0]["observed_bytes"] == len(compressed)
    assert records[0]["checksum"] == hashlib.md5(compressed).hexdigest()
    assert records[0]["final_path"] is None
    assert {
        (record["outer_member_name"], record["member_name"])
        for record in records[1:]
    } == {
        ("uniref50.tar", "release/uniref50/uniref50.fasta.gz"),
        ("uniref90.tar", "release/uniref90/uniref90.fasta.gz"),
    }


@pytest.mark.parametrize(
    ("member50", "member90", "message"),
    [
        ("uniref100.fasta", "uniref90.fasta", "UniRef50"),
        ("uniref90.fasta", "uniref50.fasta", "UniRef50"),
        ("uniref50.xml", "uniref90.fasta", "FASTA"),
        ("uniref50.fasta", "uniref90.xml", "FASTA"),
        ("proteins.fasta", "uniref90.fasta", "UniRef50"),
        ("uniref50.fasta", "uniref50.fasta", "distinct"),
    ],
)
def test_download_cli_rejects_invalid_uniref_member_selectors(
    tmp_path: Path, member50: str, member90: str, message: str
) -> None:
    archive = tmp_path / "fixture.tar.gz"
    compressed = _tar_gz(
        archive,
        [
            ("release/uniref50.fasta", b">50\nAAAA\n"),
            ("release/uniref90.fasta", b">90\nCCCC\n"),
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
            "--uniref50-member-basename",
            member50,
            "--uniref90-member-basename",
            member90,
        ],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )

    assert result.returncode != 0
    assert message in result.stderr
    assert not (tmp_path / "manifests" / "downloads.jsonl").exists()
