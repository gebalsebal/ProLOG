#!/usr/bin/env python3
"""Download verified experiment inputs and record JSONL provenance."""

import argparse
import re
from dataclasses import asdict, replace
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, List, Mapping, Optional

from esmfold_experiment.config import load_config
from esmfold_experiment.download import (
    append_jsonl_atomic,
    download_atomic,
    stream_extract_nested_members_atomic,
)
from esmfold_experiment.sources import (
    TRROSETTA_SOURCES,
    UNIREF_2021_04_SOURCE,
    Source,
)


def _json_record(record: Any) -> Mapping[str, Any]:
    payload = asdict(record)
    for key, value in payload.items():
        if isinstance(value, Path):
            payload[key] = str(value)
    return payload


def _append_manifest(
    path: Path,
    records: Iterable[object],
    extra: Optional[Mapping[str, Any]] = None,
) -> None:
    payloads: List[Mapping[str, Any]] = []
    for record in records:
        payload = dict(_json_record(record))
        payload.update(extra or {})
        payloads.append(payload)
    append_jsonl_atomic(path, payloads)


def _validate_uniref_member(basename: str, label: str) -> None:
    if PurePosixPath(basename).name != basename:
        raise ValueError(f"{label} selector must be an exact archive basename")
    if not basename.casefold().endswith((".fasta", ".fasta.gz")):
        raise ValueError(f"{label} selector must name a FASTA member")
    pattern = rf"^{label.casefold()}(?:[._-][a-z0-9]+)*\.fasta(?:\.gz)?$"
    if re.fullmatch(pattern, basename.casefold()) is None:
        raise ValueError(f"{label} selector must be label-specific")


def _validate_uniref_outer_member(basename: str, label: str) -> None:
    if PurePosixPath(basename).name != basename:
        raise ValueError(f"{label} outer selector must be an exact archive basename")
    pattern = rf"^{label.casefold()}(?:[._-][a-z0-9]+)*\.tar$"
    if re.fullmatch(pattern, basename.casefold()) is None:
        raise ValueError(
            f"{label} outer selector must name a label-specific tar member"
        )


def _uniref_output_name(label: str, member_basename: str) -> str:
    suffix = ".fasta.gz" if member_basename.endswith(".gz") else ".fasta"
    return f"{label}{suffix}"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--dataset", required=True, choices=("trrosetta", "uniref"))
    parser.add_argument("--source-url")
    parser.add_argument("--fixture-mode", action="store_true")
    parser.add_argument("--trrosetta-source-root", type=Path)
    parser.add_argument("--expected-bytes", type=int)
    parser.add_argument("--checksum-algorithm")
    parser.add_argument("--checksum")
    parser.add_argument(
        "--uniref50-outer-member-basename", default="uniref50.tar"
    )
    parser.add_argument(
        "--uniref90-outer-member-basename", default="uniref90.tar"
    )
    parser.add_argument(
        "--uniref50-member-basename", default="uniref50.fasta.gz"
    )
    parser.add_argument(
        "--uniref90-member-basename", default="uniref90.fasta.gz"
    )
    return parser


def main() -> None:
    args = _parser().parse_args()
    if args.trrosetta_source_root is not None and not args.fixture_mode:
        _parser().error("--trrosetta-source-root requires --fixture-mode")
    config = load_config(args.config)
    manifest = config.paths.manifests_root / "downloads.jsonl"
    if args.dataset == "trrosetta":
        if args.source_url:
            raise ValueError("--source-url is supported only for UniRef fixture runs")
        if args.fixture_mode and args.trrosetta_source_root is None:
            _parser().error("trRosetta fixture mode requires --trrosetta-source-root")
        sources = TRROSETTA_SOURCES
        if args.trrosetta_source_root is not None:
            sources = tuple(
                Source(
                    name=name, url=(args.trrosetta_source_root / name).resolve().as_uri(),
                    expected_bytes=(args.trrosetta_source_root / name).stat().st_size,
                )
                for name in ("15051.tar.bz2", "pdb.tar.bz2", "npz.tar.bz2")
            )
        records = []
        for source in sources:
            records.append(
                download_atomic(
                    source,
                    config.paths.data_root / "raw" / "trrosetta" / source.name,
                    config.runtime.minimum_free_gib,
                )
            )
        _append_manifest(manifest, records, {"dataset": "trrosetta"})
        return

    member50 = args.uniref50_member_basename
    member90 = args.uniref90_member_basename
    outer50 = args.uniref50_outer_member_basename
    outer90 = args.uniref90_outer_member_basename
    if member50 == member90:
        raise ValueError("UniRef50 and UniRef90 member selectors must be distinct")
    if outer50 == outer90:
        raise ValueError("UniRef50 and UniRef90 outer selectors must be distinct")
    _validate_uniref_member(member50, "UniRef50")
    _validate_uniref_member(member90, "UniRef90")
    _validate_uniref_outer_member(outer50, "UniRef50")
    _validate_uniref_outer_member(outer90, "UniRef90")
    if args.source_url:
        source = Source(
            name="uniref",
            url=args.source_url,
            expected_bytes=args.expected_bytes,
            checksum_algorithm=args.checksum_algorithm,
            checksum=args.checksum,
        )
    else:
        source = replace(
            UNIREF_2021_04_SOURCE,
            expected_bytes=(
                args.expected_bytes
                if args.expected_bytes is not None
                else UNIREF_2021_04_SOURCE.expected_bytes
            ),
            checksum_algorithm=(
                args.checksum_algorithm or UNIREF_2021_04_SOURCE.checksum_algorithm
            ),
            checksum=args.checksum or UNIREF_2021_04_SOURCE.checksum,
        )
    root = config.paths.data_root / "raw" / "uniref"
    download_record, extraction_records = stream_extract_nested_members_atomic(
        source,
        {
            outer50: (
                member50,
                root / _uniref_output_name("uniref50", member50),
            ),
            outer90: (
                member90,
                root / _uniref_output_name("uniref90", member90),
            ),
        },
        config.runtime.minimum_free_gib,
    )
    _append_manifest(
        manifest,
        [download_record, *extraction_records],
        {"dataset": "uniref"},
    )


if __name__ == "__main__":
    main()
