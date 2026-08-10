#!/usr/bin/env python3
"""Validate a ColabFold A3M and write a deduplicated experimental copy."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


CANONICAL_AA = set("ACDEFGHIKLMNPQRSTVWY")
RECOGNIZED_AA = CANONICAL_AA | set("BXZJUO")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_fasta(path: Path) -> tuple[str, str]:
    header = ""
    sequence: list[str] = []
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            if header:
                raise ValueError(f"Expected one FASTA record in {path}")
            header = line[1:].strip()
        elif line.strip():
            sequence.append(line.strip())
    if not header or not sequence:
        raise ValueError(f"No FASTA record found in {path}")
    return header, "".join(sequence).upper()


def read_a3m(path: Path) -> tuple[list[str], list[tuple[str, str]]]:
    preamble: list[str] = []
    records: list[tuple[str, str]] = []
    header: str | None = None
    sequence: list[str] = []
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            if header is not None:
                records.append((header, "".join(sequence)))
            header = line[1:].strip()
            sequence = []
        elif header is None:
            if line.strip():
                preamble.append(line.rstrip())
        elif line.strip():
            sequence.append(line.strip())
    if header is not None:
        records.append((header, "".join(sequence)))
    if not records:
        raise ValueError(f"No A3M records found in {path}")
    return preamble, records


def aligned_sequence(a3m_sequence: str) -> str:
    return "".join(char for char in a3m_sequence if not char.islower())


def quantile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return float("nan")
    position = (len(ordered) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def distribution(values: list[float]) -> dict[str, float | int]:
    return {
        "count": len(values),
        "min": min(values),
        "q05": quantile(values, 0.05),
        "q25": quantile(values, 0.25),
        "median": quantile(values, 0.50),
        "mean": sum(values) / len(values),
        "q75": quantile(values, 0.75),
        "q95": quantile(values, 0.95),
        "max": max(values),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", type=Path, required=True)
    parser.add_argument("--raw-a3m", type=Path, required=True)
    parser.add_argument("--normalized-a3m", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--generation-log", type=Path, required=True)
    args = parser.parse_args()

    query_header, query = read_fasta(args.query)
    raw_hash_before = sha256(args.raw_a3m)
    preamble, records = read_a3m(args.raw_a3m)
    aligned = [aligned_sequence(sequence) for _, sequence in records]

    if aligned[0] != query:
        raise ValueError("First A3M row is not exactly the query sequence")
    lengths = Counter(map(len, aligned))
    if lengths != {len(query): len(records)}:
        raise ValueError(f"Unexpected aligned row lengths: {dict(lengths)}")

    exact_unique = len({sequence for _, sequence in records})
    seen: set[str] = set()
    deduplicated: list[tuple[str, str]] = []
    for record, aligned_row in zip(records, aligned):
        if aligned_row not in seen:
            seen.add(aligned_row)
            deduplicated.append(record)

    args.normalized_a3m.parent.mkdir(parents=True, exist_ok=True)
    with args.normalized_a3m.open("w") as handle:
        for line in preamble:
            handle.write(line + "\n")
        for header, sequence in deduplicated:
            handle.write(f">{header}\n{sequence}\n")

    character_counts = Counter("".join(aligned))
    invalid_counts = {
        char: count
        for char, count in sorted(character_counts.items())
        if char not in RECOGNIZED_AA and char != "-"
    }
    aligned_cells = len(records) * len(query)
    gap_count = character_counts["-"]
    non_gap_count = aligned_cells - gap_count
    canonical_count = sum(character_counts[aa] for aa in CANONICAL_AA)
    recognized_count = sum(character_counts[aa] for aa in RECOGNIZED_AA)
    lowercase_insertion_count = sum(
        char.islower() for _, sequence in records for char in sequence
    )

    identities_over_query: list[float] = []
    identities_over_overlap: list[float] = []
    for sequence in aligned[1:]:
        matches = sum(a == b for a, b in zip(query, sequence))
        overlap = sum(b != "-" for b in sequence)
        identities_over_query.append(matches / len(query))
        identities_over_overlap.append(matches / overlap if overlap else 0.0)

    generation_text = args.generation_log.read_text()
    started = re.search(r"^started_at=(.+)$", generation_text, re.MULTILINE)
    finished = re.search(r"^finished_at=(.+)$", generation_text, re.MULTILINE)
    elapsed = re.search(r"^real ([0-9.]+)$", generation_text, re.MULTILINE)

    raw_hash_after = sha256(args.raw_a3m)
    if raw_hash_before != raw_hash_after:
        raise RuntimeError("Raw A3M changed during analysis")

    manifest = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "query": {
            "name": query_header,
            "length": len(query),
            "sequence_sha256": hashlib.sha256(query.encode()).hexdigest(),
            "first_msa_row_exact_match": True,
        },
        "generation": {
            "method": "remote ColabFold MMseqs2 API",
            "host_url": "https://api.colabfold.com",
            "msa_mode": "mmseqs2_uniref_env",
            "templates": False,
            "command": "/DATA/tmluser2/Protein/ColabFold/run_colabfold.sh inputs/ecoli_RfaH_full_length.fasta data/msa/raw --msa-only --msa-mode mmseqs2_uniref_env --host-url https://api.colabfold.com",
            "started_at": started.group(1) if started else None,
            "finished_at": finished.group(1) if finished else None,
            "elapsed_seconds": float(elapsed.group(1)) if elapsed else None,
            "colabfold_version": "1.6.2",
            "alphafold_colabfold_version": "2.3.18",
            "mmseqs2_version": "not reported by remote API",
            "local_mmseqs2_version_not_used": "18.8cc5c",
        },
        "files": {
            "raw_a3m": str(args.raw_a3m),
            "raw_a3m_sha256": raw_hash_after,
            "normalized_deduplicated_a3m": str(args.normalized_a3m),
            "normalized_deduplicated_a3m_sha256": sha256(args.normalized_a3m),
        },
        "msa_statistics": {
            "input_rows": len(records),
            "exact_a3m_unique_rows": exact_unique,
            "exact_a3m_duplicate_rows": len(records) - exact_unique,
            "aligned_unique_rows": len(deduplicated),
            "aligned_duplicate_rows_removed": len(records) - len(deduplicated),
            "aligned_length": len(query),
            "aligned_cells": aligned_cells,
            "non_gap_cells": non_gap_count,
            "gap_cells": gap_count,
            "gap_fraction": gap_count / aligned_cells,
            "occupancy_fraction": non_gap_count / aligned_cells,
            "canonical_residue_fraction_of_all_cells": canonical_count / aligned_cells,
            "canonical_residue_fraction_of_non_gap_cells": canonical_count / non_gap_count,
            "recognized_residue_fraction_of_non_gap_cells": recognized_count / non_gap_count,
            "lowercase_insertion_characters": lowercase_insertion_count,
            "invalid_aligned_character_counts": invalid_counts,
            "identity_to_query_over_query_length_excluding_query": distribution(identities_over_query),
            "identity_to_query_over_non_gap_overlap_excluding_query": distribution(identities_over_overlap),
        },
        "model_input_defaults": {
            "model_type": "alphafold2_ptm",
            "available_monomer_parameter_names": [
                *[f"model_{i}" for i in range(1, 6)],
                *[f"model_{i}_ptm" for i in range(1, 6)],
            ],
            "parameter_archive": "alphafold_params_2021-07-14.tar",
            "max_msa": "512:5120",
            "max_seq": 512,
            "max_extra_seq": 5120,
            "subsampling": "query row fixed first; remaining rows randomly shuffled; unselected rows become extra MSA, then extra MSA is randomly cropped",
            "random_seed": 0,
            "resample_msa_in_recycling": True,
            "num_recycles_zero_semantics": "one initial forward pass (R0) and zero recycling-feedback passes",
        },
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
