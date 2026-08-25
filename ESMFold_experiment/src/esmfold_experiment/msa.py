"""A3M normalization and memory-bounded sequence reweighting."""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np


_ALIGNED_ALPHABET = frozenset("ACDEFGHIKLMNPQRSTVWYBXZJUO-")
_TRROSETTA_ALPHABET = np.asarray(list("ARNDCQEGHILKMFPSTWYV-"), dtype="U1")


@dataclass(frozen=True)
class RejectedMsaRow:
    header: str
    reason: str


@dataclass(frozen=True)
class NormalizedMsa:
    query_sequence: str
    msa: np.ndarray
    raw_depth: int
    unique_depth: int
    rejected_rows: Tuple[RejectedMsaRow, ...]

    @property
    def rejected_depth(self) -> int:
        return len(self.rejected_rows)

    @property
    def neff(self) -> float:
        return compute_neff(self.msa)

    @property
    def neff_per_length(self) -> float:
        return self.neff / len(self.query_sequence)


def _a3m_records(path: Path) -> List[Tuple[str, str]]:
    records: List[Tuple[str, str]] = []
    header = None
    sequence: List[str] = []
    for line_number, raw_line in enumerate(
        Path(path).read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if header is not None:
                records.append((header, "".join(sequence)))
            header = line[1:].strip()
            sequence = []
        elif header is None:
            raise ValueError(f"A3M sequence precedes first header at line {line_number}")
        else:
            sequence.append(line)
    if header is not None:
        records.append((header, "".join(sequence)))
    if not records:
        raise ValueError(f"No A3M records found in {path}")
    return records


def _query_aligned(sequence: str) -> str:
    return "".join(
        character
        for character in sequence
        if not character.islower() and character != "."
    ).upper()


def normalize_a3m_to_query(a3m_path: Path) -> NormalizedMsa:
    """Remove insertion columns and retain only valid query-length rows."""

    records = _a3m_records(Path(a3m_path))
    query = _query_aligned(records[0][1])
    if not query:
        raise ValueError("A3M query is empty after removing insertions")
    if "-" in query:
        raise ValueError("A3M query contains a gap")
    invalid_query = sorted(set(query) - _ALIGNED_ALPHABET)
    if invalid_query:
        raise ValueError(f"A3M query contains invalid character(s): {''.join(invalid_query)}")

    accepted: List[str] = []
    rejected: List[RejectedMsaRow] = []
    seen = set()
    for header, raw_sequence in records:
        aligned = _query_aligned(raw_sequence)
        if len(aligned) != len(query):
            rejected.append(
                RejectedMsaRow(
                    header,
                    f"{len(aligned)} query-aligned columns; expected {len(query)}",
                )
            )
            continue
        invalid = sorted(set(aligned) - _ALIGNED_ALPHABET)
        if invalid:
            rejected.append(
                RejectedMsaRow(header, f"invalid aligned character(s): {''.join(invalid)}")
            )
            continue
        if aligned not in seen:
            seen.add(aligned)
            accepted.append(aligned)
    if not accepted or accepted[0] != query:
        raise ValueError("A3M query row was rejected or did not remain first")
    matrix = np.asarray([list(row) for row in accepted], dtype="U1")
    return NormalizedMsa(query, matrix, len(records), len(accepted), tuple(rejected))


def normalize_encoded_msa_to_query(
    encoded_msa: np.ndarray, query_sequence: str
) -> NormalizedMsa:
    """Decode the official trRosetta 21-state NPZ MSA representation."""

    encoded = np.asarray(encoded_msa)
    if encoded.ndim != 2 or encoded.shape[0] == 0 or encoded.shape[1] == 0:
        raise ValueError("encoded MSA must be a non-empty two-dimensional array")
    if not np.issubdtype(encoded.dtype, np.integer):
        raise ValueError("encoded MSA must contain integer state codes")
    if np.any(encoded < 0) or np.any(encoded >= len(_TRROSETTA_ALPHABET)):
        raise ValueError(
            "encoded MSA contains codes outside the official 21-state alphabet"
        )
    decoded = _TRROSETTA_ALPHABET[encoded]
    query = query_sequence.upper()
    observed_query = "".join(decoded[0].tolist())
    if observed_query != query:
        raise ValueError("encoded MSA query does not exactly match the cohort sequence")
    accepted = []
    seen = set()
    for row in decoded:
        sequence = "".join(row.tolist())
        if sequence not in seen:
            seen.add(sequence)
            accepted.append(row)
    matrix = np.asarray(accepted, dtype="U1")
    return NormalizedMsa(query, matrix, len(decoded), len(matrix), ())


def compute_neff(msa: np.ndarray, identity_cutoff: float = 0.8) -> float:
    """Return inverse-neighborhood Neff at a fractional identity cutoff.

    Identity is evaluated only where both sequences are non-gap. Pairs with no
    comparable positions have identity zero and are not neighbors; every row is
    nevertheless its own neighbor, including an all-gap row.
    """

    matrix = np.asarray(msa).astype("U1", copy=False)
    if matrix.ndim != 2:
        raise ValueError("msa must be a two-dimensional rectangular array")
    if matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError("msa must contain at least one row and one column")
    if not math.isfinite(identity_cutoff) or not 0.0 < identity_cutoff <= 1.0:
        raise ValueError("identity_cutoff must be a fraction in (0, 1]")

    depth, length = matrix.shape
    max_pair_cells = 2_000_000
    block = min(256, max(1, int(math.sqrt(max_pair_cells / max(length, 1)))))
    neighbor_counts = np.zeros(depth, dtype=np.int64)
    for row_start in range(0, depth, block):
        row_stop = min(row_start + block, depth)
        left = matrix[row_start:row_stop]
        counts = np.zeros(row_stop - row_start, dtype=np.int64)
        for column_start in range(0, depth, block):
            column_stop = min(column_start + block, depth)
            right = matrix[column_start:column_stop]
            comparable = (left[:, None, :] != "-") & (right[None, :, :] != "-")
            comparable_counts = comparable.sum(axis=2)
            match_counts = (
                (left[:, None, :] == right[None, :, :]) & comparable
            ).sum(axis=2)
            neighbors = (comparable_counts > 0) & (
                match_counts >= identity_cutoff * comparable_counts
            )
            overlap_start = max(row_start, column_start)
            overlap_stop = min(row_stop, column_stop)
            for global_index in range(overlap_start, overlap_stop):
                neighbors[
                    global_index - row_start, global_index - column_start
                ] = True
            counts += neighbors.sum(axis=1)
        neighbor_counts[row_start:row_stop] = counts
    return float(np.sum(1.0 / neighbor_counts))


def write_normalized_a3m(normalized: NormalizedMsa, destination: Path) -> None:
    """Write valid, unique query-aligned rows as an A3M-compatible FASTA."""

    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for index, row in enumerate(normalized.msa):
        lines.extend((f">normalized_{index}", "".join(row.tolist())))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
