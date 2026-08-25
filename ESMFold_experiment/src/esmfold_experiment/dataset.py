"""Stable-ID parsing and validation for the public trRosetta cohort."""

import re
import tarfile
from pathlib import Path
from typing import Collection, Iterator, List, Optional, Tuple

import pandas as pd


DEFAULT_TRROSETTA_COUNT = 15_051
CANONICAL_TRROSETTA_IDS_PATH = (
    Path(__file__).with_name("resources") / "trrosetta_15051_ids.txt"
)
_PROTEIN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWYBXZJUO")


class CohortValidationError(ValueError):
    """A cohort failed count, uniqueness, or record-integrity validation."""

    def __init__(self, diagnostic: str, cohort: pd.DataFrame) -> None:
        super().__init__(diagnostic)
        self.diagnostic = diagnostic
        self.cohort = cohort


def _read_fasta_text(path: Path) -> str:
    source = Path(path)
    if tarfile.is_tarfile(source):
        with tarfile.open(source, "r:*") as archive:
            members = [
                member
                for member in archive.getmembers()
                if member.isfile()
                and Path(member.name).suffix.casefold() in {".fa", ".faa", ".fasta"}
            ]
            if len(members) != 1:
                raise ValueError(
                    f"Expected exactly one FASTA member in {source}, observed {len(members)}"
                )
            handle = archive.extractfile(members[0])
            if handle is None:
                raise ValueError(f"Could not read FASTA member {members[0].name}")
            return handle.read().decode("utf-8")
    return source.read_text(encoding="utf-8")


def _fasta_records(text: str) -> Iterator[Tuple[str, str]]:
    header = None
    sequence: List[str] = []
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if header is not None:
                yield header, "".join(sequence)
            header = line[1:].strip()
            sequence = []
        elif header is None:
            raise ValueError(f"Sequence data precedes the first FASTA header at line {line_number}")
        else:
            sequence.append(line)
    if header is not None:
        yield header, "".join(sequence)


def load_expected_ids(path: Path) -> Tuple[str, ...]:
    """Load a unique, validated stable-ID manifest in declared order."""

    expected = []
    seen = set()
    for line_number, raw_line in enumerate(
        Path(path).read_text(encoding="utf-8").splitlines(), start=1
    ):
        protein_id = raw_line.strip()
        if not protein_id or protein_id.startswith("#"):
            continue
        if protein_id in seen:
            raise ValueError(
                f"duplicate expected ID at line {line_number}: {protein_id}"
            )
        if not _PROTEIN_ID.fullmatch(protein_id):
            raise ValueError(f"invalid expected ID at line {line_number}: {protein_id}")
        seen.add(protein_id)
        expected.append(protein_id)
    if not expected:
        raise ValueError("expected-ID manifest must contain at least one ID")
    return tuple(expected)


def load_cohort(
    fasta_path: Path,
    expected_count: Optional[int] = None,
    *,
    expected_ids: Optional[Collection[str]] = None,
) -> pd.DataFrame:
    """Parse a FASTA into one status-bearing row per stable protein ID."""

    if expected_ids is None and expected_count is None:
        expected_ids = load_expected_ids(CANONICAL_TRROSETTA_IDS_PATH)
    if expected_ids is None and (expected_count is None or expected_count <= 0):
        raise ValueError("expected_count must be greater than zero")
    expected_id_set = set(expected_ids) if expected_ids is not None else None
    if expected_id_set is not None and len(expected_id_set) != len(expected_ids):
        raise ValueError("expected_ids must be unique")
    grouped = {}
    invalid_ids: List[str] = []
    for record_index, (header, raw_sequence) in enumerate(
        _fasta_records(_read_fasta_text(Path(fasta_path))), start=1
    ):
        protein_id = header.split()[0] if header else ""
        if not _PROTEIN_ID.fullmatch(protein_id):
            invalid_ids.append(protein_id or f"<record {record_index}>")
            continue
        grouped.setdefault(protein_id, []).append(raw_sequence.upper())

    rows = []
    duplicate_ids = []
    for protein_id, sequences in grouped.items():
        sequence = sequences[0]
        failures = []
        if len(sequences) > 1:
            duplicate_ids.append(protein_id)
            failures.append(f"duplicate FASTA records ({len(sequences)})")
        if not sequence:
            failures.append("empty sequence")
        invalid_residues = sorted(set(sequence) - _AMINO_ACIDS)
        if invalid_residues:
            failures.append(f"invalid residue(s): {''.join(invalid_residues)}")
        rows.append(
            {
                "protein_id": protein_id,
                "sequence": sequence,
                "length": len(sequence),
                "status": "failed" if failures else "ok",
                "failure_reason": "; ".join(failures),
            }
        )

    cohort = pd.DataFrame(
        rows,
        columns=["protein_id", "sequence", "length", "status", "failure_reason"],
    )
    observed = len(grouped)
    diagnostics = []
    if expected_id_set is not None:
        observed_ids = set(grouped)
        missing_ids = sorted(expected_id_set - observed_ids)
        unexpected_ids = sorted(observed_ids - expected_id_set)
        if missing_ids:
            diagnostics.append(f"missing IDs: {', '.join(missing_ids)}")
        if unexpected_ids:
            diagnostics.append(f"unexpected IDs: {', '.join(unexpected_ids)}")
    elif observed != expected_count:
        diagnostics.append(f"expected {expected_count} unique IDs, observed {observed}")
    if duplicate_ids:
        diagnostics.append(f"duplicate IDs: {', '.join(sorted(duplicate_ids))}")
    if invalid_ids:
        diagnostics.append(f"invalid protein IDs: {', '.join(invalid_ids)}")
    failed_ids = cohort.loc[cohort["status"] != "ok", "protein_id"].tolist()
    if failed_ids:
        diagnostics.append(f"failed records: {', '.join(failed_ids)}")
    if diagnostics:
        raise CohortValidationError("; ".join(diagnostics), cohort)
    return cohort
