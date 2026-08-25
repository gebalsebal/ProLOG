"""Exact query-coordinate mapping and C-alpha contact truth."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


_THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M", "SEC": "U", "PYL": "O",
}


@dataclass(frozen=True)
class StructureCoordinates:
    coordinates: np.ndarray
    coordinate_mask: np.ndarray
    query_positions: Tuple[int, ...]
    pdb_residue_ids: Tuple[str, ...]


@dataclass(frozen=True)
class ContactTruth:
    distances: np.ndarray
    contacts: np.ndarray
    valid_mask: np.ndarray


def _unique_subsequence_mapping(observed: str, query: str) -> Tuple[int, ...]:
    earliest: List[int] = []
    cursor = 0
    for residue in observed:
        position = query.find(residue, cursor)
        if position < 0:
            raise ValueError(
                f"structure sequence {observed!r} is inconsistent with query {query!r}"
            )
        earliest.append(position)
        cursor = position + 1

    latest_reversed: List[int] = []
    cursor = len(query)
    for residue in reversed(observed):
        position = query.rfind(residue, 0, cursor)
        if position < 0:
            raise ValueError(
                f"structure sequence {observed!r} is inconsistent with query {query!r}"
            )
        latest_reversed.append(position)
        cursor = position
    latest = list(reversed(latest_reversed))
    if earliest != latest:
        raise ValueError(
            "ambiguous structure-to-query residue mapping; refusing to shift coordinates"
        )
    return tuple(earliest)


def load_ca_coordinates(
    pdb_path: Path, query_sequence: str, chain_id: Optional[str] = None
) -> StructureCoordinates:
    """Load one C-alpha per PDB residue and map it uniquely onto the query."""

    query = query_sequence.upper()
    if not query:
        raise ValueError("query_sequence must be non-empty")
    residues: Dict[Tuple[str, str, str], Tuple[str, np.ndarray]] = {}
    seen_model = False
    with Path(pdb_path).open(encoding="utf-8") as handle:
        for line in handle:
            record = line[:6].strip()
            if record == "MODEL":
                if seen_model:
                    break
                seen_model = True
                continue
            if record == "ENDMDL":
                break
            if record not in {"ATOM", "HETATM"} or line[12:16].strip() != "CA":
                continue
            altloc = line[16:17]
            if altloc not in {" ", "A"}:
                continue
            residue_name = line[17:20].strip().upper()
            residue = _THREE_TO_ONE.get(residue_name)
            if residue is None:
                raise ValueError(f"Unsupported PDB residue {residue_name!r}")
            atom_chain = line[21:22].strip() or "_"
            if chain_id is not None and atom_chain != chain_id:
                continue
            residue_number = line[22:26].strip()
            insertion_code = line[26:27].strip()
            key = (atom_chain, residue_number, insertion_code)
            if key in residues:
                continue
            try:
                coordinate = np.asarray(
                    [float(line[30:38]), float(line[38:46]), float(line[46:54])],
                    dtype=np.float64,
                )
            except ValueError as error:
                raise ValueError(
                    f"Malformed C-alpha coordinate in {pdb_path}: {line.rstrip()}"
                ) from error
            residues[key] = (residue, coordinate)

    if not residues:
        raise ValueError(f"No C-alpha coordinates found in {pdb_path}")
    chains = {key[0] for key in residues}
    if chain_id is None and len(chains) != 1:
        raise ValueError(f"Expected one PDB chain, observed {sorted(chains)}")
    selected_chain = chain_id or next(iter(chains))
    selected = [(key, value) for key, value in residues.items() if key[0] == selected_chain]
    observed = "".join(value[0] for _, value in selected)
    positions = _unique_subsequence_mapping(observed, query)

    coordinates = np.full((len(query), 3), np.nan, dtype=np.float64)
    coordinate_mask = np.zeros(len(query), dtype=bool)
    residue_ids = []
    for position, (key, (_, coordinate)) in zip(positions, selected):
        coordinates[position] = coordinate
        coordinate_mask[position] = True
        residue_ids.append(f"{key[0]}:{key[1]}{key[2]}")
    return StructureCoordinates(coordinates, coordinate_mask, positions, tuple(residue_ids))


def build_contact_truth(
    coordinates: np.ndarray,
    coordinate_mask: np.ndarray,
    distance_angstrom: float = 8.0,
) -> ContactTruth:
    """Build strict C-alpha distance truth while preserving missing pairs."""

    points = np.asarray(coordinates, dtype=np.float64)
    mask = np.asarray(coordinate_mask, dtype=bool)
    if points.ndim != 2 or points.shape[1] != 3 or mask.shape != (points.shape[0],):
        raise ValueError("coordinates must have shape (L, 3) and mask shape (L,)")
    if not np.isfinite(distance_angstrom) or distance_angstrom <= 0:
        raise ValueError("distance_angstrom must be positive and finite")
    valid = mask[:, None] & mask[None, :]
    deltas = points[:, None, :] - points[None, :, :]
    distances = np.sqrt(np.sum(deltas * deltas, axis=-1))
    distances[~valid] = np.nan
    contacts = valid & (distances < distance_angstrom)
    return ContactTruth(distances, contacts, valid)
