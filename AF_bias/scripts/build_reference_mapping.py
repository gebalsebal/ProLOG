#!/usr/bin/env python3
"""Extract RfaH reference chains and map PDB residues to the query sequence."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from Bio.PDB import MMCIFIO, MMCIFParser, Select
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.SeqUtils import seq1


ROOT = Path(__file__).resolve().parents[1]
QUERY_FASTA = ROOT / "inputs/ecoli_RfaH_full_length.fasta"
AUTHOR_RANGE_FILE = (
    ROOT
    / "data/author_code/AF2_benchmark/SPEACH_AF/SPEACH_AF_contacts/range_fs_pairs_all.txt"
)
AUTHOR_COMMIT_FILE = ROOT / "data/author_code/AF2_benchmark_commit.txt"
REFERENCE_DIR = ROOT / "data/references"

REFERENCES = {
    "2OUG": {
        "auth_chain": "C",
        "raw": REFERENCE_DIR / "raw/2OUG.cif",
        "output": REFERENCE_DIR / "2OUG_C.cif",
        "url": "https://files.rcsb.org/download/2OUG.cif",
        "state": "alpha-helical/autoinhibited",
    },
    "6C6S": {
        "auth_chain": "D",
        "raw": REFERENCE_DIR / "raw/6C6S.cif",
        "output": REFERENCE_DIR / "6C6S_D.cif",
        "url": "https://files.rcsb.org/download/6C6S.cif",
        "state": "beta-sheet/active",
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def scalar_list(value: str | list[str]) -> list[str]:
    return value if isinstance(value, list) else [value]


def fasta_sequence(path: Path) -> str:
    return "".join(
        line.strip() for line in path.read_text().splitlines() if not line.startswith(">")
    ).upper()


def author_ctd_range() -> tuple[int, int, str]:
    for line_number, row in enumerate(csv.reader(AUTHOR_RANGE_FILE.open()), start=1):
        if row[:2] == ["2oug_C", "6c6s_D"]:
            ranges = [tuple(map(int, item.split("-"))) for item in row[2:]]
            if len(set(ranges)) != 1:
                raise ValueError(f"Inconsistent author RfaH ranges: {ranges}")
            return ranges[0][0], ranges[0][1], f"{AUTHOR_RANGE_FILE}:{line_number}"
    raise ValueError("RfaH fold-switching range not found in author data")


class ChainSelect(Select):
    def __init__(self, chain_id: str):
        self.chain_id = chain_id

    def accept_chain(self, chain) -> bool:  # noqa: ANN001
        return chain.id == self.chain_id


def extract_and_map(pdb_id: str, spec: dict[str, object], query: str) -> dict[str, object]:
    raw = Path(spec["raw"])
    auth_chain = str(spec["auth_chain"])
    cif = MMCIF2Dict(str(raw))

    atom_auth_chains = scalar_list(cif["_atom_site.auth_asym_id"])
    atom_label_chains = scalar_list(cif["_atom_site.label_asym_id"])
    pair_counts = Counter(
        (label, auth)
        for label, auth in zip(atom_label_chains, atom_auth_chains)
        if auth == auth_chain
    )
    if not pair_counts:
        raise ValueError(f"No atom-site chain {auth_chain} in {raw}")
    label_chain = pair_counts.most_common(1)[0][0][0]

    scheme = {
        key: scalar_list(cif[key])
        for key in (
            "_pdbx_poly_seq_scheme.asym_id",
            "_pdbx_poly_seq_scheme.entity_id",
            "_pdbx_poly_seq_scheme.seq_id",
            "_pdbx_poly_seq_scheme.mon_id",
            "_pdbx_poly_seq_scheme.pdb_seq_num",
            "_pdbx_poly_seq_scheme.auth_seq_num",
            "_pdbx_poly_seq_scheme.pdb_ins_code",
            "_pdbx_poly_seq_scheme.pdb_strand_id",
        )
    }
    scheme_rows: dict[int, dict[str, str]] = {}
    for values in zip(*scheme.values()):
        row = dict(zip(scheme, values))
        if row["_pdbx_poly_seq_scheme.asym_id"] == label_chain:
            scheme_rows[int(row["_pdbx_poly_seq_scheme.seq_id"])] = row
    if len(scheme_rows) != len(query):
        raise ValueError(f"{pdb_id} polymer length {len(scheme_rows)} != query {len(query)}")

    polymer_sequence = "".join(seq1(scheme_rows[i]["_pdbx_poly_seq_scheme.mon_id"]) for i in range(1, len(query) + 1))
    if polymer_sequence != query:
        raise ValueError(f"{pdb_id} entity sequence does not exactly match query")

    atom_columns = {
        key: scalar_list(cif[key])
        for key in (
            "_atom_site.group_PDB",
            "_atom_site.auth_asym_id",
            "_atom_site.label_asym_id",
            "_atom_site.label_seq_id",
            "_atom_site.auth_seq_id",
            "_atom_site.pdbx_PDB_ins_code",
            "_atom_site.label_comp_id",
            "_atom_site.label_atom_id",
        )
    }
    atoms: dict[int, set[str]] = defaultdict(set)
    observed: dict[int, dict[str, str]] = {}
    for values in zip(*atom_columns.values()):
        row = dict(zip(atom_columns, values))
        if (
            row["_atom_site.group_PDB"] != "ATOM"
            or row["_atom_site.auth_asym_id"] != auth_chain
            or row["_atom_site.label_asym_id"] != label_chain
            or row["_atom_site.label_seq_id"] in {".", "?"}
        ):
            continue
        query_index = int(row["_atom_site.label_seq_id"])
        atoms[query_index].add(row["_atom_site.label_atom_id"])
        observed[query_index] = row

    parser = MMCIFParser(QUIET=True, auth_chains=True, auth_residues=True)
    structure = parser.get_structure(pdb_id, str(raw))
    io = MMCIFIO()
    io.set_structure(structure)
    io.save(str(spec["output"]), select=ChainSelect(auth_chain))

    mappings: list[dict[str, object]] = []
    for query_index, query_aa in enumerate(query, start=1):
        scheme_row = scheme_rows[query_index]
        atom_names = atoms.get(query_index, set())
        observed_row = observed.get(query_index)
        mappings.append(
            {
                "query_index": query_index,
                "query_aa": query_aa,
                "pdb_id": pdb_id,
                "auth_chain_id": auth_chain,
                "label_asym_id": label_chain,
                "entity_id": scheme_row["_pdbx_poly_seq_scheme.entity_id"],
                "pdb_auth_seq_id": (
                    observed_row["_atom_site.auth_seq_id"]
                    if observed_row
                    else scheme_row["_pdbx_poly_seq_scheme.auth_seq_num"]
                ),
                "pdb_ins_code": (
                    observed_row["_atom_site.pdbx_PDB_ins_code"]
                    if observed_row
                    else scheme_row["_pdbx_poly_seq_scheme.pdb_ins_code"]
                ),
                "pdb_resname": scheme_row["_pdbx_poly_seq_scheme.mon_id"],
                "observed": bool(atom_names),
                "has_N": "N" in atom_names,
                "has_CA": "CA" in atom_names,
                "has_C": "C" in atom_names,
                "has_O": "O" in atom_names,
            }
        )
    return {
        "pdb_id": pdb_id,
        "auth_chain_id": auth_chain,
        "label_asym_id": label_chain,
        "entity_id": mappings[0]["entity_id"],
        "entity_sequence_exact_query_match": True,
        "entity_sequence_length": len(polymer_sequence),
        "entity_sequence_sha256": hashlib.sha256(polymer_sequence.encode()).hexdigest(),
        "observed_query_indices": [m["query_index"] for m in mappings if m["observed"]],
        "complete_backbone_query_indices": [
            m["query_index"] for m in mappings if all(m[key] for key in ("has_N", "has_CA", "has_C", "has_O"))
        ],
        "mappings": mappings,
    }


def contiguous_ranges(indices: list[int]) -> list[str]:
    if not indices:
        return []
    ranges: list[str] = []
    start = previous = indices[0]
    for index in indices[1:]:
        if index != previous + 1:
            ranges.append(str(start) if start == previous else f"{start}-{previous}")
            start = index
        previous = index
    ranges.append(str(start) if start == previous else f"{start}-{previous}")
    return ranges


def main() -> None:
    query = fasta_sequence(QUERY_FASTA)
    ctd_start, ctd_end, ctd_source = author_ctd_range()
    mapped = {pdb_id: extract_and_map(pdb_id, spec, query) for pdb_id, spec in REFERENCES.items()}

    complete_sets = {
        pdb_id: set(record["complete_backbone_query_indices"])
        for pdb_id, record in mapped.items()
    }
    author_ctd = set(range(ctd_start, ctd_end + 1))
    common_ctd = sorted(author_ctd.intersection(*complete_sets.values()))

    output = REFERENCE_DIR / "residue_mapping.tsv"
    fieldnames = [
        "query_index", "query_aa", "pdb_id", "auth_chain_id", "label_asym_id",
        "entity_id", "pdb_auth_seq_id", "pdb_ins_code", "pdb_resname", "observed",
        "has_N", "has_CA", "has_C", "has_O", "in_author_ctd_region",
        "in_common_ctd_comparison",
    ]
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for pdb_id in REFERENCES:
            for row in mapped[pdb_id]["mappings"]:
                row = dict(row)
                row["in_author_ctd_region"] = row["query_index"] in author_ctd
                row["in_common_ctd_comparison"] = row["query_index"] in common_ctd
                writer.writerow(row)

    manifest = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "query_length": len(query),
        "query_sequence_sha256": hashlib.sha256(query.encode()).hexdigest(),
        "author_code_commit": AUTHOR_COMMIT_FILE.read_text().strip(),
        "author_ctd_definition": {
            "query_index_range_1_based_inclusive": f"{ctd_start}-{ctd_end}",
            "source": ctd_source,
            "basis": "RfaH fold-switching-region row in the authors' contact-range data",
        },
        "common_ctd_comparison": {
            "criterion": "within author CTD range and N/CA/C/O backbone atoms present in both references",
            "query_index_ranges_1_based_inclusive": contiguous_ranges(common_ctd),
            "query_indices": common_ctd,
            "residue_count": len(common_ctd),
        },
        "mapping_file": str(output.relative_to(ROOT)),
        "mapping_file_sha256": sha256(output),
        "references": {},
    }
    for pdb_id, spec in REFERENCES.items():
        record = mapped[pdb_id]
        observed = record["observed_query_indices"]
        complete = record["complete_backbone_query_indices"]
        manifest["references"][pdb_id] = {
            "state": spec["state"],
            "download_url": spec["url"],
            "raw_entry_file": str(Path(spec["raw"]).relative_to(ROOT)),
            "raw_entry_sha256": sha256(Path(spec["raw"])),
            "extracted_chain_file": str(Path(spec["output"]).relative_to(ROOT)),
            "extracted_chain_sha256": sha256(Path(spec["output"])),
            "auth_chain_id": record["auth_chain_id"],
            "label_asym_id": record["label_asym_id"],
            "entity_id": record["entity_id"],
            "entity_sequence_exact_query_match": True,
            "entity_sequence_length": record["entity_sequence_length"],
            "entity_sequence_sha256": record["entity_sequence_sha256"],
            "observed_query_index_ranges": contiguous_ranges(observed),
            "missing_query_indices": sorted(set(range(1, len(query) + 1)) - set(observed)),
            "complete_backbone_query_index_ranges": contiguous_ranges(complete),
        }
    (REFERENCE_DIR / "reference_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
