"""Direct-coupling evolutionary-signal metrics and structure-only baseline contact P@L."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass, replace
from itertools import combinations
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

import numpy as np

from esmfold_experiment.contacts import long_range_precision_at_l
from esmfold_experiment.msa import normalize_a3m_to_query


DCA_SCHEMA_VERSION = 1
PYDCA_UPSTREAM_COMMIT = "2ce39539c99d359c21b35cc4a40803abf4573747"


@dataclass(frozen=True)
class DcaSignal:
    status: str
    neff_per_length: float
    top_l_apc_mean: Optional[float]
    background_median: Optional[float]
    top_l_background_gap: Optional[float]
    bootstrap_top_l_jaccard: Optional[float]
    eligible_pair_count: int
    top_l_pair_count: int


@dataclass(frozen=True)
class DcaRunSettings:
    pseudocount: float = 0.5
    sequence_identity: float = 0.8
    long_range_separation: int = 24
    minimum_neff: float = 32.0
    bootstrap_replicates: int = 20
    seed: int = 0

    def __post_init__(self) -> None:
        if self.pseudocount != 0.5:
            raise ValueError("Task 7 requires pseudocount exactly 0.5")
        if not 0.0 < self.sequence_identity <= 1.0:
            raise ValueError("sequence_identity must be in (0, 1]")
        if self.long_range_separation != 24:
            raise ValueError("Task 7 requires long_range_separation exactly 24")
        if self.minimum_neff != 32.0:
            raise ValueError("Task 7 requires minimum_neff exactly 32")
        if self.bootstrap_replicates < 0:
            raise ValueError("bootstrap_replicates cannot be negative")


@dataclass(frozen=True)
class DcaBackendProvenance:
    backend: str
    version: str
    code_version: str


def _square_numeric(scores: np.ndarray) -> np.ndarray:
    array = np.asarray(scores)
    if array.ndim != 2 or array.shape[0] != array.shape[1]:
        raise ValueError("scores must be a square matrix")
    if not np.issubdtype(array.dtype, np.number):
        raise ValueError("scores must be numeric")
    array = array.astype(np.float64, copy=False)
    if not np.isfinite(array).all():
        raise ValueError("scores must be finite")
    return array


def apc_correct(scores: np.ndarray) -> np.ndarray:
    """Apply average-product correction to a finite square score matrix."""

    array = _square_numeric(scores)
    if array.shape[0] == 1:
        return np.zeros_like(array)
    off_diagonal = array.copy()
    np.fill_diagonal(off_diagonal, 0.0)
    site_means = off_diagonal.sum(axis=1) / (array.shape[0] - 1)
    overall = float(site_means.mean())
    if overall == 0.0:
        corrected = off_diagonal
    else:
        corrected = off_diagonal - np.outer(site_means, site_means) / overall
    np.fill_diagonal(corrected, 0.0)
    return corrected


def eligible_long_range_pairs(
    scores: np.ndarray, separation: int = 24
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return finite upper-triangle pairs with ``j - i >= separation``."""

    array = _square_numeric(scores)
    if not isinstance(separation, (int, np.integer)) or separation < 1:
        raise ValueError("separation must be a positive integer")
    pair_i, pair_j = np.triu_indices(array.shape[0], k=int(separation))
    values = array[pair_i, pair_j]
    finite = np.isfinite(values)
    return pair_i[finite], pair_j[finite], values[finite]


def _ranked_pair_set(
    scores: np.ndarray, separation: int, top_count: Optional[int] = None
) -> frozenset[tuple[int, int]]:
    pair_i, pair_j, values = eligible_long_range_pairs(scores, separation)
    count = min(len(values), scores.shape[0] if top_count is None else top_count)
    order = np.lexsort((pair_j, pair_i, -values))[:count]
    return frozenset(zip(pair_i[order].tolist(), pair_j[order].tolist()))


def summarize_dca_signal(
    scores: np.ndarray, neff: float, length: int, separation: int
) -> DcaSignal:
    """Summarize structure-independent APC coupling strength for one protein."""

    if not math.isfinite(neff) or neff < 0.0:
        raise ValueError("neff must be finite and non-negative")
    if not isinstance(length, (int, np.integer)) or length <= 0:
        raise ValueError("length must be a positive integer")
    array = _square_numeric(scores)
    if array.shape != (length, length):
        raise ValueError("score dimensions must equal length")
    neff_per_length = float(neff / length)
    if neff < 32.0:
        return DcaSignal(
            "dca_insufficient_depth", neff_per_length, None, None, None, None, 0, 0
        )
    pair_i, pair_j, values = eligible_long_range_pairs(array, separation)
    eligible_count = int(values.size)
    if eligible_count == 0:
        return DcaSignal(
            "no_valid_long_range_pairs", neff_per_length, None, None, None, None, 0, 0
        )
    top_count = min(int(length), eligible_count)
    order = np.lexsort((pair_j, pair_i, -values))
    top_mean = float(np.mean(values[order[:top_count]]))
    background = float(np.median(values))
    return DcaSignal(
        "ok",
        neff_per_length,
        top_mean,
        background,
        top_mean - background,
        None,
        eligible_count,
        top_count,
    )


def bootstrap_rank_stability(
    msa: np.ndarray,
    replicates: int,
    seed: int,
    scorer: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    separation: int = 24,
    top_count: Optional[int] = None,
) -> float:
    """Return mean pairwise Jaccard stability across recomputed MSA bootstraps.

    The query row is fixed as row zero. The remaining rows are sampled with
    replacement at their original count. The scorer must recompute sequence
    weights and couplings for each supplied replicate.
    """

    matrix = np.asarray(msa).astype("U1", copy=False)
    if matrix.ndim != 2 or not matrix.size:
        raise ValueError("msa must be a non-empty two-dimensional array")
    if replicates < 2:
        raise ValueError("at least two bootstrap replicates are required")
    if matrix.shape[0] < 2:
        raise ValueError("bootstrap requires a query and at least one nonquery row")
    if scorer is None:
        raise ValueError("scorer is required so scores are recomputed per replicate")
    rng = np.random.default_rng(seed)
    ranked = []
    for _ in range(replicates):
        sampled = rng.integers(1, matrix.shape[0], size=matrix.shape[0] - 1)
        replicate = np.concatenate((matrix[:1], matrix[sampled]), axis=0)
        scores = scorer(replicate)
        ranked.append(_ranked_pair_set(scores, separation, top_count))
    similarities = []
    for left, right in combinations(ranked, 2):
        union = left | right
        similarities.append(1.0 if not union else len(left & right) / len(union))
    return float(np.mean(similarities))


def _write_msa_fasta(msa: np.ndarray, destination: Path) -> None:
    matrix = np.asarray(msa).astype("U1", copy=False)
    if matrix.ndim != 2 or not matrix.size:
        raise ValueError("msa must be a non-empty two-dimensional array")
    destination.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for index, row in enumerate(matrix):
        lines.extend((f">sequence_{index}", "".join(row.tolist())))
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")


class PydcaMfDcaAdapter:
    """Adapter for pydca mfDCA Frobenius coupling scores with APC."""

    backend = "pydca.meanfield_dca.MeanFieldDCA"

    def __init__(
        self,
        *,
        work_root: Path,
        version: Optional[str] = None,
        mean_field_dca_class: Optional[type] = None,
        pseudocount: float = 0.5,
        sequence_identity: float = 0.8,
    ) -> None:
        if pseudocount != 0.5:
            raise ValueError("Task 7 requires pydca pseudocount exactly 0.5")
        if mean_field_dca_class is None:
            from pydca.meanfield_dca.meanfield_dca import MeanFieldDCA

            mean_field_dca_class = MeanFieldDCA
        if version is None:
            try:
                from importlib.metadata import version as package_version

                version = package_version("pydca")
            except Exception:
                version = "unknown"
        self.version = version
        self.work_root = Path(work_root)
        self.mean_field_dca_class = mean_field_dca_class
        self.pseudocount = pseudocount
        self.sequence_identity = sequence_identity

    def score(self, msa: np.ndarray, *, run_name: str) -> np.ndarray:
        matrix = np.asarray(msa).astype("U1", copy=False)
        alignment = self.work_root / run_name / "normalized_msa.fasta"
        _write_msa_fasta(matrix, alignment)
        model = self.mean_field_dca_class(
            str(alignment),
            "protein",
            pseudocount=self.pseudocount,
            seqid=self.sequence_identity,
        )
        ranked = model.compute_sorted_FN_APC()
        scores = np.zeros((matrix.shape[1], matrix.shape[1]), dtype=np.float64)
        seen = set()
        for pair, value in ranked:
            if len(pair) != 2:
                raise ValueError("pydca FN-APC result contains an invalid pair")
            left, right = (int(pair[0]), int(pair[1]))
            if not 0 <= left < right < matrix.shape[1] or (left, right) in seen:
                raise ValueError("pydca FN-APC result contains an invalid or duplicate pair")
            score = float(value)
            if not math.isfinite(score):
                raise ValueError("pydca FN-APC result contains a non-finite score")
            seen.add((left, right))
            scores[left, right] = scores[right, left] = score
        expected_pairs = matrix.shape[1] * (matrix.shape[1] - 1) // 2
        if len(seen) != expected_pairs:
            raise ValueError("pydca FN-APC result does not contain every residue pair")
        return scores


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_digest(value: Mapping[str, Any]) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.",
            suffix=".tmp", delete=False
        ) as handle:
            temporary = Path(handle.name)
            json.dump(value, handle, sort_keys=True, separators=(",", ":"))
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _record_path(output_path: Path, protein_id: str) -> Path:
    name = hashlib.sha256(protein_id.encode()).hexdigest()
    return output_path.with_name(f"{output_path.name}.records") / f"{name}.json"


def _compact_records(output_path: Path) -> None:
    directory = output_path.with_name(f"{output_path.name}.records")
    rows = [json.loads(path.read_text()) for path in sorted(directory.glob("*.json"))]
    rows.sort(key=lambda row: row["protein_id"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=output_path.parent,
            prefix=f".{output_path.name}.", suffix=".tmp", delete=False
        ) as handle:
            temporary = Path(handle.name)
            for row in rows:
                json.dump(row, handle, sort_keys=True, separators=(",", ":"))
                handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, output_path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def run_dca_record(
    *,
    protein_id: str,
    normalized_msa_path: Path,
    neff: float,
    structure_truth_path: Optional[Path],
    output_path: Path,
    adapter: Any,
    settings: DcaRunSettings,
    provenance: DcaBackendProvenance,
    resume: bool,
) -> dict[str, Any]:
    """Compute and atomically publish one resumable per-protein DCA record."""

    msa_path = Path(normalized_msa_path)
    truth_path = Path(structure_truth_path) if structure_truth_path else None
    normalized = normalize_a3m_to_query(msa_path)
    length = normalized.msa.shape[1]
    per_protein_seed = int.from_bytes(
        hashlib.sha256(f"{settings.seed}:{protein_id}".encode()).digest()[:8], "big"
    )
    resume_inputs = {
        "protein_id": protein_id,
        "neff": float(neff),
        "normalized_msa_sha256": _sha256(msa_path),
        "structure_truth_sha256": _sha256(truth_path) if truth_path else None,
        "backend": provenance.backend,
        "backend_version": provenance.version,
        "pseudocount": settings.pseudocount,
        "sequence_identity": settings.sequence_identity,
        "long_range_separation": settings.long_range_separation,
        "minimum_neff": settings.minimum_neff,
        "bootstrap_replicates": settings.bootstrap_replicates,
        "bootstrap_seed": per_protein_seed,
        "schema_version": DCA_SCHEMA_VERSION,
        "code_version": provenance.code_version,
    }
    signature = _canonical_digest(resume_inputs)
    record_path = _record_path(Path(output_path), protein_id)
    if resume and record_path.exists():
        prior = json.loads(record_path.read_text(encoding="utf-8"))
        if prior.get("resume_signature") == signature:
            _compact_records(Path(output_path))
            return prior

    if neff < settings.minimum_neff or length < settings.long_range_separation:
        score_matrix = np.zeros((length, length), dtype=np.float64)
    else:
        score_matrix = adapter.score(normalized.msa, run_name=protein_id)
    signal = summarize_dca_signal(
        score_matrix, neff, length, settings.long_range_separation
    )
    if signal.status == "ok" and settings.bootstrap_replicates >= 2:
        stability = bootstrap_rank_stability(
            normalized.msa,
            settings.bootstrap_replicates,
            per_protein_seed,
            scorer=lambda sample: adapter.score(sample, run_name=f"{protein_id}/bootstrap"),
            separation=settings.long_range_separation,
            top_count=length,
        )
        signal = replace(signal, bootstrap_top_l_jaccard=stability)

    baseline: dict[str, Any] = {
        "status": "structure_truth_unavailable",
        "long_range_precision_at_l": None,
        "correct_count": 0,
        "selected_count": 0,
        "eligible_count": 0,
        "structure_truth_sha256": resume_inputs["structure_truth_sha256"],
    }
    if truth_path is not None and signal.status == "ok":
        with np.load(truth_path, allow_pickle=False) as truth:
            metric = long_range_precision_at_l(
                score_matrix, truth["contacts"], truth["valid_mask"], length
            )
        baseline.update(
            status=metric.status,
            long_range_precision_at_l=metric.precision,
            correct_count=metric.correct_count,
            selected_count=metric.selected_count,
            eligible_count=metric.eligible_count,
        )
    elif signal.status != "ok":
        baseline["status"] = signal.status

    row = {
        "schema_version": DCA_SCHEMA_VERSION,
        "protein_id": protein_id,
        "length": length,
        "neff": float(neff),
        "normalized_msa_path": str(msa_path),
        "backend": provenance.backend,
        "backend_version": provenance.version,
        "parameters": asdict(settings),
        "execution_provenance": {
            "code_version": provenance.code_version,
            "backend_alignment_path": (
                str(Path(adapter.work_root) / protein_id / "normalized_msa.fasta")
                if signal.status == "ok" and hasattr(adapter, "work_root")
                else None
            ),
            "bootstrap_query_row": "fixed",
            "bootstrap_nonquery_rows": "sampled_with_replacement",
            "bootstrap_weighting": "backend sequence weights recomputed per replicate",
        },
        "evolutionary_signal": asdict(signal),
        "baseline_contact": baseline,
        "resume_inputs": resume_inputs,
        "resume_signature": signature,
    }
    _atomic_json(record_path, row)
    _compact_records(Path(output_path))
    return row
