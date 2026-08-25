"""Resumable ESM-2 contact and masked pseudo-perplexity inference."""

from __future__ import annotations

import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
import random
import tempfile
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional

import numpy as np
import pandas as pd

from esmfold_experiment.contacts import long_range_precision_at_l
from esmfold_experiment.perplexity import masked_pseudo_perplexity


ESM2_SCHEMA_VERSION = "esm2-results-v2"
MODEL_NAMES = (
    "esm2_t30_150M_UR50D",
    "esm2_t33_650M_UR50D",
)
MODEL_URL_ROOT = "https://dl.fbaipublicfiles.com/fair-esm/models"
CONTACT_URL_ROOT = "https://dl.fbaipublicfiles.com/fair-esm/regression"
# Both released checkpoint configs record max_positions=tokens_per_sample=1024.
_RELEASED_MODEL_TOKEN_LIMITS = {name: 1024 for name in MODEL_NAMES}


@dataclass(frozen=True)
class LoadedEsm2:
    model: Any
    alphabet: Any
    device: str


@dataclass(frozen=True)
class Esm2RunSettings:
    position_batch_size: int
    minimum_position_batch_size: int
    ppl_oom_retry_limit: int
    contact_distance_angstrom: float
    long_range_separation: int
    seed: int

    def __post_init__(self) -> None:
        for field in ("position_batch_size", "minimum_position_batch_size"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{field} must be a positive integer")
        if self.minimum_position_batch_size > self.position_batch_size:
            raise ValueError(
                "minimum_position_batch_size cannot exceed position_batch_size"
            )
        if (
            isinstance(self.ppl_oom_retry_limit, bool)
            or not isinstance(self.ppl_oom_retry_limit, int)
            or self.ppl_oom_retry_limit < 0
        ):
            raise ValueError("ppl_oom_retry_limit must be a non-negative integer")
        if (
            not isinstance(self.contact_distance_angstrom, (int, float))
            or isinstance(self.contact_distance_angstrom, bool)
            or not math.isfinite(self.contact_distance_angstrom)
            or self.contact_distance_angstrom <= 0
        ):
            raise ValueError("contact_distance_angstrom must be finite and positive")
        if self.long_range_separation != 24:
            raise ValueError(
                "long_range_separation must be 24 for long_range_precision_at_l"
            )
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")


@dataclass(frozen=True)
class Esm2Provenance:
    fair_esm_version: str
    torch_version: str
    cuda_version: str
    checkpoint_url: str
    checkpoint_sha256: str
    contact_head_sha256: str
    code_version: str
    contact_head_url: str = ""

    def __post_init__(self) -> None:
        for field in ("checkpoint_sha256", "contact_head_sha256"):
            value = getattr(self, field)
            if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
                raise ValueError(f"{field} must be a lowercase SHA-256 digest")


def resolve_model_name(name: str) -> str:
    """Resolve CLI shorthand while keeping machine-readable model names exact."""

    if name == "700M-class":
        raise ValueError(
            "700M-class is a report alias only; use esm2_t33_650M_UR50D or 650M"
        )
    aliases = {"150M": MODEL_NAMES[0], "650M": MODEL_NAMES[1]}
    resolved = aliases.get(name, name)
    if resolved not in MODEL_NAMES:
        raise ValueError(f"unsupported ESM-2 model: {name}")
    return resolved


def model_token_limit(model_name: str) -> int:
    """Return the released checkpoint training/inference token limit."""

    return _RELEASED_MODEL_TOKEN_LIMITS[resolve_model_name(model_name)]


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_digest(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _maximum_positions(model: Any) -> int:
    value = getattr(model, "max_positions", None)
    value = value() if callable(value) else value
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value <= 0:
        raise ValueError("ESM model must expose a positive max_positions token limit")
    return int(value)


def _to_numpy(value: Any) -> np.ndarray:
    detached = value.detach() if hasattr(value, "detach") else value
    on_cpu = detached.cpu() if hasattr(detached, "cpu") else detached
    return np.asarray(on_cpu.numpy() if hasattr(on_cpu, "numpy") else on_cpu)


def _move_tokens(tokens: Any, device: str) -> Any:
    return tokens.to(device) if hasattr(tokens, "to") else tokens


def _inference_mode() -> Any:
    try:
        import torch
    except ImportError:
        return nullcontext()
    return torch.inference_mode()


def default_is_cuda_oom(error: BaseException) -> bool:
    """Recognize only CUDA allocator OOMs, leaving other runtime errors visible."""

    try:
        import torch
    except ImportError:
        torch = None  # type: ignore[assignment]
    if torch is not None and isinstance(error, torch.cuda.OutOfMemoryError):
        return True
    return isinstance(error, RuntimeError) and "CUDA out of memory" in str(error)


def default_clear_cuda_cache() -> None:
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def configure_determinism(seed: int) -> None:
    """Apply deterministic inference settings before loading or running a model."""

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _atomic_write_json(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            json.dump(record, handle, sort_keys=True, separators=(",", ":"))
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
        _fsync_directory(path.parent)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _atomic_write_jsonl(path: Path, records: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            for record in records:
                json.dump(record, handle, sort_keys=True, separators=(",", ":"))
                handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
        _fsync_directory(path.parent)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _record_digest(protein_id: str, model_name: str) -> str:
    key = {"model_name": model_name, "protein_id": protein_id}
    return _canonical_digest(key)


class Esm2RecordStore:
    """Atomic authoritative records keyed by protein and exact model name."""

    def __init__(self, output_path: Path):
        self.output_path = Path(output_path)
        self.records_directory = self.output_path.with_name(
            f"{self.output_path.name}.records"
        )
        if self.records_directory.exists() and not self.records_directory.is_dir():
            raise ValueError(
                f"ESM-2 record store path is not a directory: {self.records_directory}"
            )
        if self.output_path.exists() and not self.records_directory.exists():
            raise ValueError(
                "legacy ESM-2 JSONL exists without its authoritative record store; "
                "abort and quarantine or explicitly migrate the legacy export"
            )
        created = not self.records_directory.exists()
        self.records_directory.mkdir(parents=True, exist_ok=True)
        if created:
            _fsync_directory(self.records_directory.parent)
        self._export_lock_path = self.records_directory / ".export.lock"

    @staticmethod
    def _key_from_row(row: Mapping[str, Any]) -> tuple[str, str]:
        if not isinstance(row, Mapping):
            raise ValueError("corrupt ESM-2 record: JSON value must be an object")
        protein_id = row.get("protein_id")
        model_name = row.get("model_name")
        if not isinstance(protein_id, str) or not protein_id:
            raise ValueError("corrupt ESM-2 record: protein_id must be non-empty")
        if model_name not in MODEL_NAMES:
            raise ValueError("corrupt ESM-2 record: model_name is not an exact checkpoint name")
        signature = row.get("resume_signature")
        if not isinstance(signature, str) or not signature:
            raise ValueError("corrupt ESM-2 record: resume_signature is missing")
        if row.get("schema_version") != ESM2_SCHEMA_VERSION:
            raise ValueError("corrupt ESM-2 record: schema_version mismatch")
        if "model_report_alias" in row or "report_alias" in row:
            raise ValueError("corrupt ESM-2 record: report aliases are not machine-readable")
        return protein_id, model_name

    def record_path(self, protein_id: str, model_name: str) -> Path:
        if not isinstance(protein_id, str) or not protein_id:
            raise ValueError("protein_id must be a non-empty string")
        if model_name not in MODEL_NAMES:
            raise ValueError("model_name must be an exact released checkpoint name")
        return self.records_directory / f"{_record_digest(protein_id, model_name)}.json"

    def _read_path(self, path: Path) -> dict[str, Any]:
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            raise ValueError(f"corrupt ESM-2 record: {path}") from error
        if not isinstance(value, dict):
            raise ValueError(f"corrupt ESM-2 record: {path} is not a JSON object")
        protein_id, model_name = self._key_from_row(value)
        expected = self.record_path(protein_id, model_name)
        if path != expected:
            raise ValueError(
                f"ESM-2 record filename/key mismatch: {path.name} != {expected.name}"
            )
        return value

    def read(self, protein_id: str, model_name: str) -> Optional[dict[str, Any]]:
        path = self.record_path(protein_id, model_name)
        if not path.exists():
            return None
        row = self._read_path(path)
        if (row["protein_id"], row["model_name"]) != (protein_id, model_name):
            raise ValueError("ESM-2 record key/content mismatch")
        return row

    def read_all(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        for path in sorted(self.records_directory.glob("*.json")):
            row = self._read_path(path)
            key = (row["protein_id"], row["model_name"])
            if key in seen:
                raise ValueError(f"duplicate ESM-2 record key: {key}")
            seen.add(key)
            rows.append(row)
        rows.sort(key=lambda row: (row["protein_id"], row["model_name"]))
        return rows

    def write(self, row: Mapping[str, Any]) -> None:
        protein_id, model_name = self._key_from_row(row)
        path = self.record_path(protein_id, model_name)
        pair_lock = path.with_suffix(".lock")
        with self._export_lock_path.open("a+b") as export_lock:
            fcntl.flock(export_lock.fileno(), fcntl.LOCK_SH)
            try:
                with pair_lock.open("a+b") as key_lock:
                    fcntl.flock(key_lock.fileno(), fcntl.LOCK_EX)
                    try:
                        _atomic_write_json(path, row)
                    finally:
                        fcntl.flock(key_lock.fileno(), fcntl.LOCK_UN)
            finally:
                fcntl.flock(export_lock.fileno(), fcntl.LOCK_UN)


def compact_esm2_records(output_path: Path) -> list[dict[str, Any]]:
    """Atomically export all authoritative pair records in deterministic order."""

    store = Esm2RecordStore(output_path)
    with store._export_lock_path.open("a+b") as export_lock:
        fcntl.flock(export_lock.fileno(), fcntl.LOCK_EX)
        try:
            rows = store.read_all()
            _atomic_write_jsonl(store.output_path, rows)
        finally:
            fcntl.flock(export_lock.fileno(), fcntl.LOCK_UN)
    return rows


def _structure_index(structures: pd.DataFrame) -> dict[str, Mapping[str, Any]]:
    required = {"protein_id", "status", "artifact_path"}
    if not required.issubset(structures.columns):
        raise ValueError(f"structures must contain columns: {sorted(required)}")
    if structures["protein_id"].astype(str).duplicated().any():
        raise ValueError("structures must contain one row per protein_id")
    return {
        str(row.protein_id): row._asdict()
        for row in structures.itertuples(index=False)
    }


def _base_row(
    *,
    protein_id: str,
    model_name: str,
    sequence: str,
    token_count: int,
    structure_digest: str,
    settings: Esm2RunSettings,
    provenance: Esm2Provenance,
    maximum_positions: int,
) -> dict[str, Any]:
    resume_inputs = {
        "model_name": model_name,
        "fair_esm_version": provenance.fair_esm_version,
        "torch_version": provenance.torch_version,
        "cuda_version": provenance.cuda_version,
        "checkpoint_url": provenance.checkpoint_url,
        "contact_head_url": provenance.contact_head_url,
        "sequence_sha256": hashlib.sha256(sequence.encode()).hexdigest(),
        "structure_truth_sha256": structure_digest,
        "checkpoint_sha256": provenance.checkpoint_sha256,
        "contact_head_sha256": provenance.contact_head_sha256,
        "contact_distance_angstrom": float(settings.contact_distance_angstrom),
        "long_range_separation": settings.long_range_separation,
        "position_batch_size": settings.position_batch_size,
        "minimum_position_batch_size": settings.minimum_position_batch_size,
        "ppl_oom_retry_limit": settings.ppl_oom_retry_limit,
        "seed": settings.seed,
        "schema_version": ESM2_SCHEMA_VERSION,
        "code_version": provenance.code_version,
        "maximum_token_count": maximum_positions,
    }
    return {
        "protein_id": protein_id,
        "model_name": model_name,
        "length": len(sequence),
        "token_count": token_count,
        "pseudo_perplexity": None,
        "total_nll": None,
        "scored_positions": 0,
        "long_range_precision_at_l": None,
        "contact_correct_count": 0,
        "contact_selected_count": 0,
        "contact_eligible_count": 0,
        "effective_position_batch_size": settings.position_batch_size,
        "runtime_seconds": 0.0,
        "status": "failed",
        "reason": "",
        "ppl_status": "not_run",
        "contact_status": "not_run",
        "sequence_sha256": resume_inputs["sequence_sha256"],
        "structure_truth_sha256": structure_digest,
        "fair_esm_version": provenance.fair_esm_version,
        "torch_version": provenance.torch_version,
        "cuda_version": provenance.cuda_version,
        "checkpoint_url": provenance.checkpoint_url,
        "checkpoint_sha256": provenance.checkpoint_sha256,
        "contact_head_url": provenance.contact_head_url,
        "contact_head_sha256": provenance.contact_head_sha256,
        "code_version": provenance.code_version,
        "schema_version": ESM2_SCHEMA_VERSION,
        "resume_inputs": resume_inputs,
        "resume_signature": _canonical_digest(resume_inputs),
    }


def _contact_scores(model: Any, tokens: Any, expected_length: int) -> np.ndarray:
    with _inference_mode():
        scores = _to_numpy(model.predict_contacts(tokens))
    if scores.ndim == 3 and scores.shape[0] == 1:
        scores = scores[0]
    if scores.shape != (expected_length, expected_length):
        raise ValueError(
            "contact head output must have shape (1, L, L) or (L, L)"
        )
    if not np.issubdtype(scores.dtype, np.number) or not np.isfinite(scores).all():
        raise ValueError("contact head output must be finite and numeric")
    if np.any(scores < 0) or np.any(scores > 1):
        raise ValueError("contact head probabilities must lie in [0, 1]")
    return scores


def _ppl_with_backoff(
    model: Any,
    tokens: Any,
    mask_idx: int,
    settings: Esm2RunSettings,
    clear_cuda_cache: Callable[[], None],
    is_cuda_oom: Callable[[BaseException], bool],
) -> tuple[Any, int, int]:
    batch_size = settings.position_batch_size
    retries = 0
    while True:
        try:
            with _inference_mode():
                metric = masked_pseudo_perplexity(
                    model,
                    tokens,
                    mask_idx=mask_idx,
                    position_batch_size=batch_size,
                )
            return metric, batch_size, retries
        except RuntimeError as error:
            if not is_cuda_oom(error):
                raise
            clear_cuda_cache()
            if retries >= settings.ppl_oom_retry_limit or batch_size <= settings.minimum_position_batch_size:
                setattr(error, "esm2_effective_position_batch_size", batch_size)
                setattr(error, "esm2_oom_retries", retries)
                raise
            batch_size = max(settings.minimum_position_batch_size, batch_size // 2)
            retries += 1


def run_esm2_records(
    *,
    proteins: pd.DataFrame,
    structures: pd.DataFrame,
    model_name: str,
    loaded: LoadedEsm2,
    output_path: Path,
    settings: Esm2RunSettings,
    provenance: Esm2Provenance,
    resume: bool,
    compact: bool = True,
    clear_cuda_cache: Callable[[], None] = default_clear_cuda_cache,
    is_cuda_oom: Callable[[BaseException], bool] = default_is_cuda_oom,
) -> list[dict[str, Any]]:
    """Run and atomically checkpoint one current row per protein/model pair."""

    model_name = resolve_model_name(model_name)
    required = {"protein_id", "sequence"}
    if not required.issubset(proteins.columns):
        raise ValueError(f"proteins must contain columns: {sorted(required)}")
    if proteins["protein_id"].astype(str).duplicated().any():
        raise ValueError("proteins must contain one row per protein_id")
    structure_rows = _structure_index(structures)
    output_path = Path(output_path)
    store = Esm2RecordStore(output_path)
    configure_determinism(settings.seed)
    loaded.model.eval()
    converter = loaded.alphabet.get_batch_converter()
    maximum_positions = _maximum_positions(loaded.model)
    completed: list[dict[str, Any]] = []

    for protein in proteins.itertuples(index=False):
        started = time.perf_counter()
        protein_id = str(protein.protein_id)
        sequence = str(protein.sequence)
        structure = structure_rows.get(protein_id)
        artifact_path = Path(str(structure.get("artifact_path", ""))) if structure else None
        structure_ok = bool(
            structure
            and structure.get("status") == "ok"
            and artifact_path is not None
            and artifact_path.is_file()
        )
        structure_digest = _sha256_path(artifact_path) if structure_ok and artifact_path else ""
        _, _, tokens = converter([(protein_id, sequence)])
        tokens = _move_tokens(tokens, loaded.device)
        token_count = int(tokens.shape[1])
        row = _base_row(
            protein_id=protein_id,
            model_name=model_name,
            sequence=sequence,
            token_count=token_count,
            structure_digest=structure_digest,
            settings=settings,
            provenance=provenance,
            maximum_positions=maximum_positions,
        )
        prior = store.read(protein_id, model_name)
        if resume and prior and prior.get("resume_signature") == row["resume_signature"]:
            completed.append(prior)
            continue

        if not structure_ok:
            row["status"] = "missing_structure_truth"
            row["reason"] = "structure truth artifact is unavailable or not status=ok"
        elif token_count > maximum_positions:
            row["status"] = "unsupported_length"
            row["reason"] = (
                f"token count {token_count} exceeds model maximum token count "
                f"{maximum_positions}; truncation/windowing is disabled"
            )
        else:
            assert artifact_path is not None
            with np.load(artifact_path, allow_pickle=False) as truth:
                if not {"contacts", "valid_mask"}.issubset(truth.files):
                    raise ValueError("structure truth artifact lacks contacts or valid_mask")
                contacts = np.asarray(truth["contacts"])
                valid = np.asarray(truth["valid_mask"])
            try:
                scores = _contact_scores(loaded.model, tokens, len(sequence))
            except RuntimeError as error:
                if not is_cuda_oom(error):
                    raise
                clear_cuda_cache()
                row["contact_status"] = "oom"
                row["status"] = "contact_oom"
                row["reason"] = str(error)
            else:
                contact = long_range_precision_at_l(
                    scores, contacts, valid, length=len(sequence)
                )
                row.update(
                    {
                        "long_range_precision_at_l": contact.precision,
                        "contact_correct_count": contact.correct_count,
                        "contact_selected_count": contact.selected_count,
                        "contact_eligible_count": contact.eligible_count,
                        "contact_status": contact.status,
                    }
                )
                try:
                    ppl, effective_batch, _ = _ppl_with_backoff(
                        loaded.model,
                        tokens,
                        int(loaded.alphabet.mask_idx),
                        settings,
                        clear_cuda_cache,
                        is_cuda_oom,
                    )
                except RuntimeError as error:
                    if not is_cuda_oom(error):
                        raise
                    retries = int(getattr(error, "esm2_oom_retries", 0))
                    row["effective_position_batch_size"] = int(
                        getattr(error, "esm2_effective_position_batch_size", settings.position_batch_size)
                    )
                    row["ppl_status"] = "oom"
                    row["status"] = "ppl_oom"
                    row["reason"] = f"CUDA out of memory after {retries} retries: {error}"
                else:
                    row.update(
                        {
                            "pseudo_perplexity": ppl.pseudo_perplexity,
                            "total_nll": ppl.total_nll,
                            "scored_positions": ppl.scored_positions,
                            "ppl_status": ppl.status,
                            "effective_position_batch_size": effective_batch,
                            "status": "ok",
                            "reason": "",
                        }
                    )
        row["runtime_seconds"] = time.perf_counter() - started
        store.write(row)
        completed.append(row)
    if compact:
        compact_esm2_records(output_path)
    return completed


def load_released_esm2(model_name: str, *, device: str, cache_root: Path) -> LoadedEsm2:
    """Load a fair-esm checkpoint plus its released contact regression head."""

    model_name = resolve_model_name(model_name)
    cache_root = Path(cache_root).expanduser().resolve()
    cache_root.mkdir(parents=True, exist_ok=True)
    os.environ["TORCH_HOME"] = str(cache_root)
    import esm

    loader = getattr(esm.pretrained, model_name)
    model, alphabet = loader()
    if not hasattr(model, "alphabet"):
        model.alphabet = alphabet
    model.max_positions = model_token_limit(model_name)
    model.eval()
    model.to(device)
    return LoadedEsm2(model=model, alphabet=alphabet, device=device)


def loaded_provenance(model_name: str, cache_root: Path) -> Esm2Provenance:
    """Build exact software/checkpoint provenance from loaded fair-esm cache files."""

    model_name = resolve_model_name(model_name)
    import torch

    checkpoint_dir = Path(cache_root).expanduser().resolve() / "hub" / "checkpoints"
    checkpoint = checkpoint_dir / f"{model_name}.pt"
    contact_head = checkpoint_dir / f"{model_name}-contact-regression.pt"
    if not checkpoint.is_file() or not contact_head.is_file():
        raise FileNotFoundError("fair-esm checkpoint or contact regression cache file is missing")
    code_digest = hashlib.sha256()
    for source_name in ("esm2.py", "contacts.py", "perplexity.py"):
        source_path = Path(__file__).resolve().with_name(source_name)
        code_digest.update(source_name.encode())
        code_digest.update(source_path.read_bytes())
    return Esm2Provenance(
        fair_esm_version=importlib.metadata.version("fair-esm"),
        torch_version=torch.__version__,
        cuda_version=str(torch.version.cuda or ""),
        checkpoint_url=f"{MODEL_URL_ROOT}/{model_name}.pt",
        checkpoint_sha256=_sha256_path(checkpoint),
        contact_head_url=f"{CONTACT_URL_ROOT}/{model_name}-contact-regression.pt",
        contact_head_sha256=_sha256_path(contact_head),
        code_version=code_digest.hexdigest(),
    )
