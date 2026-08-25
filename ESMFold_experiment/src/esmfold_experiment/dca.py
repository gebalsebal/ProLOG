"""Direct-coupling evolutionary-signal metrics and structure-only baseline contact P@L."""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
import types
from dataclasses import asdict, dataclass, field, replace
from importlib.metadata import distributions, version as distribution_version
from itertools import combinations
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

from esmfold_experiment.contacts import long_range_precision_at_l
from esmfold_experiment.msa import normalize_a3m_to_query


DCA_SCHEMA_VERSION = 1
ATTESTATION_SCHEMA_VERSION = 3
PYDCA_UPSTREAM_COMMIT = "2ce39539c99d359c21b35cc4a40803abf4573747"
PYDCA_SOURCE_REPOSITORY = "https://github.com/KIT-MBS/pydca.git"
PYDCA_PACKAGE_SHA256 = "08001cc00c64de8c24244cfbdf0113b2b756d0945b9354f104fb3ad6c4793e28"
DCA_PYTHON_VERSION = "3.10.20"
DCA_RUNTIME_DEPENDENCIES = {
    "PyYAML": "6.0.2",
    "biopython": "1.81",
    "matplotlib": "3.8.4",
    "numba": "0.59.1",
    "numpy": "1.26.4",
    "pandas": "2.2.3",
    "requests": "2.32.3",
    "scipy": "1.11.4",
}
_VERIFIED_RUNTIME_TOKEN = object()
_VERIFIED_ADAPTER_TOKEN = object()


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
        if (
            not isinstance(self.bootstrap_replicates, (int, np.integer))
            or isinstance(self.bootstrap_replicates, (bool, np.bool_))
            or self.bootstrap_replicates < 2
        ):
            raise ValueError("bootstrap_replicates must be an integer at least 2")


@dataclass(frozen=True)
class VerifiedPydcaRuntime:
    backend: str
    version: str
    package_sha256: str
    module_root: Path
    class_file: Path
    class_file_sha256: str
    class_runtime_sha256: str
    attestation_path: Path
    attestation_sha256: str = ""
    _verification_token: object = field(default=None, repr=False, compare=False)


def deterministic_package_sha256(package_root: Path) -> str:
    """Hash Python source paths and contents without cache/build artifacts."""

    root = Path(package_root).resolve()
    if not root.is_dir():
        raise ValueError(f"pydca package root is not a directory: {root}")
    paths = sorted(path for path in root.rglob("*.py") if path.is_file())
    if not paths:
        raise ValueError(f"pydca package root contains no Python sources: {root}")
    digest = hashlib.sha256()
    for path in paths:
        relative = path.relative_to(root).as_posix().encode("utf-8")
        payload = path.read_bytes()
        digest.update(relative)
        digest.update(b"\0")
        digest.update(str(len(payload)).encode("ascii"))
        digest.update(b"\0")
        digest.update(payload)
        digest.update(b"\0")
    return digest.hexdigest()


def _git_identity(repository_root: Path) -> tuple[str, bool]:
    root = Path(repository_root)
    commit = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    status = subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "status",
            "--porcelain=v1",
            "--untracked-files=all",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return commit, not bool(status.strip())


def _runtime_dependency_versions() -> dict[str, str]:
    return {name: distribution_version(name) for name in DCA_RUNTIME_DEPENDENCIES}


def _installed_distribution_versions() -> dict[str, str]:
    installed = {
        str(distribution.metadata["Name"]): distribution.version
        for distribution in distributions()
        if distribution.metadata["Name"]
    }
    return dict(sorted(installed.items(), key=lambda item: item[0].lower()))


def verify_pydca_runtime(
    attestation_path: Path,
    *,
    module_root: Optional[Path] = None,
    class_file: Optional[Path] = None,
    python_version: Optional[str] = None,
    dependency_versions: Optional[Mapping[str, str]] = None,
    installed_distributions: Optional[Mapping[str, str]] = None,
    git_identity: Callable[[Path], tuple[str, bool]] = _git_identity,
) -> VerifiedPydcaRuntime:
    """Fail closed unless imported pydca exactly matches the clean attested source."""

    path = Path(attestation_path).resolve()
    payload = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(payload, dict)
        or payload.get("schema_version") != ATTESTATION_SCHEMA_VERSION
    ):
        raise ValueError("invalid pydca runtime attestation schema")
    backend = "pydca.meanfield_dca.meanfield_dca.MeanFieldDCA"
    required = {
        "backend",
        "source_commit",
        "source_repository",
        "source_repository_root",
        "source_package_sha256",
        "installed_module_root",
        "installed_package_sha256",
        "class_file_relative",
        "class_file_sha256",
        "class_runtime_sha256",
        "python_version",
        "dependencies",
        "installed_distributions",
        "installed_distributions_sha256",
        "python_implementation",
    }
    if not required.issubset(payload):
        raise ValueError("pydca runtime attestation is incomplete")
    if payload["backend"] != backend:
        raise ValueError("unexpected pydca backend identity")
    if payload["source_repository"] != PYDCA_SOURCE_REPOSITORY:
        raise ValueError("unexpected pydca source repository")
    if payload["source_commit"] != PYDCA_UPSTREAM_COMMIT:
        raise ValueError("unexpected pydca source commit")
    if payload["source_package_sha256"] != PYDCA_PACKAGE_SHA256:
        raise ValueError("unexpected attested pydca source package hash")
    if payload["installed_package_sha256"] != PYDCA_PACKAGE_SHA256:
        raise ValueError("unexpected attested installed pydca package hash")

    source_repository_root = Path(payload["source_repository_root"]).resolve()
    commit, clean = git_identity(source_repository_root)
    if commit != PYDCA_UPSTREAM_COMMIT or not clean:
        raise ValueError("pydca source checkout is dirty or at the wrong commit")
    source_hash = deterministic_package_sha256(source_repository_root / "pydca")
    if source_hash != PYDCA_PACKAGE_SHA256:
        raise ValueError("pydca source package hash mismatch")

    verifying_runtime_import = module_root is None and class_file is None
    if (module_root is None) != (class_file is None):
        raise ValueError("module_root and class_file must be supplied together")
    if verifying_runtime_import:
        import pydca
        from pydca.meanfield_dca.meanfield_dca import MeanFieldDCA

        module_root = Path(pydca.__file__).resolve().parent
        located_class = inspect.getsourcefile(MeanFieldDCA)
        if located_class is None:
            raise ValueError("cannot locate imported MeanFieldDCA source")
        class_file = Path(located_class)
    resolved_module_root = Path(module_root).resolve()
    if verifying_runtime_import:
        try:
            resolved_module_root.relative_to(Path(sys.prefix).resolve())
        except ValueError as error:
            raise ValueError("imported pydca module is outside the active environment") from error
    attested_module_root = Path(payload["installed_module_root"]).resolve()
    if resolved_module_root != attested_module_root:
        raise ValueError("imported pydca module root does not match attestation")
    installed_hash = deterministic_package_sha256(resolved_module_root)
    if installed_hash != PYDCA_PACKAGE_SHA256:
        raise ValueError("installed pydca package hash mismatch")
    resolved_class_file = Path(class_file).resolve()
    try:
        relative_class = resolved_class_file.relative_to(resolved_module_root).as_posix()
    except ValueError as error:
        raise ValueError("imported MeanFieldDCA class is outside pydca module root") from error
    if relative_class != payload["class_file_relative"]:
        raise ValueError("imported MeanFieldDCA class path does not match attestation")
    if _sha256(resolved_class_file) != payload["class_file_sha256"]:
        raise ValueError("imported MeanFieldDCA class hash does not match attestation")

    actual_python = python_version or platform.python_version()
    if actual_python != DCA_PYTHON_VERSION or payload["python_version"] != actual_python:
        raise ValueError("DCA runtime Python version does not match attestation")
    actual_dependencies = dict(dependency_versions or _runtime_dependency_versions())
    if actual_dependencies != DCA_RUNTIME_DEPENDENCIES:
        raise ValueError("DCA runtime dependency versions do not match required pins")
    if payload["dependencies"] != actual_dependencies:
        raise ValueError("DCA runtime dependencies do not match attestation")
    actual_distributions = dict(
        installed_distributions or _installed_distribution_versions()
    )
    if payload["installed_distributions"] != actual_distributions:
        raise ValueError("installed distribution identity does not match attestation")
    distribution_digest = _canonical_digest({"distributions": actual_distributions})
    if payload["installed_distributions_sha256"] != distribution_digest:
        raise ValueError("installed distribution digest does not match attestation")
    if payload["python_implementation"] != platform.python_implementation():
        raise ValueError("Python implementation does not match attestation")

    runtime = VerifiedPydcaRuntime(
        backend=backend,
        version=PYDCA_UPSTREAM_COMMIT,
        package_sha256=PYDCA_PACKAGE_SHA256,
        module_root=resolved_module_root,
        class_file=resolved_class_file,
        class_file_sha256=payload["class_file_sha256"],
        class_runtime_sha256=payload["class_runtime_sha256"],
        attestation_path=path,
        attestation_sha256=_sha256(path),
        _verification_token=_VERIFIED_RUNTIME_TOKEN,
    )
    if verifying_runtime_import:
        _verify_mean_field_dca_class(runtime, MeanFieldDCA)
    return runtime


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


def pydca_pairs_to_matrix(ranked_pairs: Any, length: int) -> np.ndarray:
    """Parse pydca's complete FN-APC pair list into a symmetric matrix."""

    if not isinstance(length, (int, np.integer)) or isinstance(length, (bool, np.bool_)):
        raise ValueError("length must be a positive integer")
    if length <= 0:
        raise ValueError("length must be a positive integer")
    scores = np.zeros((length, length), dtype=np.float64)
    seen = set()
    for pair, value in ranked_pairs:
        if len(pair) != 2:
            raise ValueError("pydca FN-APC result contains an invalid pair")
        left, right = (int(pair[0]), int(pair[1]))
        if not 0 <= left < right < length or (left, right) in seen:
            raise ValueError("pydca FN-APC result contains an invalid or duplicate pair")
        score = float(value)
        if not math.isfinite(score):
            raise ValueError("pydca FN-APC result contains a non-finite score")
        seen.add((left, right))
        scores[left, right] = scores[right, left] = score
    expected_pairs = length * (length - 1) // 2
    if len(seen) != expected_pairs:
        raise ValueError("pydca FN-APC result does not contain every residue pair")
    return scores


def safe_alignment_path(work_root: Path, run_name: str) -> Path:
    """Return a hash-derived alignment path contained below resolved work_root."""

    root = Path(work_root).resolve()
    digest = _run_key_digest(run_name)
    resolved = (root / digest[:2] / digest / "normalized_msa.fasta").resolve()
    try:
        resolved.relative_to(root)
    except ValueError as error:
        raise ValueError("hashed pydca work path escapes work_root") from error
    return resolved


def _verify_mean_field_dca_class(
    runtime: VerifiedPydcaRuntime, candidate_class: type
) -> type:
    expected_module = "pydca.meanfield_dca.meanfield_dca"
    if getattr(candidate_class, "__module__", None) != expected_module:
        raise ValueError("MeanFieldDCA module does not match verified backend")
    source = inspect.getsourcefile(candidate_class)
    if source is None:
        raise ValueError("MeanFieldDCA source path cannot be resolved")
    source_path = Path(source).resolve()
    if source_path != runtime.class_file.resolve():
        raise ValueError("MeanFieldDCA source path does not match attestation")
    if _sha256(source_path) != runtime.class_file_sha256:
        raise ValueError("MeanFieldDCA source hash does not match attestation")
    if mean_field_dca_class_fingerprint(candidate_class) != runtime.class_runtime_sha256:
        raise ValueError("MeanFieldDCA runtime code fingerprint does not match attestation")
    return candidate_class


def _canonical_code_constant(value: Any) -> dict[str, Any]:
    """Encode immutable code constants without runtime-specific representations."""

    if value is None:
        return {"type": "none"}
    if value is Ellipsis:
        return {"type": "ellipsis"}
    if value is NotImplemented:
        return {"type": "not_implemented"}
    if isinstance(value, bool):
        return {"type": "bool", "value": value}
    if isinstance(value, int):
        return {"type": "int", "value": str(value)}
    if isinstance(value, float):
        return {"type": "float", "value": value.hex()}
    if isinstance(value, complex):
        return {
            "type": "complex",
            "real": value.real.hex(),
            "imag": value.imag.hex(),
        }
    if isinstance(value, str):
        return {"type": "str", "value": value}
    if isinstance(value, bytes):
        return {"type": "bytes", "value": value.hex()}
    if isinstance(value, tuple):
        return {
            "type": "tuple",
            "items": [_canonical_code_constant(item) for item in value],
        }
    if isinstance(value, frozenset):
        items = [_canonical_code_constant(item) for item in value]
        items.sort(
            key=lambda item: json.dumps(item, sort_keys=True, separators=(",", ":"))
        )
        return {"type": "frozenset", "items": items}
    if isinstance(value, types.CodeType):
        return {"type": "code", "value": _canonical_code_object(value)}
    raise ValueError(
        f"unsupported immutable code constant type: {type(value).__module__}."
        f"{type(value).__qualname__}"
    )


def _canonical_code_object(code: types.CodeType) -> dict[str, Any]:
    """Return stable executable semantics, excluding path and line-table metadata."""

    return {
        "argcount": code.co_argcount,
        "posonlyargcount": getattr(code, "co_posonlyargcount", 0),
        "kwonlyargcount": code.co_kwonlyargcount,
        "nlocals": code.co_nlocals,
        "stacksize": code.co_stacksize,
        "flags": code.co_flags,
        "name": code.co_name,
        "bytecode": code.co_code.hex(),
        "constants": [_canonical_code_constant(value) for value in code.co_consts],
        "names": list(code.co_names),
        "varnames": list(code.co_varnames),
        "freevars": list(code.co_freevars),
        "cellvars": list(code.co_cellvars),
    }


def _canonical_function_member(
    member_name: str, role: str, function: Callable[..., Any]
) -> dict[str, Any]:
    kwdefaults = function.__kwdefaults__
    canonical_kwdefaults = (
        {
            key: _canonical_code_constant(value)
            for key, value in sorted(kwdefaults.items())
        }
        if kwdefaults is not None
        else None
    )
    return {
        "member_name": member_name,
        "role": role,
        "function_name": function.__name__,
        "code": _canonical_code_object(function.__code__),
        "defaults": (
            _canonical_code_constant(function.__defaults__)
            if function.__defaults__ is not None
            else None
        ),
        "kwdefaults": canonical_kwdefaults,
    }


def mean_field_dca_class_fingerprint(candidate_class: type) -> str:
    """Hash stable class source and canonical Python executable semantics."""

    try:
        source = inspect.getsource(candidate_class)
    except (OSError, TypeError) as error:
        raise ValueError("MeanFieldDCA runtime code fingerprint cannot be derived") from error
    members = []
    for name, value in sorted(candidate_class.__dict__.items()):
        if inspect.isfunction(value):
            members.append(_canonical_function_member(name, "function", value))
        elif isinstance(value, staticmethod):
            members.append(
                _canonical_function_member(name, "staticmethod", value.__func__)
            )
        elif isinstance(value, classmethod):
            members.append(
                _canonical_function_member(name, "classmethod", value.__func__)
            )
        elif isinstance(value, property):
            for role, function in (
                ("property.get", value.fget),
                ("property.set", value.fset),
                ("property.delete", value.fdel),
            ):
                if function is not None:
                    members.append(_canonical_function_member(name, role, function))
    payload = {
        "class_module": candidate_class.__module__,
        "class_name": candidate_class.__name__,
        "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
        "members": members,
    }
    return _canonical_digest(payload)


def _load_verified_mean_field_dca(runtime: VerifiedPydcaRuntime) -> type:
    from pydca.meanfield_dca.meanfield_dca import MeanFieldDCA

    return _verify_mean_field_dca_class(runtime, MeanFieldDCA)


class PydcaMfDcaAdapter:
    """Adapter for pydca mfDCA Frobenius coupling scores with APC."""

    __slots__ = (
        "_adapter_token",
        "_runtime",
        "work_root",
        "pseudocount",
        "sequence_identity",
    )

    def __init__(
        self,
        *,
        work_root: Path,
        attestation_path: Path,
        pseudocount: float = 0.5,
        sequence_identity: float = 0.8,
    ) -> None:
        if pseudocount != 0.5:
            raise ValueError("Task 7 requires pydca pseudocount exactly 0.5")
        runtime = verify_pydca_runtime(attestation_path)
        _load_verified_mean_field_dca(runtime)
        self._runtime = runtime
        self._adapter_token = _VERIFIED_ADAPTER_TOKEN
        self.work_root = Path(work_root).resolve()
        self.pseudocount = pseudocount
        self.sequence_identity = sequence_identity

    @property
    def runtime(self) -> VerifiedPydcaRuntime:
        return self._runtime

    @property
    def backend(self) -> str:
        return self._runtime.backend

    @property
    def version(self) -> str:
        return self._runtime.version

    @property
    def package_sha256(self) -> str:
        return self._runtime.package_sha256

    def revalidate_runtime(self) -> None:
        refreshed = verify_pydca_runtime(self._runtime.attestation_path)
        identity = lambda runtime: (
            runtime.backend,
            runtime.version,
            runtime.package_sha256,
            runtime.module_root,
            runtime.class_file,
            runtime.class_file_sha256,
            runtime.class_runtime_sha256,
            runtime.attestation_sha256,
        )
        if identity(refreshed) != identity(self._runtime):
            raise ValueError("pydca runtime identity changed after adapter construction")
        _load_verified_mean_field_dca(refreshed)

    def alignment_path(self, run_name: str) -> Path:
        return safe_alignment_path(self.work_root, run_name)

    def score(self, msa: np.ndarray, *, run_name: str) -> np.ndarray:
        matrix = np.asarray(msa).astype("U1", copy=False)
        alignment = self.alignment_path(run_name)
        _write_msa_fasta(matrix, alignment)
        mean_field_dca_class = _load_verified_mean_field_dca(self._runtime)
        model = mean_field_dca_class(
            str(alignment),
            "protein",
            pseudocount=self.pseudocount,
            seqid=self.sequence_identity,
        )
        return pydca_pairs_to_matrix(model.compute_sorted_FN_APC(), matrix.shape[1])


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run_key_digest(run_name: str) -> str:
    if not isinstance(run_name, str) or not run_name:
        raise ValueError("run_name must be a non-empty string")
    return hashlib.sha256(run_name.encode("utf-8")).hexdigest()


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


def compact_dca_records(
    output_path: Path, expected_protein_ids: Sequence[str]
) -> list[dict[str, Any]]:
    """Export exactly one complete current record for each ordered cohort ID."""

    ordered_ids = [str(protein_id) for protein_id in expected_protein_ids]
    if not ordered_ids or any(not protein_id for protein_id in ordered_ids):
        raise ValueError("expected_protein_ids must contain non-empty IDs")
    if len(set(ordered_ids)) != len(ordered_ids):
        raise ValueError("expected_protein_ids contains duplicates")
    output_path = Path(output_path)
    rows = []
    for protein_id in ordered_ids:
        path = _record_path(output_path, protein_id)
        if not path.exists():
            raise ValueError(f"missing DCA record for expected protein_id: {protein_id}")
        row = json.loads(path.read_text(encoding="utf-8"))
        if row.get("protein_id") != protein_id:
            raise ValueError("DCA record key/content mismatch")
        rows.append(row)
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
    manifest = {
        "schema_version": 1,
        "ordered_protein_ids": ordered_ids,
        "input_digest": _canonical_digest(
            {
                "records": [
                    [row["protein_id"], row["resume_signature"]] for row in rows
                ]
            }
        ),
    }
    _atomic_json(output_path.with_suffix(".manifest.json"), manifest)
    return rows


def _run_dca_record_core(
    *,
    protein_id: str,
    normalized_msa_path: Path,
    neff: float,
    structure_truth_path: Optional[Path],
    output_path: Path,
    score_function: Callable[..., np.ndarray],
    alignment_path_function: Callable[[str], Path],
    settings: DcaRunSettings,
    backend: str,
    backend_version: str,
    backend_package_sha256: str,
    backend_attestation_sha256: str,
    code_version: str,
    resume: bool,
    compact: bool = True,
) -> dict[str, Any]:
    """Shared record mechanics after the backend provenance boundary."""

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
        "backend": backend,
        "backend_version": backend_version,
        "backend_package_sha256": backend_package_sha256,
        "backend_attestation_sha256": backend_attestation_sha256,
        "pseudocount": settings.pseudocount,
        "sequence_identity": settings.sequence_identity,
        "long_range_separation": settings.long_range_separation,
        "minimum_neff": settings.minimum_neff,
        "bootstrap_replicates": settings.bootstrap_replicates,
        "bootstrap_seed": per_protein_seed,
        "schema_version": DCA_SCHEMA_VERSION,
        "code_version": code_version,
    }
    signature = _canonical_digest(resume_inputs)
    record_path = _record_path(Path(output_path), protein_id)
    if resume and record_path.exists():
        prior = json.loads(record_path.read_text(encoding="utf-8"))
        if prior.get("resume_signature") == signature:
            if compact:
                compact_dca_records(Path(output_path), [protein_id])
            return prior

    if neff < settings.minimum_neff or length < settings.long_range_separation:
        score_matrix = np.zeros((length, length), dtype=np.float64)
    else:
        score_matrix = score_function(normalized.msa, run_name=protein_id)
    signal = summarize_dca_signal(
        score_matrix, neff, length, settings.long_range_separation
    )
    if signal.status == "ok":
        stability = bootstrap_rank_stability(
            normalized.msa,
            settings.bootstrap_replicates,
            per_protein_seed,
            scorer=lambda sample: score_function(
                sample, run_name=f"{protein_id}/bootstrap"
            ),
            separation=settings.long_range_separation,
            top_count=length,
        )
        signal = replace(signal, bootstrap_top_l_jaccard=stability)
        if not math.isfinite(stability):
            raise ValueError("bootstrap top-L rank stability must be finite")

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
        "backend": backend,
        "backend_version": backend_version,
        "parameters": asdict(settings),
        "execution_provenance": {
            "code_version": code_version,
            "backend_alignment_path": (
                str(alignment_path_function(protein_id))
                if signal.status == "ok"
                else None
            ),
            "backend_alignment_key_sha256": (
                _run_key_digest(protein_id) if signal.status == "ok" else None
            ),
            "protein_id_to_backend_path": (
                {
                    "protein_id": protein_id,
                    "safe_key_sha256": _run_key_digest(protein_id),
                    "alignment_path": str(alignment_path_function(protein_id)),
                }
                if signal.status == "ok"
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
    if compact:
        compact_dca_records(Path(output_path), [protein_id])
    return row


def run_dca_record(
    *,
    protein_id: str,
    normalized_msa_path: Path,
    neff: float,
    structure_truth_path: Optional[Path],
    output_path: Path,
    adapter: PydcaMfDcaAdapter,
    settings: DcaRunSettings,
    code_version: str,
    resume: bool,
    compact: bool = True,
) -> dict[str, Any]:
    """Run one record only through the exact sealed and revalidated pydca adapter."""

    if (
        type(adapter) is not PydcaMfDcaAdapter
        or getattr(adapter, "_adapter_token", None) is not _VERIFIED_ADAPTER_TOKEN
        or adapter.runtime._verification_token is not _VERIFIED_RUNTIME_TOKEN
    ):
        raise TypeError("run_dca_record requires the exact verified PydcaMfDcaAdapter")
    adapter.revalidate_runtime()
    if (
        settings.pseudocount != adapter.pseudocount
        or settings.sequence_identity != adapter.sequence_identity
    ):
        raise ValueError("runner settings do not match verified adapter parameters")
    return _run_dca_record_core(
        protein_id=protein_id,
        normalized_msa_path=normalized_msa_path,
        neff=neff,
        structure_truth_path=structure_truth_path,
        output_path=output_path,
        score_function=adapter.score,
        alignment_path_function=adapter.alignment_path,
        settings=settings,
        backend=adapter.backend,
        backend_version=adapter.version,
        backend_package_sha256=adapter.package_sha256,
        backend_attestation_sha256=adapter.runtime.attestation_sha256,
        code_version=code_version,
        resume=resume,
        compact=compact,
    )


def _run_dca_record_for_test(
    *,
    protein_id: str,
    normalized_msa_path: Path,
    neff: float,
    structure_truth_path: Optional[Path],
    output_path: Path,
    score_function: Callable[..., np.ndarray],
    alignment_path_function: Callable[[str], Path],
    settings: DcaRunSettings,
    code_version: str,
    resume: bool,
    compact: bool = True,
) -> dict[str, Any]:
    """Test-only score seam that is structurally unable to claim pydca identity."""

    test_identity = hashlib.sha256(b"test-only-dca-score-function").hexdigest()
    return _run_dca_record_core(
        protein_id=protein_id,
        normalized_msa_path=normalized_msa_path,
        neff=neff,
        structure_truth_path=structure_truth_path,
        output_path=output_path,
        score_function=score_function,
        alignment_path_function=alignment_path_function,
        settings=settings,
        backend="test-only.dca.ScoreFunction",
        backend_version="test-only-v1",
        backend_package_sha256=test_identity,
        backend_attestation_sha256=test_identity,
        code_version=code_version,
        resume=resume,
        compact=compact,
    )
