"""Typed experiment configuration loaded from YAML."""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml


MINIMUM_FREE_GIB = 8.0


@dataclass(frozen=True)
class PathsConfig:
    data_root: Path
    results_root: Path
    manifests_root: Path


@dataclass(frozen=True)
class ThresholdsConfig:
    identity: float
    query_coverage: float
    e_value: float
    contact_distance_angstrom: float
    long_range_separation: int


@dataclass(frozen=True)
class RuntimeConfig:
    minimum_free_gib: float


@dataclass(frozen=True)
class DCAConfig:
    pseudocount: float
    minimum_neff: float
    bootstrap_replicates: int


@dataclass(frozen=True)
class MMseqsConfig:
    binary: Path
    batch_size: int
    threads: int
    reclaim_temp: bool


@dataclass(frozen=True)
class Esm2Config:
    model_cache: Path
    models: tuple[str, ...]
    position_batch_size: int
    minimum_position_batch_size: int
    ppl_oom_retry_limit: int
    seed: int


@dataclass(frozen=True)
class ExperimentConfig:
    paths: PathsConfig
    thresholds: ThresholdsConfig
    runtime: RuntimeConfig
    dca: DCAConfig
    mmseqs: MMseqsConfig
    esm2: Esm2Config


def _mapping(value: Any, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{field} must be a mapping")
    return value


def _number(section: Mapping[str, Any], field: str) -> float:
    value = section.get(field)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field} must be finite")
    return number


def _boolean(section: Mapping[str, Any], field: str) -> bool:
    value = section.get(field)
    if not isinstance(value, bool):
        raise ValueError(f"{field} must be a boolean")
    return value


def _integer(section: Mapping[str, Any], field: str) -> int:
    value = section.get(field)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an integer")
    return value


def _fraction(section: Mapping[str, Any], field: str, *, allow_zero: bool) -> float:
    value = _number(section, field)
    valid_lower_bound = value >= 0.0 if allow_zero else value > 0.0
    if not valid_lower_bound or value > 1.0:
        interval = "[0, 1]" if allow_zero else "(0, 1]"
        raise ValueError(f"{field} must be a fraction in {interval}")
    return value


def _positive(section: Mapping[str, Any], field: str) -> float:
    value = _number(section, field)
    if value <= 0:
        raise ValueError(f"{field} must be greater than zero")
    return value


def _positive_integer(section: Mapping[str, Any], field: str) -> int:
    value = _integer(section, field)
    if value <= 0:
        raise ValueError(f"{field} must be greater than zero")
    return value


def _resolve_path(config_directory: Path, value: Any, field: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be a non-empty path string")
    resolved = Path(value).expanduser()
    if not resolved.is_absolute():
        resolved = config_directory / resolved
    return resolved.resolve()


def load_config(path: Path) -> ExperimentConfig:
    """Load, validate, and resolve an experiment YAML configuration."""

    config_path = Path(path).expanduser().resolve()
    with config_path.open(encoding="utf-8") as handle:
        document = _mapping(yaml.safe_load(handle), "config")

    paths = _mapping(document.get("paths"), "paths")
    thresholds = _mapping(document.get("thresholds"), "thresholds")
    runtime = _mapping(document.get("runtime"), "runtime")
    dca = _mapping(document.get("dca"), "dca")
    mmseqs = _mapping(document.get("mmseqs", {
        "binary": "../.tools/mmseqs-18-8cc5c/mmseqs/bin/mmseqs",
        "batch_size": 128,
        "threads": 8,
        "reclaim_temp": True,
    }), "mmseqs")
    esm2 = _mapping(document.get("esm2", {
        "model_cache": "/home/nas/ESMFold_experiment/models",
        "models": ["esm2_t30_150M_UR50D", "esm2_t33_650M_UR50D"],
        "position_batch_size": 32,
        "minimum_position_batch_size": 1,
        "ppl_oom_retry_limit": 5,
        "seed": 17,
    }), "esm2")
    model_names = esm2.get("models")
    expected_models = ("esm2_t30_150M_UR50D", "esm2_t33_650M_UR50D")
    if not isinstance(model_names, list) or tuple(model_names) != expected_models:
        raise ValueError(f"esm2.models must equal {list(expected_models)}")
    minimum_position_batch_size = _positive_integer(esm2, "minimum_position_batch_size")
    position_batch_size = _positive_integer(esm2, "position_batch_size")
    if minimum_position_batch_size > position_batch_size:
        raise ValueError("minimum_position_batch_size cannot exceed position_batch_size")
    ppl_oom_retry_limit = _integer(esm2, "ppl_oom_retry_limit")
    if ppl_oom_retry_limit < 0:
        raise ValueError("ppl_oom_retry_limit must be non-negative")
    seed = _integer(esm2, "seed")
    if seed < 0:
        raise ValueError("seed must be non-negative")
    minimum_free_gib = _number(runtime, "minimum_free_gib")
    if minimum_free_gib < MINIMUM_FREE_GIB:
        raise ValueError(f"minimum_free_gib must be at least {MINIMUM_FREE_GIB:g} GiB")

    return ExperimentConfig(
        paths=PathsConfig(
            data_root=_resolve_path(config_path.parent, paths.get("data_root"), "data_root"),
            results_root=_resolve_path(config_path.parent, paths.get("results_root"), "results_root"),
            manifests_root=_resolve_path(config_path.parent, paths.get("manifests_root"), "manifests_root"),
        ),
        thresholds=ThresholdsConfig(
            identity=_fraction(thresholds, "identity", allow_zero=True),
            query_coverage=_fraction(thresholds, "query_coverage", allow_zero=False),
            e_value=_positive(thresholds, "e_value"),
            contact_distance_angstrom=_positive(thresholds, "contact_distance_angstrom"),
            long_range_separation=_positive_integer(thresholds, "long_range_separation"),
        ),
        runtime=RuntimeConfig(minimum_free_gib=minimum_free_gib),
        dca=DCAConfig(
            pseudocount=_fraction(dca, "pseudocount", allow_zero=True),
            minimum_neff=_positive(dca, "minimum_neff"),
            bootstrap_replicates=_positive_integer(dca, "bootstrap_replicates"),
        ),
        mmseqs=MMseqsConfig(
            binary=_resolve_path(config_path.parent, mmseqs.get("binary"), "binary"),
            batch_size=_positive_integer(mmseqs, "batch_size"),
            threads=_positive_integer(mmseqs, "threads"),
            reclaim_temp=_boolean(mmseqs, "reclaim_temp"),
        ),
        esm2=Esm2Config(
            model_cache=_resolve_path(config_path.parent, esm2.get("model_cache"), "model_cache"),
            models=expected_models,
            position_batch_size=position_batch_size,
            minimum_position_batch_size=minimum_position_batch_size,
            ppl_oom_retry_limit=ppl_oom_retry_limit,
            seed=seed,
        ),
    )
