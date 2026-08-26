"""Ordered, resumable orchestration for the ESMFold experiment stages."""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import pandas as pd
import yaml

from esmfold_experiment.config import load_config
from esmfold_experiment.io import atomic_write_json


ESM_TERMINAL_STATUSES = {
    "ok", "missing_structure_truth", "unsupported_length", "contact_oom", "ppl_oom",
}
DCA_TERMINAL_STATUSES = {
    "ok", "dca_insufficient_depth", "no_valid_long_range_pairs",
}


STAGE_NAMES = (
    "preflight",
    "download-trrosetta",
    "download-uniref",
    "prepare",
    "mmseqs-uniref50",
    "mmseqs-uniref90",
    "esm2-150m",
    "esm2-650m",
    "dca",
    "analyze",
)

STAGE_DEPENDENCIES = {
    "preflight": (),
    "download-trrosetta": (),
    "download-uniref": (),
    "prepare": ("download-trrosetta",),
    "mmseqs-uniref50": ("prepare", "download-uniref"),
    "mmseqs-uniref90": ("prepare", "download-uniref", "mmseqs-uniref50"),
    "esm2-150m": ("prepare",),
    "esm2-650m": ("prepare", "esm2-150m"),
    "dca": ("prepare",),
    "analyze": ("prepare", "mmseqs-uniref90", "esm2-650m", "dca"),
}


@dataclass(frozen=True)
class Stage:
    name: str
    order: int
    argv: tuple[str, ...]
    outputs: tuple[Path, ...]
    forwards_resume: bool = False
    model_name: Optional[str] = None
    record_store: Optional[Path] = None
    dependencies: tuple[str, ...] = ()

    @property
    def interpreter(self) -> str:
        return self.argv[0]


CommandRunner = Callable[[Sequence[str]], subprocess.CompletedProcess[Any]]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _default_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _argv(python: Path, script: Path, *arguments: object) -> tuple[str, ...]:
    return (str(python), str(script.resolve()), *(str(value) for value in arguments))


def build_stages(
    config_path: Path,
    *,
    project_root: Optional[Path] = None,
    resume: bool = False,
    from_stage: Optional[str] = None,
    to_stage: Optional[str] = None,
) -> tuple[Stage, ...]:
    """Build the canonical stage graph with fully resolved argv vectors."""

    root = Path(project_root or _default_project_root()).resolve()
    config_file = Path(config_path).expanduser().resolve()
    config = load_config(config_file)
    document = yaml.safe_load(config_file.read_text(encoding="utf-8")) or {}
    fixture = document.get("fixture", {})
    fixture_enabled = isinstance(fixture, Mapping) and fixture.get("enabled") is True
    fixture_args: dict[str, tuple[str, ...]] = {name: () for name in STAGE_NAMES}
    if fixture_enabled:
        source_root = str(Path(str(fixture["trrosetta_source_root"])).resolve())
        uniref = Path(str(fixture["uniref_archive"])).resolve()
        payload = uniref.read_bytes()
        fixture_args.update({
            "preflight": ("--fixture-mode",),
            "download-trrosetta": ("--fixture-mode", "--trrosetta-source-root", source_root),
            "download-uniref": (
                "--source-url", uniref.as_uri(), "--expected-bytes", str(len(payload)),
                "--checksum-algorithm", "sha256", "--checksum", hashlib.sha256(payload).hexdigest(),
            ),
            "prepare": ("--fixture-mode", "--expected-count", str(int(fixture.get("expected_count", 3)))),
            "esm2-150m": ("--device", "cpu", "--fixture-mode", "--backend", "deterministic-fixture"),
            "esm2-650m": ("--device", "cpu", "--fixture-mode", "--backend", "deterministic-fixture"),
            "dca": ("--fixture-mode", "--backend", "deterministic-fixture"),
        })
    normal = root / ".venv" / "bin" / "python"
    esm = root / ".venv-esm2" / "bin" / "python"
    dca = root / ".venv-dca" / "bin" / "python"
    scripts = root / "scripts"
    data = config.paths.data_root
    work = data / "work"
    tables = work / "trrosetta" / "tables"
    generated = config.paths.results_root / "generated"
    final = config.paths.results_root / "final"
    esm_output = generated / "esm2_metrics.jsonl"
    dca_output = generated / "dca_metrics.jsonl"
    combined_mmseqs = final / "mmseqs_similarity.tsv"

    def resume_args(enabled: bool) -> tuple[str, ...]:
        return ("--resume",) if resume and enabled else ()

    definitions = (
        (
            "preflight",
            (
                str(normal), "-m", "esmfold_experiment.pipeline", "preflight",
                "--config", str(config_file),
                *fixture_args["preflight"],
                *(("--from-stage", from_stage) if from_stage else ()),
                *(("--to-stage", to_stage) if to_stage else ()),
            ),
            (config.paths.manifests_root / "preflight.json",),
            False,
        ),
        (
            "download-trrosetta",
            _argv(normal, scripts / "download_data.py", "--config", config_file, "--dataset", "trrosetta", *fixture_args["download-trrosetta"]),
            tuple(data / "raw" / "trrosetta" / name for name in ("15051.tar.bz2", "pdb.tar.bz2", "npz.tar.bz2")),
            False,
        ),
        (
            "download-uniref",
            _argv(normal, scripts / "download_data.py", "--config", config_file, "--dataset", "uniref", *fixture_args["download-uniref"]),
            (data / "raw" / "uniref" / "uniref50.fasta.gz", data / "raw" / "uniref" / "uniref90.fasta.gz"),
            False,
        ),
        (
            "prepare",
            _argv(normal, scripts / "prepare_trrosetta.py", "--config", config_file, *fixture_args["prepare"]),
            tuple(tables / name for name in ("proteins.tsv", "structures.tsv", "msa_depth.tsv")),
            False,
        ),
        (
            "mmseqs-uniref50",
            _argv(normal, scripts / "run_mmseqs.py", "--config", config_file, "--proteins", tables / "proteins.tsv", *resume_args(True), "--database", "uniref50"),
            (work / "mmseqs" / "uniref50" / "summary.tsv",),
            True,
        ),
        (
            "mmseqs-uniref90",
            _argv(normal, scripts / "run_mmseqs.py", "--config", config_file, "--proteins", tables / "proteins.tsv", "--output", combined_mmseqs, *resume_args(True), "--database", "uniref90"),
            (work / "mmseqs" / "uniref90" / "summary.tsv", combined_mmseqs),
            True,
        ),
        (
            "esm2-150m",
            _argv(esm, scripts / "run_esm2.py", "--config", config_file, "--proteins", tables / "proteins.tsv", "--structures", tables / "structures.tsv", "--output", esm_output, *resume_args(True), *fixture_args["esm2-150m"], "--model", "esm2_t30_150M_UR50D"),
            (esm_output,),
            True,
        ),
        (
            "esm2-650m",
            _argv(esm, scripts / "run_esm2.py", "--config", config_file, "--proteins", tables / "proteins.tsv", "--structures", tables / "structures.tsv", "--output", esm_output, *resume_args(True), *fixture_args["esm2-650m"], "--model", "esm2_t33_650M_UR50D"),
            (esm_output,),
            True,
        ),
        (
            "dca",
            _argv(dca, scripts / "run_dca.py", "--msa-depth", tables / "msa_depth.tsv", "--structures", tables / "structures.tsv", "--work-root", work / "dca", "--output", dca_output, "--bootstrap-replicates", config.dca.bootstrap_replicates, "--seed", config.esm2.seed, *resume_args(True), *fixture_args["dca"]),
            (dca_output,),
            True,
        ),
        (
            "analyze",
            _argv(dca, scripts / "analyze_results.py", "--proteins", tables / "proteins.tsv", "--structures", tables / "structures.tsv", "--msa-depth", tables / "msa_depth.tsv", "--mmseqs-summary", combined_mmseqs, "--esm2-results", esm_output, "--dca-results", dca_output, "--output-dir", final),
            tuple(final / name for name in ("protein_metrics.tsv", "model_pairs.tsv", "plot_source.tsv", "candidates.tsv"))
            + tuple(final / "plots" / f"ppl_vs_p_at_l__{view}.png" for view in ("log_hit_count", "max_identity_primary", "sequence_ood", "evolutionary_signal_ood")),
            False,
        ),
    )
    return tuple(
        Stage(
            name=name, order=order, argv=tuple(argv),
            outputs=tuple(Path(path).resolve() for path in outputs),
            forwards_resume=forwards_resume,
            model_name={
                "esm2-150m": "esm2_t30_150M_UR50D",
                "esm2-650m": "esm2_t33_650M_UR50D",
            }.get(name),
            record_store=(
                esm_output.with_name(f"{esm_output.name}.records")
                if name.startswith("esm2-") else None
            ),
            dependencies=STAGE_DEPENDENCIES[name],
        )
        for order, (name, argv, outputs, forwards_resume) in enumerate(definitions)
    )


def select_stages(
    from_stage: Optional[str] = None,
    to_stage: Optional[str] = None,
) -> tuple[str, ...]:
    """Return an inclusive, dependency-ordered stage range."""

    first = from_stage or STAGE_NAMES[0]
    last = to_stage or STAGE_NAMES[-1]
    if first not in STAGE_NAMES:
        raise ValueError(f"unknown from-stage: {first}")
    if last not in STAGE_NAMES:
        raise ValueError(f"unknown to-stage: {last}")
    start = STAGE_NAMES.index(first)
    end = STAGE_NAMES.index(last)
    if start > end:
        raise ValueError("from-stage is after to-stage")
    return STAGE_NAMES[start : end + 1]


def render_argv(argv: Sequence[str]) -> str:
    """Render an argv vector without changing how it will execute."""

    return shlex.join([str(value) for value in argv])


def _git_provenance(
    root: Path,
    runtime_roots: Sequence[Path] = (),
) -> Mapping[str, Any]:
    try:
        repository_root = Path(subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--show-toplevel"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()).resolve()
        revision = subprocess.run(
            ["git", "-C", str(repository_root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status_argv = [
            "git", "-C", str(repository_root), "status",
            "--porcelain=v1", "-z", "--untracked-files=all", "--", ".",
        ]
        for runtime_root in runtime_roots:
            try:
                relative = Path(runtime_root).expanduser().resolve().relative_to(
                    repository_root
                )
            except ValueError:
                continue
            if relative != Path("."):
                status_argv.append(f":(exclude,top,literal){relative.as_posix()}")
        dirty = bool(subprocess.run(
            status_argv,
            check=True,
            capture_output=True,
            text=False,
        ).stdout)
        return {"revision": revision, "dirty": dirty}
    except (OSError, subprocess.SubprocessError):
        return {"revision": None, "dirty": None}


def _authoritative_esm_rows(stage: Stage, models: set[str]) -> dict[tuple[str, str], Mapping[str, Any]]:
    if stage.record_store is None:
        raise ValueError("ESM stage lacks authoritative record store")
    rows: dict[tuple[str, str], Mapping[str, Any]] = {}
    for path in sorted(stage.record_store.glob("*.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        model = str(row.get("model_name", ""))
        if model not in models:
            continue
        protein_id = str(row.get("protein_id", ""))
        status = str(row.get("status", ""))
        key = (protein_id, model)
        if not protein_id or status not in ESM_TERMINAL_STATUSES or key in rows:
            raise ValueError(f"invalid authoritative ESM record: {path}")
        rows[key] = row
    if not rows:
        raise ValueError("authoritative ESM records must be non-empty")
    return rows


def _esm_model_output_record(stage: Stage) -> Mapping[str, Any]:
    if stage.model_name is None or stage.record_store is None:
        raise ValueError("ESM stage lacks model-scoped record-store metadata")
    rows = _authoritative_esm_rows(stage, {stage.model_name})
    protein_ids = sorted(protein_id for protein_id, _model in rows)
    digest_rows = [
        [protein_id, hashlib.sha256(
            json.dumps(row, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()]
        for (protein_id, _model), row in sorted(rows.items())
    ]
    return {
        "kind": "esm-model-record-set",
        "model_name": stage.model_name,
        "records_directory": str(stage.record_store),
        "record_count": len(rows),
        "protein_ids": protein_ids,
        "sha256": hashlib.sha256(
            json.dumps(digest_rows, separators=(",", ":")).encode()
        ).hexdigest(),
    }


def _esm_combined_output_record(stage: Stage) -> Mapping[str, Any]:
    expected_models = {"esm2_t30_150M_UR50D", "esm2_t33_650M_UR50D"}
    authoritative = _authoritative_esm_rows(stage, expected_models)
    combined_path = stage.outputs[0]
    combined_rows = _jsonl_rows(combined_path)
    combined: dict[tuple[str, str], Mapping[str, Any]] = {}
    for row in combined_rows:
        key = (str(row.get("protein_id", "")), str(row.get("model_name", "")))
        if key in combined:
            raise ValueError("combined ESM output contains duplicate keys")
        combined[key] = row
    if set(combined) != set(authoritative) or any(
        combined[key] != authoritative[key] for key in authoritative
    ):
        raise ValueError("combined ESM output does not match authoritative record union")
    canonical = [combined[key] for key in sorted(combined)]
    return {
        "kind": "esm-combined-record-set",
        "path": str(combined_path.resolve()),
        "record_count": len(canonical),
        "sha256": hashlib.sha256(
            json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
    }


def _output_records(stage: Stage) -> list[Mapping[str, Any]]:
    if stage.model_name is not None:
        records = [_esm_model_output_record(stage)]
        if stage.name == "esm2-650m":
            records.append(_esm_combined_output_record(stage))
        return records
    records = []
    for output in stage.outputs:
        if not output.is_file():
            raise FileNotFoundError(f"stage did not create expected output: {output}")
        records.append({
            "path": str(output.resolve()),
            "size": output.stat().st_size,
            "sha256": _sha256(output),
        })
    return records


def _manifest_base(
    stage: Stage,
    config_path: Path,
    *,
    resume: bool,
    dry_run: bool,
    started_at: str,
    root: Path,
    runtime_roots: Sequence[Path],
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "status": "running",
        "stage": stage.name,
        "order": stage.order,
        "argv": list(stage.argv),
        "interpreter": stage.interpreter,
        "config": {"path": str(config_path), "sha256": _sha256(config_path)},
        "started_at": started_at,
        "ended_at": None,
        "exit_code": None,
        "resume": resume,
        "dry_run": dry_run,
        "git": dict(_git_provenance(root, runtime_roots)),
        "software": {"python": stage.interpreter},
        "outputs": [],
    }


def _default_runner(argv: Sequence[str]) -> subprocess.CompletedProcess[Any]:
    return subprocess.run([str(value) for value in argv], check=False)


def _normalized_argv(argv: Sequence[str]) -> list[str]:
    return [str(value) for value in argv if str(value) != "--resume"]


def validate_stage_manifest(
    stage: Stage,
    manifest_path: Path,
    config_path: Path,
    stages: Optional[Sequence[Stage]] = None,
    validate_outputs: bool = True,
    validate_semantics: bool = True,
) -> bool:
    """Validate immutable execution provenance and every recorded output digest."""

    path = Path(manifest_path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"stage manifest is missing or invalid: {path}") from error
    if (
        payload.get("schema_version") != 1
        or payload.get("status") != "complete"
        or payload.get("exit_code") != 0
    ):
        raise ValueError(f"{stage.name} manifest is not complete")
    if payload.get("stage") != stage.name or payload.get("order") != stage.order:
        raise ValueError(f"{stage.name} manifest identity mismatch")
    config_file = Path(config_path).expanduser().resolve()
    config_record = payload.get("config", {})
    if (
        config_record.get("path") != str(config_file)
        or config_record.get("sha256") != _sha256(config_file)
    ):
        raise ValueError(f"{stage.name} manifest config provenance mismatch")
    if _normalized_argv(payload.get("argv", [])) != _normalized_argv(stage.argv):
        raise ValueError(f"{stage.name} manifest argv mismatch")
    records = payload.get("outputs")
    if not isinstance(records, list) or not records:
        raise ValueError(f"{stage.name} manifest has no validated outputs")
    if stage.model_name is None:
        recorded_paths = [Path(str(record.get("path", ""))).resolve() for record in records]
        if len(recorded_paths) != len(set(recorded_paths)) or set(recorded_paths) != set(stage.outputs):
            raise ValueError(f"{stage.name} manifest does not record its expected outputs")
    if not validate_outputs:
        if stage.model_name is not None:
            expected_kinds = {"esm-model-record-set"}
            if stage.name == "esm2-650m":
                expected_kinds.add("esm-combined-record-set")
            if {str(record.get("kind", "")) for record in records} != expected_kinds:
                raise ValueError(f"{stage.name} manifest lacks scientific provenance records")
        for record in records:
            digest = str(record.get("sha256", ""))
            if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
                raise ValueError(f"{stage.name} manifest has invalid recorded provenance")
        return True
    for record in records:
        if record.get("kind") == "esm-model-record-set":
            if dict(record) != dict(_esm_model_output_record(stage)):
                raise ValueError(f"{stage.name} model-scoped record digest mismatch")
            continue
        if record.get("kind") == "esm-combined-record-set":
            if stage.name != "esm2-650m" or dict(record) != dict(_esm_combined_output_record(stage)):
                raise ValueError("combined ESM output digest mismatch")
            continue
        output = Path(str(record.get("path", "")))
        if (
            not output.is_file()
            or record.get("size") != output.stat().st_size
            or record.get("sha256") != _sha256(output)
        ):
            raise ValueError(f"{stage.name} output digest mismatch: {output}")
    if validate_semantics and stages is not None and stage.name in VALIDATOR_REGISTRY:
        VALIDATOR_REGISTRY[stage.name](stage, stages)
    return True


def _stage_by_name(stages: Sequence[Stage], name: str) -> Stage:
    return next(stage for stage in stages if stage.name == name)


def _read_unique_ids(path: Path, key: str, *, statuses: Optional[set[str]] = None) -> set[str]:
    frame = pd.read_csv(path, sep="\t", dtype={key: str})
    if frame.empty or key not in frame or frame[key].astype(str).duplicated().any():
        raise ValueError(f"{path} must have non-empty unique {key}")
    if statuses is not None:
        if "status" not in frame or not set(frame["status"].astype(str)).issubset(statuses):
            raise ValueError(f"{path} contains non-terminal status")
    return set(frame[key].astype(str))


def _jsonl_rows(path: Path) -> list[Mapping[str, Any]]:
    rows = [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError(f"{path} must be non-empty")
    return rows


def validate_stage_semantics(stage: Stage, stages: Sequence[Stage]) -> bool:
    """Validate scientific cardinality/completeness contracts for a completed stage."""

    terminal_table = {"ok", "partial", "failed"}
    prepare = _stage_by_name(stages, "prepare")
    proteins_path, structures_path, msa_path = prepare.outputs
    if stage.name == "prepare":
        proteins = _read_unique_ids(proteins_path, "protein_id", statuses=terminal_table)
        if _read_unique_ids(structures_path, "protein_id", statuses=terminal_table) != proteins:
            raise ValueError("structure cohort IDs do not exactly match proteins")
        if _read_unique_ids(msa_path, "protein_id", statuses=terminal_table) != proteins:
            raise ValueError("MSA cohort IDs do not exactly match proteins")
        return True
    if stage.order < prepare.order:
        return True
    proteins = _read_unique_ids(proteins_path, "protein_id", statuses=terminal_table)
    if stage.name.startswith("mmseqs-"):
        from esmfold_experiment.mmseqs import validate_summary_metric_contract

        summary = stage.outputs[0]
        validate_summary_metric_contract(
            pd.read_csv(summary, sep="\t"), stage.name
        )
        ids = _read_unique_ids(
            summary, "query", statuses={"hit", "no_valid_hit", "no_primary_hit"}
        )
        if ids != proteins:
            raise ValueError(f"{stage.name} query set is incomplete")
        if stage.name == "mmseqs-uniref90":
            combined = pd.read_csv(stage.outputs[1], sep="\t", dtype={"query": str})
            if (
                combined.empty
                or combined["query"].astype(str).duplicated().any()
                or set(combined["query"].astype(str)) != proteins
            ):
                raise ValueError("combined MMseqs query set is incomplete")
        return True
    if stage.model_name is not None:
        record = _esm_model_output_record(stage)
        if set(record["protein_ids"]) != proteins:
            raise ValueError(f"{stage.name} protein set is incomplete")
        if stage.name == "esm2-650m":
            _esm_combined_output_record(stage)
        return True
    if stage.name == "dca":
        rows = _jsonl_rows(stage.outputs[0])
        ids = [str(row.get("protein_id", "")) for row in rows]
        if len(ids) != len(set(ids)) or set(ids) != proteins:
            raise ValueError("DCA protein set is incomplete")
        if any(not isinstance(row.get("evolutionary_signal"), Mapping) for row in rows):
            raise ValueError("DCA row lacks terminal status")
        statuses = {
            str(row.get("evolutionary_signal", {}).get("status", ""))
            for row in rows
            if isinstance(row.get("evolutionary_signal"), Mapping)
        }
        if len(statuses) == 0 or not statuses.issubset(DCA_TERMINAL_STATUSES):
            raise ValueError("DCA row lacks terminal status")
        return True
    if stage.name == "analyze":
        pairs = pd.read_csv(stage.outputs[1], sep="\t", dtype={"protein_id": str})
        expected = {
            (protein_id, model)
            for protein_id in proteins
            for model in ("esm2_t30_150M_UR50D", "esm2_t33_650M_UR50D")
        }
        observed = set(zip(pairs["protein_id"].astype(str), pairs["model_name"].astype(str)))
        if len(pairs) != len(expected) or observed != expected:
            raise ValueError("analysis model-pair table is incomplete")
        if (
            "status" not in pairs
            or pairs["status"].isna().any()
            or not set(pairs["status"].astype(str)).issubset(ESM_TERMINAL_STATUSES)
        ):
            raise ValueError("analysis model-pair status is incomplete")
        return True
    return True


VALIDATOR_REGISTRY = {
    "prepare": validate_stage_semantics,
    "mmseqs-uniref50": validate_stage_semantics,
    "mmseqs-uniref90": validate_stage_semantics,
    "esm2-150m": validate_stage_semantics,
    "esm2-650m": validate_stage_semantics,
    "dca": validate_stage_semantics,
    "analyze": validate_stage_semantics,
}


def _external_dependency_names(
    stages: Sequence[Stage],
    from_stage: Optional[str],
    to_stage: Optional[str],
) -> tuple[str, ...]:
    selected_names = select_stages(from_stage, to_stage)
    selected = set(selected_names)
    external: list[str] = []
    for name in selected_names:
        for dependency in _stage_by_name(stages, name).dependencies:
            if dependency not in selected and dependency not in external:
                external.append(dependency)
    return tuple(external)


def required_paths_for_range(
    config_path: Path,
    *,
    project_root: Optional[Path] = None,
    from_stage: Optional[str] = None,
    to_stage: Optional[str] = None,
) -> tuple[Path, ...]:
    """Return outputs of the selected range's direct external producers."""

    stages = build_stages(config_path, project_root=project_root)
    by_name = {stage.name: stage for stage in stages}
    return tuple(
        output
        for dependency in _external_dependency_names(stages, from_stage, to_stage)
        for output in by_name[dependency].outputs
    )


def _probe_runner(argv: Sequence[str]) -> subprocess.CompletedProcess[Any]:
    return subprocess.run(
        [str(value) for value in argv],
        check=False,
        capture_output=True,
        text=True,
    )


def _fixture_probe_runner(argv: Sequence[str]) -> subprocess.CompletedProcess[Any]:
    arguments = [str(value) for value in argv]
    if arguments[-1] == "version":
        stdout = "8cc5ce367b5638c4306c2d7cfc652dd099a4643f\n"
    elif "devices=[" in arguments[-1]:
        stdout = json.dumps({
            "available": True,
            "device_count": 1,
            "devices": [{
                "index": 0, "name": "fixture-gpu", "capability": [9, 0],
                "memory_bytes": 24 * 1024 ** 3,
            }],
        })
    else:
        stdout = json.dumps({"python": "fixture", "modules": {}})
    return subprocess.CompletedProcess(arguments, 0, stdout=stdout, stderr="")


def _nearest_existing(path: Path) -> Path:
    probe = Path(path).expanduser().resolve()
    while not probe.exists():
        probe = probe.parent
    return probe


def run_preflight(
    config_path: Path,
    *,
    project_root: Optional[Path] = None,
    from_stage: Optional[str] = None,
    to_stage: Optional[str] = None,
    command_runner: Optional[CommandRunner] = None,
    fixture_mode: bool = False,
) -> int:
    """Validate the selected run range and atomically publish preflight.json."""

    root = Path(project_root or _default_project_root()).resolve()
    config_file = Path(config_path).expanduser().resolve()
    config = load_config(config_file)
    selected = select_stages(from_stage, to_stage)
    runner = _fixture_probe_runner if fixture_mode else (command_runner or _probe_runner)
    checks: list[dict[str, Any]] = []
    software: dict[str, Any] = {}
    hardware: dict[str, Any] = {"cuda": None}

    def record(name: str, ok: bool, **details: Any) -> None:
        checks.append({"name": name, "ok": bool(ok), **details})

    writable_paths = [
        config.paths.data_root,
        config.paths.results_root,
        config.paths.manifests_root,
    ]
    environment_scope = STAGE_NAMES if selected == ("preflight",) else selected
    if any(name.startswith("esm2-") for name in environment_scope):
        writable_paths.append(config.esm2.model_cache)
    for path in writable_paths:
        try:
            path.mkdir(parents=True, exist_ok=True)
            writable = os.access(path, os.W_OK)
        except OSError as error:
            writable = False
            record("write-permission", False, path=str(path), error=str(error))
        else:
            record("write-permission", writable, path=str(path))

    disk_root = _nearest_existing(config.paths.data_root)
    usage = shutil.disk_usage(disk_root)
    free_gib = usage.free / (1024 ** 3)
    record(
        "free-disk",
        free_gib >= config.runtime.minimum_free_gib,
        path=str(disk_root),
        free_gib=free_gib,
        reserve_gib=config.runtime.minimum_free_gib,
    )

    for path in required_paths_for_range(
        config_file, project_root=root, from_stage=from_stage,
        to_stage=to_stage,
    ):
        record("source-prerequisite", path.is_file(), path=str(path))

    normal = root / ".venv/bin/python"
    esm = root / ".venv-esm2/bin/python"
    dca = root / ".venv-dca/bin/python"
    import_probes = [(normal, ("numpy", "pandas", "yaml", "esmfold_experiment"))]
    if any(name.startswith("esm2-") for name in environment_scope):
        import_probes.append((esm, ("torch", "esm")))
    if "dca" in environment_scope or "analyze" in environment_scope:
        import_probes.append((dca, ("numpy", "scipy", "pydca")))
    for interpreter, modules in import_probes:
        exists = interpreter.is_file() and os.access(interpreter, os.X_OK)
        record("interpreter", exists, path=str(interpreter), modules=list(modules))
        if not exists:
            continue
        code = (
            "import importlib,json,sys;"
            f"mods={list(modules)!r};"
            "versions={m:getattr(importlib.import_module(m),'__version__',None) for m in mods};"
            "print(json.dumps({'python':sys.version.split()[0],'modules':versions},sort_keys=True))"
        )
        result = runner((str(interpreter), "-c", code))
        ok = int(result.returncode) == 0
        stdout = str(getattr(result, "stdout", "") or "").strip()
        record("python-imports", ok, interpreter=str(interpreter), modules=list(modules),
               stderr=str(getattr(result, "stderr", "") or "").strip())
        if ok:
            try:
                software[str(interpreter)] = json.loads(stdout)
            except json.JSONDecodeError:
                software[str(interpreter)] = {"raw": stdout}

    mmseqs_required = any(name.startswith("mmseqs-") for name in environment_scope)
    mmseqs = config.mmseqs.binary
    mmseqs_exists = mmseqs.is_file() and os.access(mmseqs, os.X_OK)
    if mmseqs_required:
        record("mmseqs-binary", mmseqs_exists, path=str(mmseqs))
    if mmseqs_required and mmseqs_exists:
        result = runner((str(mmseqs), "version"))
        observed = str(getattr(result, "stdout", "") or "").strip()
        pin_file = root / "configs/mmseqs-18-8cc5c.json"
        expected = "8cc5ce367b5638c4306c2d7cfc652dd099a4643f"
        if pin_file.is_file():
            expected = str(json.loads(pin_file.read_text(encoding="utf-8"))["version"])
        ok = int(result.returncode) == 0 and observed == expected
        record("mmseqs-version", ok, expected=expected, observed=observed)
        software["mmseqs"] = {"path": str(mmseqs), "version": observed}

    if any(name.startswith("esm2-") for name in environment_scope) and esm.is_file():
        cuda_code = (
            "import json,torch;"
            "devices=[{'index':i,'name':torch.cuda.get_device_name(i),"
            "'capability':list(torch.cuda.get_device_capability(i)),"
            "'memory_bytes':torch.cuda.get_device_properties(i).total_memory}"
            " for i in range(torch.cuda.device_count())];"
            "print(json.dumps({'available':torch.cuda.is_available(),"
            "'device_count':torch.cuda.device_count(),'devices':devices},sort_keys=True))"
        )
        result = runner((str(esm), "-c", cuda_code))
        try:
            cuda = json.loads(str(getattr(result, "stdout", "") or ""))
        except json.JSONDecodeError:
            cuda = {"available": False, "device_count": 0, "devices": []}
        ok = (
            int(result.returncode) == 0
            and bool(cuda.get("available"))
            and int(cuda.get("device_count", 0)) > 0
        )
        record("cuda", ok, **cuda)
        hardware["cuda"] = cuda

    status = "ok" if all(check["ok"] for check in checks) else "failed"
    python_environments = ["general"]
    if any(name.startswith("esm2-") for name in environment_scope):
        python_environments.append("esm")
    if "dca" in environment_scope or "analyze" in environment_scope:
        python_environments.append("dca")
    preflight_argv = [
        str(normal), "-m", "esmfold_experiment.pipeline", "preflight",
        "--config", str(config_file),
    ]
    if fixture_mode:
        preflight_argv.append("--fixture-mode")
    if from_stage is not None:
        preflight_argv.extend(["--from-stage", from_stage])
    if to_stage is not None:
        preflight_argv.extend(["--to-stage", to_stage])
    payload = {
        "schema_version": 1,
        "status": status,
        "config": {"path": str(config_file), "sha256": _sha256(config_file)},
        "from_stage": from_stage or STAGE_NAMES[0],
        "to_stage": to_stage or STAGE_NAMES[-1],
        "selected_stages": list(selected),
        "scope": {
            "python_environments": python_environments,
            "mmseqs": mmseqs_required,
            "cuda": any(name.startswith("esm2-") for name in environment_scope),
        },
        "argv": preflight_argv,
        "checked_at": _utc_now(),
        "minimum_free_gib": config.runtime.minimum_free_gib,
        "checks": checks,
        "software": software,
        "hardware": hardware,
        "git": dict(_git_provenance(
            root,
            (config.paths.results_root, config.paths.manifests_root),
        )),
    }
    atomic_write_json(payload, config.paths.manifests_root / "preflight.json")
    return 0 if status == "ok" else 1


def validate_manifests_for_run(
    stages: Sequence[Stage],
    config_path: Path,
    manifests_root: Path,
    *,
    from_stage: Optional[str],
    to_stage: Optional[str] = None,
    resume: bool,
) -> bool:
    """Validate only external direct producers, plus transitive manifest provenance."""

    direct_dependencies = _external_dependency_names(stages, from_stage, to_stage)
    validation_strength: dict[str, int] = {}

    def validate_dependency(name: str, *, direct: bool) -> None:
        strength = int(direct)
        if validation_strength.get(name, -1) >= strength:
            return
        stage = _stage_by_name(stages, name)
        manifest = Path(manifests_root) / "stages" / f"{name}.json"
        validate_stage_manifest(
            stage,
            manifest,
            config_path,
            stages,
            validate_outputs=direct,
            validate_semantics=direct,
        )
        validation_strength[name] = strength
        for ancestor in stage.dependencies:
            validate_dependency(ancestor, direct=False)

    for dependency in direct_dependencies:
        validate_dependency(dependency, direct=True)
    return True


def run_pipeline(
    config_path: Path,
    *,
    project_root: Optional[Path] = None,
    from_stage: Optional[str] = None,
    to_stage: Optional[str] = None,
    resume: bool = False,
    dry_run: bool = False,
    command_runner: Optional[CommandRunner] = None,
    run_preflight_checks: bool = True,
) -> int:
    """Execute the selected stages sequentially and stop at the first failure."""

    root = Path(project_root or _default_project_root()).resolve()
    config_file = Path(config_path).expanduser().resolve()
    config = load_config(config_file)
    selected_names = select_stages(from_stage, to_stage)
    selected = set(selected_names)
    all_stages = build_stages(
        config_file, project_root=root, resume=resume,
        from_stage=from_stage, to_stage=to_stage,
    )
    fixture_mode = "--fixture-mode" in _stage_by_name(all_stages, "preflight").argv
    if run_preflight_checks and not dry_run:
        try:
            validate_manifests_for_run(
                all_stages, config_file, config.paths.manifests_root,
                from_stage=from_stage, to_stage=to_stage, resume=resume,
            )
        except ValueError as error:
            print(str(error))
            return 2
    if run_preflight_checks and not dry_run and "preflight" not in selected:
        preflight_exit = run_preflight(
            config_file, project_root=root, from_stage=from_stage,
            to_stage=to_stage, command_runner=command_runner,
            fixture_mode=fixture_mode,
        )
        if preflight_exit != 0:
            return preflight_exit
    stages = [stage for stage in all_stages if stage.name in selected]
    runner = command_runner or _default_runner
    manifest_root = config.paths.manifests_root / "stages"

    for stage in stages:
        if dry_run:
            print(render_argv(stage.argv))
            continue
        manifest_path = manifest_root / f"{stage.name}.json"
        started = _utc_now()
        payload = _manifest_base(
            stage, config_file, resume=resume, dry_run=dry_run,
            started_at=started, root=root,
            runtime_roots=(config.paths.results_root, config.paths.manifests_root),
        )
        atomic_write_json(payload, manifest_path)
        try:
            completed = runner(stage.argv)
            exit_code = int(completed.returncode)
        except OSError as error:
            exit_code = int(getattr(error, "errno", None) or 1)
            payload["error"] = str(error)
        if exit_code != 0:
            payload.update(status="failed", ended_at=_utc_now(), exit_code=exit_code)
            atomic_write_json(payload, manifest_path)
            return exit_code
        try:
            outputs = _output_records(stage)
            if stage.name in VALIDATOR_REGISTRY:
                VALIDATOR_REGISTRY[stage.name](stage, all_stages)
        except Exception as error:
            payload.update(
                status="failed", ended_at=_utc_now(), exit_code=1,
                error=f"{type(error).__name__}: {error}",
            )
            atomic_write_json(payload, manifest_path)
            return 1
        payload.update(
            status="complete", ended_at=_utc_now(), exit_code=0, outputs=outputs
        )
        atomic_write_json(payload, manifest_path)
    return 0

def _module_main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    preflight = subparsers.add_parser("preflight")
    preflight.add_argument("--config", required=True, type=Path)
    preflight.add_argument("--from-stage", choices=STAGE_NAMES)
    preflight.add_argument("--to-stage", choices=STAGE_NAMES)
    preflight.add_argument("--fixture-mode", action="store_true")
    args = parser.parse_args(argv)
    return run_preflight(
        args.config,
        from_stage=args.from_stage,
        to_stage=args.to_stage,
        fixture_mode=args.fixture_mode,
    )


if __name__ == "__main__":
    raise SystemExit(_module_main())
