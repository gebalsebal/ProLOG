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

from esmfold_experiment.config import load_config
from esmfold_experiment.io import atomic_write_json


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


@dataclass(frozen=True)
class Stage:
    name: str
    order: int
    argv: tuple[str, ...]
    outputs: tuple[Path, ...]
    forwards_resume: bool = False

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
) -> tuple[Stage, ...]:
    """Build the canonical stage graph with fully resolved argv vectors."""

    root = Path(project_root or _default_project_root()).resolve()
    config_file = Path(config_path).expanduser().resolve()
    config = load_config(config_file)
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
            (str(normal), "-m", "esmfold_experiment.pipeline", "preflight", "--config", str(config_file)),
            (config.paths.manifests_root / "preflight.json",),
            False,
        ),
        (
            "download-trrosetta",
            _argv(normal, scripts / "download_data.py", "--config", config_file, "--dataset", "trrosetta"),
            tuple(data / "raw" / "trrosetta" / name for name in ("15051.tar.bz2", "pdb.tar.bz2", "npz.tar.bz2")),
            False,
        ),
        (
            "download-uniref",
            _argv(normal, scripts / "download_data.py", "--config", config_file, "--dataset", "uniref"),
            (data / "raw" / "uniref" / "uniref50.fasta.gz", data / "raw" / "uniref" / "uniref90.fasta.gz"),
            False,
        ),
        (
            "prepare",
            _argv(normal, scripts / "prepare_trrosetta.py", "--config", config_file),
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
            _argv(esm, scripts / "run_esm2.py", "--config", config_file, "--proteins", tables / "proteins.tsv", "--structures", tables / "structures.tsv", "--output", esm_output, *resume_args(True), "--model", "esm2_t30_150M_UR50D"),
            (esm_output,),
            True,
        ),
        (
            "esm2-650m",
            _argv(esm, scripts / "run_esm2.py", "--config", config_file, "--proteins", tables / "proteins.tsv", "--structures", tables / "structures.tsv", "--output", esm_output, *resume_args(True), "--model", "esm2_t33_650M_UR50D"),
            (esm_output,),
            True,
        ),
        (
            "dca",
            _argv(dca, scripts / "run_dca.py", "--msa-depth", tables / "msa_depth.tsv", "--structures", tables / "structures.tsv", "--work-root", work / "dca", "--output", dca_output, "--bootstrap-replicates", config.dca.bootstrap_replicates, "--seed", config.esm2.seed, *resume_args(True)),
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
        Stage(name=name, order=order, argv=tuple(argv), outputs=tuple(Path(path).resolve() for path in outputs), forwards_resume=forwards_resume)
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


def _git_provenance(root: Path) -> Mapping[str, Any]:
    try:
        revision = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = bool(subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip())
        return {"revision": revision, "dirty": dirty}
    except (OSError, subprocess.SubprocessError):
        return {"revision": None, "dirty": None}


def _output_records(outputs: Sequence[Path]) -> list[Mapping[str, Any]]:
    records = []
    for output in outputs:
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
        "git": dict(_git_provenance(root)),
        "software": {"python": stage.interpreter},
        "outputs": [],
    }


def _default_runner(argv: Sequence[str]) -> subprocess.CompletedProcess[Any]:
    return subprocess.run([str(value) for value in argv], check=False)


def required_paths_for_range(
    config_path: Path,
    *,
    project_root: Optional[Path] = None,
    from_stage: Optional[str] = None,
) -> tuple[Path, ...]:
    """Return artifacts that must already exist when starting after their producers."""

    first = from_stage or STAGE_NAMES[0]
    start = STAGE_NAMES.index(first) if first in STAGE_NAMES else -1
    if start < 0:
        raise ValueError(f"unknown from-stage: {first}")
    stages = build_stages(config_path, project_root=project_root)
    return tuple(
        output
        for stage in stages[1:start]
        for output in stage.outputs
    )


def _probe_runner(argv: Sequence[str]) -> subprocess.CompletedProcess[Any]:
    return subprocess.run(
        [str(value) for value in argv],
        check=False,
        capture_output=True,
        text=True,
    )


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
) -> int:
    """Validate the selected run range and atomically publish preflight.json."""

    root = Path(project_root or _default_project_root()).resolve()
    config_file = Path(config_path).expanduser().resolve()
    config = load_config(config_file)
    selected = select_stages(from_stage, to_stage)
    runner = command_runner or _probe_runner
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
        config_file, project_root=root, from_stage=from_stage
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

    mmseqs = config.mmseqs.binary
    mmseqs_exists = mmseqs.is_file() and os.access(mmseqs, os.X_OK)
    record("mmseqs-binary", mmseqs_exists, path=str(mmseqs))
    if mmseqs_exists:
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
    payload = {
        "schema_version": 1,
        "status": status,
        "config": {"path": str(config_file), "sha256": _sha256(config_file)},
        "from_stage": from_stage or STAGE_NAMES[0],
        "to_stage": to_stage or STAGE_NAMES[-1],
        "selected_stages": list(selected),
        "checked_at": _utc_now(),
        "minimum_free_gib": config.runtime.minimum_free_gib,
        "checks": checks,
        "software": software,
        "hardware": hardware,
        "git": dict(_git_provenance(root)),
    }
    atomic_write_json(payload, config.paths.manifests_root / "preflight.json")
    return 0 if status == "ok" else 1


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
    if run_preflight_checks and not dry_run and "preflight" not in selected:
        preflight_exit = run_preflight(
            config_file, project_root=root, from_stage=from_stage,
            to_stage=to_stage, command_runner=command_runner,
        )
        if preflight_exit != 0:
            return preflight_exit
    stages = [stage for stage in build_stages(config_file, project_root=root, resume=resume) if stage.name in selected]
    runner = command_runner or _default_runner
    manifest_root = config.paths.manifests_root / "stages"

    for stage in stages:
        manifest_path = manifest_root / f"{stage.name}.json"
        started = _utc_now()
        payload = _manifest_base(
            stage, config_file, resume=resume, dry_run=dry_run,
            started_at=started, root=root,
        )
        atomic_write_json(payload, manifest_path)
        if dry_run:
            print(render_argv(stage.argv))
            payload.update(status="dry-run", ended_at=_utc_now(), exit_code=0)
            atomic_write_json(payload, manifest_path)
            continue
        try:
            if stage.name == "preflight" and run_preflight_checks:
                exit_code = run_preflight(
                    config_file, project_root=root, from_stage=from_stage,
                    to_stage=to_stage, command_runner=command_runner,
                )
            else:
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
            outputs = _output_records(stage.outputs)
        except OSError as error:
            payload.update(status="failed", ended_at=_utc_now(), exit_code=1, error=str(error))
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
    args = parser.parse_args(argv)
    return run_preflight(
        args.config,
        from_stage=args.from_stage,
        to_stage=args.to_stage,
    )


if __name__ == "__main__":
    raise SystemExit(_module_main())
