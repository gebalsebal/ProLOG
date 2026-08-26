import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from esmfold_experiment.config import load_config
from esmfold_experiment.pipeline import (
    STAGE_NAMES,
    _git_provenance,
    build_stages as _build_stages,
    render_argv,
    required_paths_for_range as _required_paths_for_range,
    run_preflight,
    run_pipeline as _run_pipeline,
    select_stages,
    validate_stage_manifest,
)


def build_stages(config_path: Path, *, project_root: Path, **kwargs):
    return _build_stages(
        config_path,
        load_config(config_path),
        root_path=project_root,
        **kwargs,
    )


def required_paths_for_range(
    config_path: Path,
    *,
    project_root: Path,
    from_stage: str | None = None,
    to_stage: str | None = None,
):
    stage_names = select_stages(from_stage, to_stage)
    return _required_paths_for_range(
        config_path,
        load_config(config_path),
        project_root=project_root,
        stage_names=stage_names,
        selected_stages=set(stage_names),
    )


def run_pipeline(config_path: Path, *, project_root: Path, **kwargs):
    return _run_pipeline(config_path, root_path=project_root, **kwargs)


EXPECTED_STAGES = (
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


def _write_config(root: Path) -> Path:
    config = root / "configs" / "fixture.yaml"
    config.parent.mkdir(parents=True)
    config.write_text(
        "\n".join(
            [
                "paths:",
                f"  data_root: {root / 'data'}",
                f"  results_root: {root / 'results'}",
                f"  manifests_root: {root / 'manifests'}",
                "thresholds:",
                "  identity: 0.30",
                "  query_coverage: 0.80",
                "  e_value: 1.0",
                "  contact_distance_angstrom: 8.0",
                "  long_range_separation: 24",
                "runtime:",
                "  minimum_free_gib: 8.0",
                "esm2:",
                f"  model_cache: {root / 'models'}",
                "  models:",
                "    - esm2_t30_150M_UR50D",
                "    - esm2_t33_650M_UR50D",
                "  position_batch_size: 32",
                "  minimum_position_batch_size: 1",
                "  ppl_oom_retry_limit: 5",
                "  seed: 17",
                "dca:",
                "  pseudocount: 0.5",
                "  minimum_neff: 32",
                "  bootstrap_replicates: 20",
                "mmseqs:",
                f"  binary: {root / 'tools/mmseqs'}",
                "  batch_size: 2",
                "  threads: 1",
                "  reclaim_temp: true",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return config


def test_stage_order_and_inclusive_range_selection():
    assert STAGE_NAMES == EXPECTED_STAGES
    assert select_stages("prepare", "esm2-150m") == EXPECTED_STAGES[3:7]
    with pytest.raises(ValueError, match="after"):
        select_stages("dca", "prepare")


def test_esm_fixture_backend_requires_explicit_fixture_mode(tmp_path: Path):
    script = Path(__file__).parents[1] / "scripts" / "run_esm2.py"
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--config", str(tmp_path / "production.yaml"),
            "--proteins", str(tmp_path / "proteins.tsv"),
            "--structures", str(tmp_path / "structures.tsv"),
            "--backend", "deterministic-fixture",
        ],
        check=False, capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "requires --fixture-mode" in result.stderr


def test_build_stages_uses_exact_interpreters_models_and_independent_mmseqs(tmp_path: Path):
    config = _write_config(tmp_path)
    stages = {stage.name: stage for stage in build_stages(config, project_root=tmp_path)}
    normal = str((tmp_path / ".venv/bin/python").resolve())
    esm = str((tmp_path / ".venv-esm2/bin/python").resolve())
    dca = str((tmp_path / ".venv-dca/bin/python").resolve())

    assert stages["prepare"].argv[0] == normal
    assert stages["esm2-150m"].argv[0] == esm
    assert stages["esm2-650m"].argv[0] == esm
    assert stages["dca"].argv[0] == dca
    assert stages["analyze"].argv[0] == dca
    assert stages["esm2-150m"].argv[-2:] == (
        "--model", "esm2_t30_150M_UR50D",
    )
    assert stages["esm2-650m"].argv[-2:] == (
        "--model", "esm2_t33_650M_UR50D",
    )
    assert stages["mmseqs-uniref50"].argv[-2:] == ("--database", "uniref50")
    assert stages["mmseqs-uniref90"].argv[-2:] == ("--database", "uniref90")


def test_resume_is_forwarded_to_underlying_resume_contracts(tmp_path: Path):
    config = _write_config(tmp_path)
    stages = build_stages(config, project_root=tmp_path, resume=True)
    argv = {stage.name: stage.argv for stage in stages}
    for name in ("mmseqs-uniref50", "mmseqs-uniref90", "esm2-150m", "esm2-650m", "dca"):
        assert "--resume" in argv[name]
    for name in ("download-trrosetta", "download-uniref", "prepare", "analyze"):
        assert "--resume" not in argv[name]


def test_dry_run_renders_exact_argv_without_executing(tmp_path: Path, capsys):
    config = _write_config(tmp_path)

    def forbidden(_argv):
        raise AssertionError("dry-run executed a subprocess")

    result = run_pipeline(
        config,
        project_root=tmp_path,
        from_stage="esm2-150m",
        to_stage="esm2-150m",
        dry_run=True,
        command_runner=forbidden,
        run_preflight_checks=False,
    )
    stage = build_stages(config, project_root=tmp_path)[6]
    assert result == 0
    assert capsys.readouterr().out.strip() == render_argv(stage.argv)
    assert not (tmp_path / "manifests").exists()


def test_dry_run_preserves_an_existing_complete_manifest(tmp_path: Path, capsys):
    config = _write_config(tmp_path)
    manifest = tmp_path / "manifests/stages/prepare.json"
    manifest.parent.mkdir(parents=True)
    original = b'{"schema_version":1,"status":"complete"}\n'
    manifest.write_bytes(original)

    assert run_pipeline(
        config, project_root=tmp_path, from_stage="prepare", to_stage="prepare",
        dry_run=True, run_preflight_checks=False,
    ) == 0
    assert manifest.read_bytes() == original


def test_failed_stage_preserves_exit_code_and_stops_downstream(tmp_path: Path):
    config = _write_config(tmp_path)
    calls = []

    def fail_prepare(argv):
        calls.append(tuple(argv))
        return subprocess.CompletedProcess(argv, 23)

    result = run_pipeline(
        config,
        project_root=tmp_path,
        from_stage="prepare",
        to_stage="analyze",
        command_runner=fail_prepare,
        run_preflight_checks=False,
    )
    assert result == 23
    assert len(calls) == 1
    manifest = json.loads(
        (tmp_path / "manifests/stages/prepare.json").read_text()
    )
    assert manifest["status"] == "failed"
    assert manifest["exit_code"] == 23
    assert not (tmp_path / "manifests/stages/mmseqs-uniref50.json").exists()


def test_completed_manifest_records_reproducible_provenance(tmp_path: Path):
    config = _write_config(tmp_path)

    def complete(argv):
        output = tmp_path / "data/work/trrosetta/tables"
        output.mkdir(parents=True, exist_ok=True)
        for name in ("proteins.tsv", "structures.tsv", "msa_depth.tsv"):
            (output / name).write_text("protein_id\tstatus\tfailure_reason\np1\tok\t\n")
        return subprocess.CompletedProcess(argv, 0)

    assert run_pipeline(
        config,
        project_root=tmp_path,
        from_stage="prepare",
        to_stage="prepare",
        command_runner=complete,
        run_preflight_checks=False,
    ) == 0
    payload = json.loads(
        (tmp_path / "manifests/stages/prepare.json").read_text()
    )
    assert payload["schema_version"] == 1
    assert payload["stage"] == "prepare"
    assert payload["order"] == 3
    assert payload["status"] == "complete"
    assert payload["interpreter"] == str((tmp_path / ".venv/bin/python").resolve())
    assert payload["config"]["path"] == str(config.resolve())
    assert len(payload["config"]["sha256"]) == 64
    assert payload["started_at"].endswith("Z")
    assert payload["ended_at"].endswith("Z")
    assert payload["exit_code"] == 0
    assert payload["resume"] is False
    assert payload["dry_run"] is False
    assert len(payload["outputs"]) == 3
    assert all(len(record["sha256"]) == 64 for record in payload["outputs"])


def _initialize_git_repository(root: Path) -> str:
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "add", "."], check=True)
    subprocess.run(
        [
            "git", "-C", str(root),
            "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
            "commit", "-q", "-m", "fixture",
        ],
        check=True,
    )
    return subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()


def test_git_provenance_ignores_only_configured_runtime_roots(tmp_path: Path):
    repo = tmp_path / "repo"
    manifests = repo / "runtime/manifests"
    results = repo / "runtime/results"
    external = tmp_path / "nas/results"
    manifests.mkdir(parents=True)
    results.mkdir(parents=True)
    external.mkdir(parents=True)
    (repo / "source.py").write_text("VALUE = 1\n", encoding="utf-8")
    (manifests / "tracked.json").write_text("{}\n", encoding="utf-8")
    (results / "tracked.tsv").write_text("id\n", encoding="utf-8")
    revision = _initialize_git_repository(repo)

    (manifests / "tracked.json").write_text('{"status":"complete"}\n', encoding="utf-8")
    (results / "untracked.tsv").write_text("id\np1\n", encoding="utf-8")
    assert _git_provenance(repo, (manifests, results, external)) == {
        "revision": revision, "dirty": False,
    }
    assert _git_provenance(repo, (repo,))["dirty"] is True

    (repo / "source.py").write_text("VALUE = 2\n", encoding="utf-8")
    assert _git_provenance(repo, (manifests, results, external))["dirty"] is True
    (repo / "source.py").write_text("VALUE = 1\n", encoding="utf-8")
    (repo / "unrelated.py").write_text("VALUE = 3\n", encoding="utf-8")
    assert _git_provenance(repo, (manifests, results, external))["dirty"] is True


@pytest.mark.parametrize(
    ("runtime_name", "sibling_name"),
    [("*", "sibling.py"), ("?", "x"), ("[ab]", "a"), ("\\", "sibling.py")],
)
def test_git_provenance_treats_runtime_pathspec_as_literal(
    tmp_path: Path,
    runtime_name: str,
    sibling_name: str,
):
    repo = tmp_path / "repo"
    runtime = repo / "runtime" / runtime_name
    runtime.mkdir(parents=True)
    output = runtime / "output.json"
    sibling = repo / "runtime" / sibling_name
    output.write_text("{}\n", encoding="utf-8")
    sibling.write_text("VALUE = 1\n", encoding="utf-8")
    _initialize_git_repository(repo)

    output.write_text('{"status":"complete"}\n', encoding="utf-8")
    assert _git_provenance(repo, (runtime,))["dirty"] is False
    output.write_text("{}\n", encoding="utf-8")
    sibling.write_text("VALUE = 2\n", encoding="utf-8")
    assert _git_provenance(repo, (runtime,))["dirty"] is True


def test_preflight_provenance_handles_non_utf8_untracked_filename(tmp_path: Path):
    config = _write_config(tmp_path)
    _install_fake_runtimes(tmp_path)
    (tmp_path / "source.py").write_text("VALUE = 1\n", encoding="utf-8")
    revision = _initialize_git_repository(tmp_path)
    filename = os.fsencode(tmp_path) + b"/unrelated-\xff.py"
    descriptor = os.open(filename, os.O_WRONLY | os.O_CREAT, 0o644)
    os.write(descriptor, b"VALUE = 2\n")
    os.close(descriptor)

    assert run_preflight(
        config, project_root=tmp_path,
        from_stage="download-trrosetta", to_stage="download-uniref",
        command_runner=_successful_probe,
    ) == 0
    payload = json.loads((tmp_path / "manifests/preflight.json").read_text())
    assert payload["git"] == {"revision": revision, "dirty": True}


def test_stage_and_preflight_share_runtime_exclusion_policy(tmp_path: Path):
    config = _write_config(tmp_path)
    _install_fake_runtimes(tmp_path)
    (tmp_path / "source.py").write_text("VALUE = 1\n", encoding="utf-8")
    _initialize_git_repository(tmp_path)
    (tmp_path / "results/runtime.txt").parent.mkdir(parents=True)
    (tmp_path / "results/runtime.txt").write_text("generated\n", encoding="utf-8")

    assert run_preflight(
        config, project_root=tmp_path,
        from_stage="download-trrosetta", to_stage="download-uniref",
        command_runner=_successful_probe,
    ) == 0
    preflight = json.loads((tmp_path / "manifests/preflight.json").read_text())
    assert preflight["git"]["dirty"] is False

    def complete(_argv):
        tables = tmp_path / "data/work/trrosetta/tables"
        tables.mkdir(parents=True)
        for name in ("proteins.tsv", "structures.tsv", "msa_depth.tsv"):
            (tables / name).write_text(
                "protein_id\tstatus\tfailure_reason\np1\tok\t\n", encoding="utf-8"
            )
        return subprocess.CompletedProcess(_argv, 0)

    assert run_pipeline(
        config, project_root=tmp_path, from_stage="prepare", to_stage="prepare",
        command_runner=complete, run_preflight_checks=False,
    ) == 0
    stage = json.loads((tmp_path / "manifests/stages/prepare.json").read_text())
    assert stage["git"]["dirty"] is False

def _install_fake_runtimes(root: Path) -> None:
    for relative in (
        ".venv/bin/python", ".venv-esm2/bin/python", ".venv-dca/bin/python",
        "tools/mmseqs",
    ):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture executable\n", encoding="utf-8")
        path.chmod(0o755)


def _successful_probe(argv):
    if argv[-1] == "version":
        stdout = "8cc5ce367b5638c4306c2d7cfc652dd099a4643f\n"
    elif "devices=[" in argv[-1]:
        stdout = json.dumps({
            "available": True,
            "device_count": 1,
            "devices": [{
                "index": 0, "name": "fixture-gpu",
                "capability": [12, 0], "memory_bytes": 1024,
            }],
        })
    else:
        stdout = json.dumps({"python": "3.11.0", "modules": {}})
    return subprocess.CompletedProcess(argv, 0, stdout=stdout, stderr="")


def test_preflight_allows_sources_that_selected_download_stages_will_create(
    tmp_path: Path,
):
    config = _write_config(tmp_path)
    _install_fake_runtimes(tmp_path)

    assert required_paths_for_range(
        config, project_root=tmp_path, from_stage="download-trrosetta"
    ) == ()
    assert run_preflight(
        config,
        project_root=tmp_path,
        from_stage="download-trrosetta",
        to_stage="download-uniref",
        command_runner=_successful_probe,
    ) == 0
    payload = json.loads((tmp_path / "manifests/preflight.json").read_text())
    assert payload["status"] == "ok"
    assert payload["minimum_free_gib"] == 8.0
    assert payload["hardware"]["cuda"] is None
    assert all(check["ok"] for check in payload["checks"])


def test_preflight_requires_upstream_sources_when_starting_from_later_stage(
    tmp_path: Path,
):
    config = _write_config(tmp_path)
    _install_fake_runtimes(tmp_path)

    assert run_preflight(
        config,
        project_root=tmp_path,
        from_stage="prepare",
        to_stage="prepare",
        command_runner=_successful_probe,
    ) == 1
    payload = json.loads((tmp_path / "manifests/preflight.json").read_text())
    failed_sources = [
        check for check in payload["checks"]
        if check["name"] == "source-prerequisite" and not check["ok"]
    ]
    assert len(failed_sources) == 3
    assert payload["status"] == "failed"


@pytest.mark.parametrize(
    ("from_stage", "to_stage", "external_producers"),
    [
        ("prepare", "mmseqs-uniref50", {"download-trrosetta", "download-uniref"}),
        ("dca", "analyze", {"prepare", "mmseqs-uniref90", "esm2-650m"}),
    ],
)
def test_preflight_prerequisites_include_all_external_direct_producers(
    tmp_path: Path,
    from_stage: str,
    to_stage: str,
    external_producers: set[str],
):
    config = _write_config(tmp_path)
    stages = {
        stage.name: stage for stage in build_stages(config, project_root=tmp_path)
    }

    assert set(required_paths_for_range(
        config,
        project_root=tmp_path,
        from_stage=from_stage,
        to_stage=to_stage,
    )) == {
        output
        for name in external_producers
        for output in stages[name].outputs
    }


def _add_tar_member(archive: tarfile.TarFile, name: str, payload: bytes) -> None:
    member = tarfile.TarInfo(name)
    member.size = len(payload)
    archive.addfile(member, io.BytesIO(payload))


def _tar_payload(members: list[tuple[str, bytes]]) -> bytes:
    payload = io.BytesIO()
    with tarfile.open(fileobj=payload, mode="w") as archive:
        for name, content in members:
            _add_tar_member(archive, name, content)
    return payload.getvalue()


def _write_local_archives(root: Path) -> tuple[Path, Path]:
    fixture = Path(__file__).parent / "fixtures" / "trrosetta"
    source_root = root / "local-sources" / "trrosetta"
    source_root.mkdir(parents=True)
    with tarfile.open(source_root / "15051.tar.bz2", "w:bz2") as archive:
        _add_tar_member(archive, "15051.fasta", (fixture / "cohort.fasta").read_bytes())
    with tarfile.open(source_root / "pdb.tar.bz2", "w:bz2") as archive:
        for path in sorted((fixture / "pdb").glob("*.pdb")):
            _add_tar_member(archive, f"pdb/{path.name}", path.read_bytes())
    alphabet = "ARNDCQEGHILKMFPSTWYV-"
    with tarfile.open(source_root / "npz.tar.bz2", "w:bz2") as archive:
        for protein_id, sequence in (("protA", "ACDE"), ("protB", "GHIK"), ("protC", "LMNP")):
            payload = io.BytesIO()
            encoded = np.asarray(
                [[alphabet.index(residue) for residue in sequence]], dtype=np.uint8
            )
            np.savez_compressed(payload, msa=encoded)
            _add_tar_member(archive, f"npz/{protein_id}.npz", payload.getvalue())

    uniref = root / "local-sources" / "uniref.tar.gz"
    inner50 = _tar_payload([("release/uniref50/uniref50.fasta.gz", b">u50\nACDE\n")])
    inner90 = _tar_payload([("release/uniref90/uniref90.fasta.gz", b">u90\nGHIK\n")])
    with tarfile.open(uniref, "w:gz") as archive:
        _add_tar_member(archive, "uniref50.tar", inner50)
        _add_tar_member(archive, "uniref90.tar", inner90)
    return source_root, uniref


def _enable_fixture_config(config: Path, trro_sources: Path, uniref: Path) -> None:
    with config.open("a", encoding="utf-8") as handle:
        handle.write(
            "fixture:\n"
            "  enabled: true\n"
            f"  trrosetta_source_root: {trro_sources}\n"
            f"  uniref_archive: {uniref}\n"
            "  expected_count: 3\n"
        )


def _write_protocol_mmseqs(path: Path) -> None:
    version = json.loads(
        (Path(__file__).parents[1] / "configs/mmseqs-18-8cc5c.json").read_text()
    )["version"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(f'''\
        #!/usr/bin/env python3
        import pathlib
        import sys
        command = sys.argv[1]
        if command == "version":
            print({version!r})
        elif command == "createdb":
            source, database = pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])
            database.parent.mkdir(parents=True, exist_ok=True)
            database.write_text("db")
            pathlib.Path(str(database) + ".source").write_text(str(source))
            for suffix in (".dbtype", ".index", ".lookup", "_h", "_h.dbtype", "_h.index"):
                pathlib.Path(str(database) + suffix).write_text("fixture")
        elif command == "search":
            pathlib.Path(sys.argv[5]).mkdir(parents=True, exist_ok=True)
            pathlib.Path(sys.argv[4]).write_text("results")
        elif command == "convertalis":
            query_db = pathlib.Path(sys.argv[2])
            source = pathlib.Path(pathlib.Path(str(query_db) + ".source").read_text())
            identifiers = [line[1:].split()[0] for line in source.read_text().splitlines() if line.startswith(">")]
            output = pathlib.Path(sys.argv[5])
            output.write_text("".join(
                f"{{query}}\\ttarget-{{query}}\\t1e-20\\t80\\t42.5\\t4\\t1\\t4\\t4\\t1\\t4\\t4\\t1.0\\t1.0\\n"
                for query in identifiers
            ))
        else:
            raise SystemExit(f"unexpected mmseqs command: {{command}}")
    '''), encoding="utf-8")
    path.chmod(0o755)


class _ProductionFixtureRunner:
    def __init__(self, config: Path, project_root: Path, trro_sources: Path, uniref: Path):
        self.config = config
        self.project_root = project_root
        self.trro_sources = trro_sources
        self.uniref = uniref
        self.executed: list[str] = []
        self.process_boundaries: list[str] = []

    def __call__(self, argv):
        arguments = [str(value) for value in argv]
        stage = (
            "preflight"
            if arguments[1:3] == ["-m", "esmfold_experiment.pipeline"]
            else Path(arguments[1]).name
        )
        self.executed.append(stage)
        self.process_boundaries.append(stage)
        return subprocess.run(
            arguments,
            check=False,
            capture_output=True,
            text=True,
            cwd=self.project_root,
        )


def test_three_protein_fixture_executes_all_ten_production_stages(tmp_path: Path):
    config = _write_config(tmp_path)
    project_root = Path(__file__).parents[1].resolve()
    trro_sources, uniref = _write_local_archives(tmp_path)
    _enable_fixture_config(config, trro_sources, uniref)
    _write_protocol_mmseqs(tmp_path / "tools/mmseqs")
    runner = _ProductionFixtureRunner(config, project_root, trro_sources, uniref)

    assert run_pipeline(
        config,
        project_root=project_root,
        command_runner=runner,
    ) == 0
    assert runner.executed == [
        "preflight", "download_data.py", "download_data.py", "prepare_trrosetta.py",
        "run_mmseqs.py", "run_mmseqs.py", "run_esm2.py", "run_esm2.py",
        "run_dca.py", "analyze_results.py",
    ]
    assert len(runner.process_boundaries) == 10

    for stage in EXPECTED_STAGES:
        manifest = json.loads(
            (tmp_path / "manifests/stages" / f"{stage}.json").read_text()
        )
        assert manifest["status"] == "complete"
        assert manifest["schema_version"] == 1
        assert manifest["stage"] == stage
    assert all((tmp_path / "data/raw/trrosetta" / name).is_file() for name in (
        "15051.tar.bz2", "pdb.tar.bz2", "npz.tar.bz2",
    ))
    assert all((tmp_path / "data/raw/uniref" / name).is_file() for name in (
        "uniref50.fasta.gz", "uniref90.fasta.gz",
    ))
    preflight = json.loads((tmp_path / "manifests/preflight.json").read_text())
    assert {"schema_version", "status", "checks", "scope", "argv"} <= preflight.keys()
    preflight_stage = json.loads(
        (tmp_path / "manifests/stages/preflight.json").read_text()
    )
    assert preflight["argv"] == preflight_stage["argv"]
    proteins = pd.read_csv(
        tmp_path / "data/work/trrosetta/tables/proteins.tsv", sep="\t"
    )
    assert len(proteins) == 3
    assert proteins["protein_id"].is_unique
    for name in ("structures.tsv", "msa_depth.tsv"):
        rows = pd.read_csv(tmp_path / "data/work/trrosetta/tables" / name, sep="\t")
        assert len(rows) == 3
        assert rows["protein_id"].is_unique
        assert {"protein_id", "status", "failure_reason"} <= set(rows.columns)
    for database in ("uniref50", "uniref90"):
        summary = pd.read_csv(tmp_path / "data/work/mmseqs" / database / "summary.tsv", sep="\t")
        assert len(summary) == 3
        assert summary["query"].is_unique
    combined = pd.read_csv(tmp_path / "results/final/mmseqs_similarity.tsv", sep="\t")
    assert len(combined) == 3
    assert combined["query"].is_unique
    esm_rows = [json.loads(line) for line in (
        tmp_path / "results/generated/esm2_metrics.jsonl"
    ).read_text().splitlines()]
    assert len(esm_rows) == 6
    assert all(row["status"] == "ok" for row in esm_rows)
    dca_rows = [json.loads(line) for line in (
        tmp_path / "results/generated/dca_metrics.jsonl"
    ).read_text().splitlines()]
    assert len(dca_rows) == 3
    assert {row["protein_id"] for row in dca_rows} == {"protA", "protB", "protC"}
    pairs = pd.read_csv(tmp_path / "results/final/model_pairs.tsv", sep="\t")
    assert len(pairs) == 6
    assert pairs[["protein_id", "model_name"]].drop_duplicates().shape[0] == 6
    stages = build_stages(config, project_root=project_root)
    for stage in stages:
        assert validate_stage_manifest(
            stage, tmp_path / "manifests/stages" / f"{stage.name}.json",
            config, stages,
        )
    plots = sorted((tmp_path / "results/final/plots").glob("*.png"))
    assert len(plots) == 4
    assert all(path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n") for path in plots)


def test_stage_interpreters_preserve_repo_local_venv_paths_when_symlinked(
    tmp_path: Path,
):
    config = _write_config(tmp_path)
    target = Path("/usr/bin/python3")
    for environment in (".venv", ".venv-esm2", ".venv-dca"):
        interpreter = tmp_path / environment / "bin/python"
        interpreter.parent.mkdir(parents=True)
        interpreter.symlink_to(target)

    stages = {stage.name: stage for stage in build_stages(config, project_root=tmp_path)}
    assert stages["prepare"].interpreter == str(tmp_path / ".venv/bin/python")
    assert stages["esm2-150m"].interpreter == str(tmp_path / ".venv-esm2/bin/python")
    assert stages["dca"].interpreter == str(tmp_path / ".venv-dca/bin/python")
    assert stages["analyze"].interpreter == str(tmp_path / ".venv-dca/bin/python")


def test_preflight_download_range_does_not_probe_mmseqs_cuda_or_special_envs(
    tmp_path: Path,
):
    config = _write_config(tmp_path)
    _install_fake_runtimes(tmp_path)
    calls = []

    def probe(argv):
        calls.append(tuple(argv))
        return _successful_probe(argv)

    assert run_preflight(
        config, project_root=tmp_path,
        from_stage="download-trrosetta", to_stage="download-trrosetta",
        command_runner=probe,
    ) == 0
    flattened = "\n".join(" ".join(call) for call in calls)
    assert "tools/mmseqs version" not in flattened
    assert ".venv-esm2" not in flattened
    assert ".venv-dca" not in flattened


def test_preflight_analysis_range_uses_only_dca_runtime_and_exact_scope_manifest(
    tmp_path: Path,
):
    config = _write_config(tmp_path)
    _install_fake_runtimes(tmp_path)
    for stage in build_stages(config, project_root=tmp_path)[1:9]:
        for output in stage.outputs:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text("fixture\n", encoding="utf-8")
    calls = []

    def probe(argv):
        calls.append(tuple(argv))
        return _successful_probe(argv)

    assert run_preflight(
        config, project_root=tmp_path, from_stage="analyze", to_stage="analyze",
        command_runner=probe,
    ) == 0
    flattened = "\n".join(" ".join(call) for call in calls)
    assert ".venv-dca/bin/python" in flattened
    assert ".venv-esm2" not in flattened
    assert "tools/mmseqs version" not in flattened
    payload = json.loads((tmp_path / "manifests/preflight.json").read_text())
    assert payload["selected_stages"] == ["analyze"]
    assert payload["scope"] == {
        "python_environments": ["general", "dca"],
        "mmseqs": False,
        "cuda": False,
    }
    assert payload["argv"][-4:] == [
        "--from-stage", "analyze", "--to-stage", "analyze",
    ]


def test_completed_manifest_rejects_tampered_output_and_noncomplete_status(
    tmp_path: Path,
):
    config = _write_config(tmp_path)

    def complete(argv):
        tables = tmp_path / "data/work/trrosetta/tables"
        tables.mkdir(parents=True, exist_ok=True)
        for name in ("proteins.tsv", "structures.tsv", "msa_depth.tsv"):
            (tables / name).write_text(
                "protein_id\tstatus\tfailure_reason\np1\tok\t\n", encoding="utf-8"
            )
        return subprocess.CompletedProcess(argv, 0)

    assert run_pipeline(
        config, project_root=tmp_path, from_stage="prepare", to_stage="prepare",
        command_runner=complete, run_preflight_checks=False,
    ) == 0
    stage = build_stages(config, project_root=tmp_path)[3]
    manifest = tmp_path / "manifests/stages/prepare.json"
    assert validate_stage_manifest(stage, manifest, config)

    original_output = stage.outputs[0].read_bytes()
    stage.outputs[0].write_text("tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="digest"):
        validate_stage_manifest(stage, manifest, config)

    stage.outputs[0].write_bytes(original_output)
    payload = json.loads(manifest.read_text())
    decoy = tmp_path / "decoy.tsv"
    decoy.write_text("decoy\n", encoding="utf-8")
    payload["outputs"][0] = {
        "path": str(decoy), "size": decoy.stat().st_size,
        "sha256": hashlib.sha256(decoy.read_bytes()).hexdigest(),
    }
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="expected outputs"):
        validate_stage_manifest(stage, manifest, config)

    payload = json.loads(manifest.read_text())
    payload["status"] = "running"
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="complete"):
        validate_stage_manifest(stage, manifest, config)


def test_downstream_and_resume_reject_tampered_or_incomplete_producer_manifests(
    tmp_path: Path,
):
    config = _write_config(tmp_path)
    project_root = Path(__file__).parents[1].resolve()
    trro_sources, uniref = _write_local_archives(tmp_path)
    _enable_fixture_config(config, trro_sources, uniref)
    _write_protocol_mmseqs(tmp_path / "tools/mmseqs")
    runner = _ProductionFixtureRunner(config, project_root, trro_sources, uniref)
    assert run_pipeline(
        config, project_root=project_root, run_preflight_checks=False,
        command_runner=runner,
    ) == 0

    def forbidden(_argv):
        raise AssertionError("invalid producer state executed a downstream stage")

    summary = tmp_path / "data/work/mmseqs/uniref90/summary.tsv"
    original = summary.read_bytes()
    summary.write_bytes(original + b"tampered\n")
    assert run_pipeline(
        config, project_root=project_root, from_stage="analyze", to_stage="analyze",
        command_runner=forbidden, run_preflight_checks=True,
    ) == 2
    summary.write_bytes(original)

    store = tmp_path / "results/generated/esm2_metrics.jsonl.records"
    record = next(
        path for path in store.glob("*.json")
        if json.loads(path.read_text()).get("model_name") == "esm2_t33_650M_UR50D"
    )
    original_record = record.read_bytes()
    record.write_text("{}\n", encoding="utf-8")
    assert run_pipeline(
        config, project_root=project_root, from_stage="analyze", to_stage="analyze",
        command_runner=forbidden, run_preflight_checks=True,
    ) == 2

    record.write_bytes(original_record)

    stages = {stage.name: stage for stage in build_stages(config, project_root=project_root)}
    mixed_ranges = (
        ("prepare", "mmseqs-uniref50", ("download-trrosetta", "download-uniref")),
        ("dca", "analyze", ("prepare", "mmseqs-uniref90", "esm2-650m")),
    )
    for from_stage, to_stage, producer_names in mixed_ranges:
        for producer_name in producer_names:
            output = stages[producer_name].outputs[0]
            original = output.read_bytes()
            output.write_bytes(original + b"tampered\n")
            assert run_pipeline(
                config, project_root=project_root,
                from_stage=from_stage, to_stage=to_stage,
                command_runner=forbidden, run_preflight_checks=True,
            ) == 2
            output.write_bytes(original)


def test_resume_reexecutes_failed_stage_and_downstream(tmp_path: Path):
    config = _write_config(tmp_path)
    calls = []

    def runner(argv):
        stage = Path(argv[1]).name
        calls.append(stage)
        if stage == "prepare_trrosetta.py":
            tables = tmp_path / "data/work/trrosetta/tables"
            tables.mkdir(parents=True, exist_ok=True)
            for name in ("proteins.tsv", "structures.tsv", "msa_depth.tsv"):
                (tables / name).write_text(
                    "protein_id\tstatus\tfailure_reason\np1\tok\t\n", encoding="utf-8"
                )
            return subprocess.CompletedProcess(argv, 7 if calls.count(stage) == 1 else 0)
        if stage == "run_mmseqs.py":
            summary = tmp_path / "data/work/mmseqs/uniref50/summary.tsv"
            summary.parent.mkdir(parents=True, exist_ok=True)
            summary.write_text(
                "query\tstatus\thit_count\tmax_identity_primary\tmax_identity_all\tselected_target\tselected_identity\tselected_qcov\tselected_tcov\tselected_alnlen\tselected_evalue\tselected_bits\n"
                "p1\thit\t1\t0.4\t0.4\tt1\t0.4\t1.0\t1.0\t4\t1e-10\t20\n",
                encoding="utf-8",
            )
        return subprocess.CompletedProcess(argv, 0)

    assert run_pipeline(
        config, project_root=tmp_path, from_stage="prepare", to_stage="mmseqs-uniref50",
        command_runner=runner, run_preflight_checks=False,
    ) == 7
    assert run_pipeline(
        config, project_root=tmp_path, from_stage="prepare", to_stage="mmseqs-uniref50",
        resume=True, command_runner=runner, run_preflight_checks=False,
    ) == 0
    assert calls.count("prepare_trrosetta.py") == 2
    assert calls.count("run_mmseqs.py") == 1


def test_successful_process_with_invalid_outputs_is_failed_not_complete(tmp_path: Path):
    config = _write_config(tmp_path)

    def invalid_prepare(argv):
        tables = tmp_path / "data/work/trrosetta/tables"
        tables.mkdir(parents=True)
        (tables / "proteins.tsv").write_text(
            "protein_id\tstatus\tfailure_reason\np1\tok\t\n", encoding="utf-8"
        )
        (tables / "structures.tsv").write_text(
            "protein_id\tstatus\tfailure_reason\np2\tok\t\n", encoding="utf-8"
        )
        (tables / "msa_depth.tsv").write_text(
            "protein_id\tstatus\tfailure_reason\np1\tok\t\n", encoding="utf-8"
        )
        return subprocess.CompletedProcess(argv, 0)

    assert run_pipeline(
        config, project_root=tmp_path, from_stage="prepare", to_stage="prepare",
        command_runner=invalid_prepare, run_preflight_checks=False,
    ) != 0
    manifest = json.loads((tmp_path / "manifests/stages/prepare.json").read_text())
    assert manifest["status"] == "failed"
    assert manifest["exit_code"] != 0
    assert "cohort" in manifest["error"]


def test_esm_manifest_rejects_extra_protein_and_650_combined_mismatch(tmp_path: Path):
    config = _write_config(tmp_path)
    project_root = Path(__file__).parents[1].resolve()
    trro_sources, uniref = _write_local_archives(tmp_path)
    _enable_fixture_config(config, trro_sources, uniref)
    _write_protocol_mmseqs(tmp_path / "tools/mmseqs")
    runner = _ProductionFixtureRunner(config, project_root, trro_sources, uniref)
    assert run_pipeline(
        config, project_root=project_root, run_preflight_checks=False,
        command_runner=runner,
    ) == 0
    stages = build_stages(config, project_root=project_root)
    stage150, stage650 = stages[6], stages[7]
    store = tmp_path / "results/generated/esm2_metrics.jsonl.records"
    sample = next(
        json.loads(path.read_text()) for path in store.glob("*.json")
        if json.loads(path.read_text()).get("model_name") == "esm2_t30_150M_UR50D"
    )
    sample["protein_id"] = "extra"
    (store / "extra-150.json").write_text(json.dumps(sample), encoding="utf-8")
    with pytest.raises(ValueError, match="record digest|protein set"):
        validate_stage_manifest(
            stage150, tmp_path / "manifests/stages/esm2-150m.json", config, stages
        )
    (store / "extra-150.json").unlink()
    combined = tmp_path / "results/generated/esm2_metrics.jsonl"
    combined.write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="combined ESM"):
        validate_stage_manifest(
            stage650, tmp_path / "manifests/stages/esm2-650m.json", config, stages
        )


def test_analysis_only_validates_dag_without_deleted_raw_inputs(tmp_path: Path):
    config = _write_config(tmp_path)
    project_root = Path(__file__).parents[1].resolve()
    trro_sources, uniref = _write_local_archives(tmp_path)
    _enable_fixture_config(config, trro_sources, uniref)
    _write_protocol_mmseqs(tmp_path / "tools/mmseqs")
    runner = _ProductionFixtureRunner(config, project_root, trro_sources, uniref)
    assert run_pipeline(
        config, project_root=project_root, run_preflight_checks=False,
        command_runner=runner,
    ) == 0
    for raw in (tmp_path / "data/raw").rglob("*"):
        if raw.is_file():
            raw.unlink()
    assert run_pipeline(
        config, project_root=project_root, from_stage="analyze", to_stage="analyze",
        command_runner=runner, run_preflight_checks=True,
    ) == 0


def test_preflight_stage_argv_includes_runtime_range_in_dry_run(tmp_path: Path, capsys):
    config = _write_config(tmp_path)
    assert run_pipeline(
        config, project_root=tmp_path, from_stage="preflight", to_stage="prepare",
        dry_run=True,
    ) == 0
    first = capsys.readouterr().out.splitlines()[0]
    assert "--from-stage preflight --to-stage prepare" in first



@pytest.mark.parametrize(
    ("script_name", "arguments"),
    [
        ("download_data.py", ["--config", "missing.yaml", "--dataset", "trrosetta",
                              "--trrosetta-source-root", "/tmp/fixture"]),
        ("run_dca.py", ["--msa-depth", "missing.tsv", "--work-root", "/tmp/work",
                        "--output", "/tmp/out.jsonl", "--backend", "deterministic-fixture"]),
    ],
)
def test_fixture_only_cli_options_require_explicit_fixture_mode(
    script_name: str, arguments: list[str],
):
    script = Path(__file__).parents[1] / "scripts" / script_name
    result = subprocess.run(
        [sys.executable, str(script), *arguments],
        check=False, capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "requires --fixture-mode" in result.stderr
