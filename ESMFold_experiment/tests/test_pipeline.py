import hashlib
import io
import json
import runpy
import subprocess
import sys
import tarfile
import textwrap
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest

import esmfold_experiment.dca as dca_module
import esmfold_experiment.sources as source_definitions
from esmfold_experiment.dca import _run_dca_record_for_test
from esmfold_experiment.sources import Source

from esmfold_experiment.pipeline import (
    STAGE_NAMES,
    build_stages,
    render_argv,
    required_paths_for_range,
    run_preflight,
    run_pipeline,
    select_stages,
    validate_stage_manifest,
)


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
    assert len(failed_sources) == 5
    assert payload["status"] == "failed"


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

    def __call__(self, argv):
        arguments = [str(value) for value in argv]
        if arguments[1:3] == ["-m", "esmfold_experiment.pipeline"]:
            self.executed.append("preflight")
            return subprocess.CompletedProcess(
                arguments,
                run_preflight(
                    self.config,
                    project_root=self.project_root,
                    command_runner=_successful_probe,
                ),
            )
        script = Path(arguments[1]).name
        self.executed.append(script)
        if script == "download_data.py" and arguments[-1] == "trrosetta":
            local_sources = tuple(
                Source(
                    name=path.name,
                    url=path.resolve().as_uri(),
                    expected_bytes=path.stat().st_size,
                )
                for path in sorted(self.trro_sources.iterdir())
            )
            with mock.patch.object(source_definitions, "TRROSETTA_SOURCES", local_sources):
                with mock.patch.object(sys, "argv", arguments[1:]):
                    runpy.run_path(arguments[1], run_name="__main__")
            return subprocess.CompletedProcess(arguments, 0)
        if script == "download_data.py":
            payload = self.uniref.read_bytes()
            arguments.extend([
                "--source-url", self.uniref.resolve().as_uri(),
                "--expected-bytes", str(len(payload)),
                "--checksum-algorithm", "sha256",
                "--checksum", hashlib.sha256(payload).hexdigest(),
            ])
        elif script == "prepare_trrosetta.py":
            arguments.extend(["--fixture-mode", "--expected-count", "3"])
        elif script == "run_esm2.py":
            arguments.extend([
                "--device", "cpu", "--fixture-mode",
                "--backend", "deterministic-fixture",
            ])
        elif script == "run_dca.py":
            def fixture_record(**kwargs):
                kwargs.pop("adapter")
                return _run_dca_record_for_test(
                    **kwargs,
                    score_function=lambda msa, run_name: np.zeros(
                        (msa.shape[1], msa.shape[1]), dtype=np.float64
                    ),
                    alignment_path_function=lambda protein_id: Path(
                        arguments[arguments.index("--work-root") + 1]
                    ) / f"{protein_id}.a3m",
                )

            class FixtureAdapter:
                def __init__(self, **_kwargs):
                    pass

            with mock.patch.object(dca_module, "PydcaMfDcaAdapter", FixtureAdapter), mock.patch.object(
                dca_module, "run_dca_record", fixture_record
            ), mock.patch.object(sys, "argv", arguments[1:]):
                runpy.run_path(arguments[1], run_name="__main__")
            return subprocess.CompletedProcess(arguments, 0)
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
    _write_protocol_mmseqs(tmp_path / "tools/mmseqs")
    runner = _ProductionFixtureRunner(config, project_root, trro_sources, uniref)

    assert run_pipeline(
        config,
        project_root=project_root,
        run_preflight_checks=False,
        command_runner=runner,
    ) == 0
    assert runner.executed == [
        "preflight", "download_data.py", "download_data.py", "prepare_trrosetta.py",
        "run_mmseqs.py", "run_mmseqs.py", "run_esm2.py", "run_esm2.py",
        "run_dca.py", "analyze_results.py",
    ]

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
    _write_protocol_mmseqs(tmp_path / "tools/mmseqs")
    runner = _ProductionFixtureRunner(config, project_root, trro_sources, uniref)
    assert run_pipeline(
        config, project_root=project_root, run_preflight_checks=False,
        command_runner=runner,
    ) == 0

    def forbidden(_argv):
        raise AssertionError("invalid producer state executed a downstream stage")

    summary = tmp_path / "data/work/mmseqs/uniref50/summary.tsv"
    original = summary.read_bytes()
    summary.write_bytes(original + b"tampered\n")
    assert run_pipeline(
        config, project_root=project_root, from_stage="analyze", to_stage="analyze",
        command_runner=forbidden, run_preflight_checks=True,
    ) == 2
    summary.write_bytes(original)

    record = next((tmp_path / "results/generated/esm2_metrics.jsonl.records").glob("*.json"))
    record.write_text("{}\n", encoding="utf-8")
    assert run_pipeline(
        config, project_root=project_root, resume=True,
        command_runner=forbidden, run_preflight_checks=True,
    ) == 2
