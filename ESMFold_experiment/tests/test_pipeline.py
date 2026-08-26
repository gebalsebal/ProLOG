import json
import subprocess
import textwrap
from pathlib import Path

import pytest

from esmfold_experiment.pipeline import (
    STAGE_NAMES,
    build_stages,
    render_argv,
    required_paths_for_range,
    run_preflight,
    run_pipeline,
    select_stages,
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
    manifest = json.loads(
        (tmp_path / "manifests/stages/esm2-150m.json").read_text()
    )
    assert manifest["status"] == "dry-run"
    assert manifest["dry_run"] is True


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


def _write_fixture_backend(path: Path) -> None:
    path.write_text(textwrap.dedent(r'''
        #!/usr/bin/python3
        import json
        import sys
        from pathlib import Path

        root = Path(__file__).resolve().parents[2]
        data = root / "data"
        results = root / "results"
        manifests = root / "manifests"
        args = sys.argv[1:]

        def option(name):
            return Path(args[args.index(name) + 1])

        def write(path, content):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")

        if args[:2] == ["-m", "esmfold_experiment.pipeline"]:
            write(manifests / "preflight.json", json.dumps({
                "schema_version": 1, "status": "ok", "checks": []
            }) + "\n")
        elif Path(args[0]).name == "download_data.py":
            dataset = args[args.index("--dataset") + 1]
            if dataset == "trrosetta":
                for name in ("15051.tar.bz2", "pdb.tar.bz2", "npz.tar.bz2"):
                    write(data / "raw/trrosetta" / name, "fixture\n")
            else:
                for name in ("uniref50.fasta.gz", "uniref90.fasta.gz"):
                    write(data / "raw/uniref" / name, "fixture\n")
        elif Path(args[0]).name == "prepare_trrosetta.py":
            tables = data / "work/trrosetta/tables"
            ids = ("p1", "p2", "p3")
            write(tables / "proteins.tsv", "protein_id\tsequence\tstatus\tfailure_reason\n" +
                  "".join(f"{p}\tACDE\tok\t\n" for p in ids))
            write(tables / "structures.tsv", "protein_id\tartifact_path\tstatus\tfailure_reason\n" +
                  "".join(f"{p}\t{root}/{p}.npz\tok\t\n" for p in ids))
            write(tables / "msa_depth.tsv", "protein_id\tneff\tnormalized_a3m_path\tstatus\tfailure_reason\n" +
                  "".join(f"{p}\t40\t{root}/{p}.a3m\tok\t\n" for p in ids))
        elif Path(args[0]).name == "run_mmseqs.py":
            database = args[args.index("--database") + 1]
            summary = data / "work/mmseqs" / database / "summary.tsv"
            write(summary, "query\thit_count\tmax_identity_primary\tstatus\n" +
                  "".join(f"p{i}\t{i}\t0.{i}\thit\n" for i in range(1, 4)))
            if database == "uniref90":
                write(option("--output"),
                      "query\tuniref50_hit_count\tuniref90_hit_count\tstrict_proxy_ood\n" +
                      "p1\t1\t1\tFalse\np2\t2\t2\tFalse\np3\t3\t3\tTrue\n")
        elif Path(args[0]).name == "run_esm2.py":
            output = option("--output")
            model = args[args.index("--model") + 1]
            old = output.read_text() if output.exists() else ""
            rows = "".join(json.dumps({
                "protein_id": p, "model_name": model,
                "pseudo_perplexity": 2.0, "long_range_p_at_l": 0.5,
                "status": "ok", "failure_reason": "",
            }) + "\n" for p in ("p1", "p2", "p3"))
            write(output, old + rows)
        elif Path(args[0]).name == "run_dca.py":
            write(option("--output"), "".join(json.dumps({
                "protein_id": p, "status": "ok", "failure_reason": ""
            }) + "\n" for p in ("p1", "p2", "p3")))
        elif Path(args[0]).name == "analyze_results.py":
            output = option("--output-dir")
            write(output / "protein_metrics.tsv", "protein_id\tstatus\tfailure_reason\n" +
                  "p1\tok\t\np2\tok\t\np3\tok\t\n")
            pairs = "protein_id\tmodel_name\tpseudo_perplexity\tlong_range_p_at_l\tstatus\tfailure_reason\n"
            for model in ("esm2_t30_150M_UR50D", "esm2_t33_650M_UR50D"):
                for p in ("p1", "p2", "p3"):
                    pairs += f"{p}\t{model}\t2.0\t0.5\tok\t\n"
            write(output / "model_pairs.tsv", pairs)
            write(output / "plot_source.tsv", pairs)
            write(output / "candidates.tsv", "protein_id\tmodel_name\tstatus\tfailure_reason\n")
            for view in ("log_hit_count", "max_identity_primary", "sequence_ood", "evolutionary_signal_ood"):
                target = output / "plots" / f"ppl_vs_p_at_l__{view}.png"
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b"\x89PNG\r\n\x1a\nfixture")
        else:
            raise SystemExit(f"unexpected fixture argv: {args}")
    ''').lstrip(), encoding="utf-8")
    path.chmod(0o755)


def test_three_protein_fixture_executes_all_ten_stage_subprocesses(tmp_path: Path):
    config = _write_config(tmp_path)
    for relative in (
        ".venv/bin/python", ".venv-esm2/bin/python", ".venv-dca/bin/python",
    ):
        backend = tmp_path / relative
        backend.parent.mkdir(parents=True, exist_ok=True)
        _write_fixture_backend(backend)

    assert run_pipeline(
        config,
        project_root=tmp_path,
        run_preflight_checks=False,
    ) == 0

    for stage in EXPECTED_STAGES:
        manifest = json.loads(
            (tmp_path / "manifests/stages" / f"{stage}.json").read_text()
        )
        assert manifest["status"] == "complete"
        assert manifest["schema_version"] == 1
        assert manifest["stage"] == stage
    proteins = (tmp_path / "data/work/trrosetta/tables/proteins.tsv").read_text()
    assert proteins.splitlines()[0] == "protein_id\tsequence\tstatus\tfailure_reason"
    pairs = (tmp_path / "results/final/model_pairs.tsv").read_text().splitlines()
    assert len(pairs) == 7
    assert pairs[0].split("\t") == [
        "protein_id", "model_name", "pseudo_perplexity",
        "long_range_p_at_l", "status", "failure_reason",
    ]
    esm_rows = [json.loads(line) for line in (
        tmp_path / "results/generated/esm2_metrics.jsonl"
    ).read_text().splitlines()]
    assert len(esm_rows) == 6
    assert all({"protein_id", "model_name", "status", "failure_reason"} <= row.keys()
               for row in esm_rows)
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
