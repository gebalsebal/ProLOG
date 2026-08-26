import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

import pandas as pd
import pytest

from esmfold_experiment.mmseqs import (
    MMSEQS_COLUMNS,
    SimilarityThresholds,
    batch_is_complete,
    classify_proxy_ood,
    parse_mmseqs_tsv,
    run_mmseqs_command,
    summarize_hits,
    write_batch_manifest,
)


THRESHOLDS = SimilarityThresholds(
    identity=0.30,
    primary_coverage=0.80,
    coverage_thresholds=(0.50, 0.70, 0.80, 0.90),
    evalue=1.0,
)


def _hits(*rows: tuple[object, ...]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=MMSEQS_COLUMNS)


def test_parse_empty_mmseqs_tsv_has_typed_schema(tmp_path: Path) -> None:
    path = tmp_path / "empty.tsv"
    path.write_text("", encoding="utf-8")

    hits = parse_mmseqs_tsv(path)

    assert list(hits.columns) == list(MMSEQS_COLUMNS)
    assert hits.empty
    assert hits["query"].dtype == object
    assert hits["pident"].dtype.kind == "f"


def test_parse_normalizes_percent_identity_once_and_preserves_coverages(
    tmp_path: Path,
) -> None:
    path = tmp_path / "hits.tsv"
    path.write_text(
        "q1\tt1\t1e-20\t80\t42.5\t85\t1\t85\t100\t2\t86\t120\t0.85\t0.708333\n",
        encoding="utf-8",
    )

    hits = parse_mmseqs_tsv(path)

    assert hits.loc[0, "pident"] == pytest.approx(0.425)
    assert hits.loc[0, "qcov"] == pytest.approx(0.85)
    assert hits.loc[0, "tcov"] == pytest.approx(0.708333)
    summary = summarize_hits(hits, THRESHOLDS)
    assert summary.loc[0, "max_identity_all"] == pytest.approx(0.425)


def test_summarize_filters_evalue_strictly_below_one_and_deduplicates_targets() -> None:
    hits = _hits(
        ("q1", "duplicate", 1e-4, 50.0, 0.35, 80, 1, 80, 100, 1, 80, 100, 0.80, 0.80),
        ("q1", "duplicate", 1e-6, 60.0, 0.40, 85, 1, 85, 100, 1, 85, 100, 0.85, 0.85),
        ("q1", "boundary", 1.0, 100.0, 0.99, 100, 1, 100, 100, 1, 100, 100, 1.0, 1.0),
    )

    summary = summarize_hits(hits, THRESHOLDS)

    assert summary.loc[0, "hit_count"] == 1
    assert summary.loc[0, "max_identity_all"] == pytest.approx(0.40)
    assert summary.loc[0, "selected_target"] == "duplicate"
    assert summary.loc[0, "selected_evalue"] == pytest.approx(1e-6)


def test_summarize_keeps_all_hit_max_separate_from_four_coverage_maxima() -> None:
    hits = _hits(
        ("q1", "short", 1e-30, 100.0, 0.90, 40, 1, 40, 100, 1, 40, 100, 0.40, 0.40),
        ("q1", "half", 1e-20, 90.0, 0.70, 50, 1, 50, 100, 1, 50, 100, 0.50, 0.50),
        ("q1", "seventy", 1e-15, 80.0, 0.60, 70, 1, 70, 100, 1, 70, 100, 0.70, 0.70),
        ("q1", "eighty", 1e-10, 70.0, 0.50, 80, 1, 80, 100, 1, 80, 100, 0.80, 0.80),
        ("q1", "ninety", 1e-5, 60.0, 0.40, 90, 1, 90, 100, 1, 90, 100, 0.90, 0.90),
    )

    summary = summarize_hits(hits, THRESHOLDS)

    assert summary.loc[0, "max_identity_all"] == pytest.approx(0.90)
    assert summary.loc[0, "max_identity_qcov_0_5"] == pytest.approx(0.70)
    assert summary.loc[0, "max_identity_qcov_0_7"] == pytest.approx(0.60)
    assert summary.loc[0, "max_identity_qcov_0_8"] == pytest.approx(0.50)
    assert summary.loc[0, "max_identity_qcov_0_9"] == pytest.approx(0.40)
    assert summary.loc[0, "selected_target"] == "eighty"
    assert summary.loc[0, "selected_qcov"] == pytest.approx(0.80)
    assert summary.loc[0, "selected_tcov"] == pytest.approx(0.80)
    assert summary.loc[0, "selected_alnlen"] == 80
    assert summary.loc[0, "selected_bits"] == pytest.approx(70.0)


def test_summarize_uses_deterministic_ties_for_primary_selected_hit() -> None:
    hits = _hits(
        ("q1", "zeta", 1e-8, 60.0, 0.45, 90, 1, 90, 100, 1, 90, 100, 0.90, 0.90),
        ("q1", "alpha", 1e-10, 70.0, 0.45, 85, 1, 85, 100, 1, 85, 100, 0.85, 0.85),
    )

    summary = summarize_hits(hits, THRESHOLDS)

    assert summary.loc[0, "selected_target"] == "zeta"


@pytest.mark.parametrize(
    ("uniref50_identity", "uniref90_identity", "expected"),
    [
        (0.31, None, False),
        (None, 0.31, False),
        (None, None, True),
    ],
)
def test_classify_proxy_ood_requires_absence_in_both_databases(
    uniref50_identity: Optional[float],
    uniref90_identity: Optional[float],
    expected: bool,
) -> None:
    labels = classify_proxy_ood(
        {"status": "hit" if uniref50_identity is not None else "no_primary_hit", "max_identity_primary": uniref50_identity},
        {"status": "hit" if uniref90_identity is not None else "no_primary_hit", "max_identity_primary": uniref90_identity},
        identity_threshold=0.30,
    )

    assert labels.strict_proxy_ood is expected
    assert labels.uniref50_status in {"hit", "no_primary_hit"}
    assert labels.uniref90_status in {"hit", "no_primary_hit"}


def test_classify_proxy_ood_ignores_short_high_identity_alignment() -> None:
    labels = classify_proxy_ood(
        {"status": "no_primary_hit", "max_identity_primary": None, "max_identity_all": 0.95},
        {"status": "no_valid_hit", "max_identity_primary": None, "max_identity_all": None},
        identity_threshold=0.30,
    )

    assert labels.strict_proxy_ood is True
    assert labels.uniref50_max_identity_all == pytest.approx(0.95)


def test_run_mmseqs_command_passes_arguments_without_shell_interpretation(
    tmp_path: Path,
) -> None:
    executable = tmp_path / "fake-mmseqs"
    argument_log = tmp_path / "argv.json"
    executable.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        f"json.dump(sys.argv[1:], open({str(argument_log)!r}, 'w'))\n",
        encoding="utf-8",
    )
    executable.chmod(0o755)
    injected = f"x;touch {tmp_path / 'should-not-exist'}"

    run_mmseqs_command(executable, ["createdb", injected, "query-db"])

    assert json.loads(argument_log.read_text(encoding="utf-8")) == [
        "createdb",
        injected,
        "query-db",
    ]
    assert not (tmp_path / "should-not-exist").exists()


def test_batch_resume_requires_complete_manifest_and_verified_artifacts(
    tmp_path: Path,
) -> None:
    converted = tmp_path / "batch.tsv"
    summary = tmp_path / "summary.tsv"
    manifest = tmp_path / "batch.json"
    converted.write_text("converted\n", encoding="utf-8")
    summary.write_text("summary\n", encoding="utf-8")

    write_batch_manifest(
        manifest,
        database="uniref50",
        batch_id="00001",
        query_ids=["q1"],
        converted_tsv=converted,
        summary_tsv=summary,
    )

    assert batch_is_complete(manifest, "uniref50", "00001") is True
    converted.write_text("partial", encoding="utf-8")
    assert batch_is_complete(manifest, "uniref50", "00001") is False
    manifest.write_text(
        json.dumps({"status": "failed", "database": "uniref50", "batch_id": "00001"}),
        encoding="utf-8",
    )
    assert batch_is_complete(manifest, "uniref50", "00001") is False


def _fake_mmseqs(path: Path, log: Path, *, fail_convert: bool = False) -> None:
    path.write_text(
        "#!/usr/bin/env python3\n"
        "import json, pathlib, sys\n"
        f"log = pathlib.Path({str(log)!r})\n"
        "calls = json.loads(log.read_text()) if log.exists() else []\n"
        "calls.append(sys.argv[1:])\n"
        "log.write_text(json.dumps(calls))\n"
        "command = sys.argv[1]\n"
        "if command == 'createdb': pathlib.Path(sys.argv[3]).write_text('db')\n"
        "elif command == 'search':\n"
        " pathlib.Path(sys.argv[5]).mkdir(parents=True, exist_ok=True)\n"
        " pathlib.Path(sys.argv[4]).write_text('results')\n"
        "elif command == 'convertalis':\n"
        + (" sys.exit(9)\n" if fail_convert else " pathlib.Path(sys.argv[5]).write_text('q1\\tt1\\t1e-20\\t80\\t42.5\\t85\\t1\\t85\\t100\\t2\\t86\\t120\\t0.85\\t0.708333\\n')\n"),
        encoding="utf-8",
    )
    path.chmod(0o755)


def test_run_batch_persists_conversion_and_summary_then_reclaims_only_temp(
    tmp_path: Path,
) -> None:
    from esmfold_experiment.mmseqs import run_query_batch

    executable = tmp_path / "mmseqs"
    log = tmp_path / "calls.json"
    _fake_mmseqs(executable, log)
    target_db = tmp_path / "target-db"
    target_db.write_text("db", encoding="utf-8")
    cohort = pd.DataFrame([{"protein_id": "q1", "sequence": "ACDEFGHIK"}])

    result = run_query_batch(
        executable=executable,
        database="uniref50",
        batch_id="00000",
        cohort=cohort,
        target_db=target_db,
        work_root=tmp_path / "work",
        manifests_root=tmp_path / "manifests",
        thresholds=THRESHOLDS,
        threads=2,
        resume=False,
        reclaim_temp=True,
    )

    assert result.skipped is False
    assert result.converted_tsv.is_file()
    assert result.summary_tsv.is_file()
    assert result.manifest.is_file()
    assert not result.temp_directory.exists()
    summary = pd.read_csv(result.summary_tsv, sep="\t")
    assert summary.loc[0, "query"] == "q1"
    assert summary.loc[0, "max_identity_all"] == pytest.approx(0.425)
    calls = json.loads(log.read_text(encoding="utf-8"))
    assert [call[0] for call in calls] == ["version", "createdb", "search", "convertalis"]
    assert calls[3][-2:] == ["--format-output", ",".join(MMSEQS_COLUMNS)]
    assert "createindex" not in [call[0] for call in calls]


def test_run_batch_resume_skips_only_verified_complete_transaction(tmp_path: Path) -> None:
    from esmfold_experiment.mmseqs import run_query_batch

    executable = tmp_path / "mmseqs"
    log = tmp_path / "calls.json"
    _fake_mmseqs(executable, log)
    target_db = tmp_path / "target-db"
    target_db.write_text("db", encoding="utf-8")
    cohort = pd.DataFrame([{"protein_id": "q1", "sequence": "ACDEFGHIK"}])
    arguments = dict(
        executable=executable,
        database="uniref50",
        batch_id="00000",
        cohort=cohort,
        target_db=target_db,
        work_root=tmp_path / "work",
        manifests_root=tmp_path / "manifests",
        thresholds=THRESHOLDS,
        threads=1,
        reclaim_temp=True,
    )
    run_query_batch(resume=False, **arguments)
    calls_before = json.loads(log.read_text(encoding="utf-8"))

    result = run_query_batch(resume=True, **arguments)

    assert result.skipped is True
    calls_after = json.loads(log.read_text(encoding="utf-8"))
    assert calls_after[:-1] == calls_before
    assert calls_after[-1] == ["version"]


def test_run_batch_keeps_configured_temp_when_conversion_fails(tmp_path: Path) -> None:
    from esmfold_experiment.mmseqs import run_query_batch

    executable = tmp_path / "mmseqs"
    _fake_mmseqs(executable, tmp_path / "calls.json", fail_convert=True)
    target_db = tmp_path / "target-db"
    target_db.write_text("db", encoding="utf-8")

    with pytest.raises(subprocess.CalledProcessError):
        run_query_batch(
            executable=executable,
            database="uniref90",
            batch_id="00003",
            cohort=pd.DataFrame([{"protein_id": "q1", "sequence": "ACD"}]),
            target_db=target_db,
            work_root=tmp_path / "work",
            manifests_root=tmp_path / "manifests",
            thresholds=THRESHOLDS,
            threads=1,
            resume=False,
            reclaim_temp=True,
        )

    assert len(list((tmp_path / "work" / "mmseqs" / "uniref90" / "batches" / "00003" / "attempts").glob("*/tmp"))) == 1
    assert not (tmp_path / "manifests" / "mmseqs" / "uniref90" / "00003.json").exists()


def test_run_uniref_searches_completes_uniref50_before_uniref90(tmp_path: Path) -> None:
    from esmfold_experiment.mmseqs import run_uniref_searches

    executable = tmp_path / "mmseqs"
    log = tmp_path / "calls.json"
    _fake_mmseqs(executable, log)
    fasta50 = tmp_path / "uniref50.fasta"
    fasta90 = tmp_path / "uniref90.fasta"
    fasta50.write_text(">t50\nACDEFGHIK\n", encoding="utf-8")
    fasta90.write_text(">t90\nACDEFGHIK\n", encoding="utf-8")
    cohort = pd.DataFrame([
        {"protein_id": "q1", "sequence": "ACDEFGHIK"},
        {"protein_id": "q2", "sequence": "ACDEFGHIL"},
        {"protein_id": "q3", "sequence": "ACDEFGHIM"},
    ])

    results = run_uniref_searches(
        executable=executable,
        cohort=cohort,
        uniref50_fasta=fasta50,
        uniref90_fasta=fasta90,
        work_root=tmp_path / "work",
        manifests_root=tmp_path / "manifests",
        thresholds=THRESHOLDS,
        batch_size=2,
        threads=1,
        resume=False,
        reclaim_temp=True,
    )

    assert [result.database for result in results] == [
        "uniref50", "uniref50", "uniref90", "uniref90"
    ]
    calls = json.loads(log.read_text(encoding="utf-8"))
    assert "createindex" not in [call[0] for call in calls]
    uniref50_last = max(
        index for index, call in enumerate(calls) if "uniref50" in " ".join(call)
    )
    uniref90_first = min(
        index for index, call in enumerate(calls) if "uniref90" in " ".join(call)
    )
    assert uniref50_last < uniref90_first


def test_run_single_uniref_database_never_executes_the_other_database(tmp_path: Path) -> None:
    from esmfold_experiment.mmseqs import run_uniref_database

    executable = tmp_path / "mmseqs"
    log = tmp_path / "calls.json"
    _fake_mmseqs(executable, log)
    fasta50 = tmp_path / "uniref50.fasta"
    fasta50.write_text(">t50\nACDEFGHIK\n", encoding="utf-8")
    results = run_uniref_database(
        executable=executable, database="uniref50",
        cohort=pd.DataFrame([{"protein_id": "q1", "sequence": "ACDEFGHIK"}]),
        source_fasta=fasta50, work_root=tmp_path / "work",
        manifests_root=tmp_path / "manifests", thresholds=THRESHOLDS,
        batch_size=1, threads=1, resume=False, reclaim_temp=True,
    )
    assert [result.database for result in results] == ["uniref50"]
    assert (tmp_path / "work/mmseqs/uniref50/summary.tsv").is_file()
    assert not (tmp_path / "work/mmseqs/uniref90").exists()
    assert "uniref90" not in json.dumps(json.loads(log.read_text()))


def test_proxy_summary_is_published_only_when_both_database_summaries_exist(
    tmp_path: Path,
) -> None:
    from esmfold_experiment.mmseqs import publish_proxy_ood_summary

    summary50 = tmp_path / "work/mmseqs/uniref50/summary.tsv"
    summary90 = tmp_path / "work/mmseqs/uniref90/summary.tsv"
    output = tmp_path / "results/mmseqs_similarity.tsv"
    summary50.parent.mkdir(parents=True)
    pd.DataFrame([{
        "query": "q1", "status": "hit", "max_identity_primary": 0.4,
        "max_identity_all": 0.4, "hit_count": 1,
        "selected_target": "t1", "selected_identity": 0.4,
        "selected_qcov": 0.9, "selected_tcov": 0.9,
        "selected_alnlen": 4, "selected_evalue": 1e-10, "selected_bits": 20.0,
    }]).to_csv(summary50, sep="\t", index=False)
    with pytest.raises(FileNotFoundError):
        publish_proxy_ood_summary(summary50, summary90, 0.3, output)
    assert not output.exists()
    summary90.parent.mkdir(parents=True)
    pd.DataFrame([{
        "query": "q1", "status": "no_valid_hit", "max_identity_primary": None,
        "max_identity_all": None, "hit_count": 0,
        "selected_target": None, "selected_identity": None,
        "selected_qcov": None, "selected_tcov": None,
        "selected_alnlen": None, "selected_evalue": None, "selected_bits": None,
    }]).to_csv(summary90, sep="\t", index=False)
    publish_proxy_ood_summary(summary50, summary90, 0.3, output)
    assert output.is_file()
    assert not bool(pd.read_csv(output, sep="\t").loc[0, "strict_proxy_ood"])


def test_run_mmseqs_cli_runs_databases_as_independent_stages(tmp_path: Path) -> None:
    project = Path(__file__).parents[1]
    executable = tmp_path / "mmseqs"
    _fake_mmseqs(executable, tmp_path / "calls.json")
    raw = tmp_path / "data" / "raw" / "uniref"
    raw.mkdir(parents=True)
    (raw / "uniref50.fasta").write_text(">t50\nACDEFGHIK\n", encoding="utf-8")
    (raw / "uniref90.fasta").write_text(">t90\nACDEFGHIK\n", encoding="utf-8")
    proteins = tmp_path / "proteins.tsv"
    pd.DataFrame([{"protein_id": "q1", "sequence": "ACDEFGHIK"}]).to_csv(
        proteins, sep="\t", index=False
    )
    config = tmp_path / "experiment.yaml"
    config.write_text(f"""
paths:
  data_root: {tmp_path / 'data'}
  results_root: {tmp_path / 'results'}
  manifests_root: {tmp_path / 'manifests'}
thresholds:
  identity: 0.30
  query_coverage: 0.80
  e_value: 1.0
  contact_distance_angstrom: 8.0
  long_range_separation: 24
runtime:
  minimum_free_gib: 8.0
dca:
  pseudocount: 0.5
  minimum_neff: 32
  bootstrap_replicates: 20
mmseqs:
  binary: {executable}
  batch_size: 1
  threads: 1
  reclaim_temp: true
""", encoding="utf-8")

    first = subprocess.run(
        [sys.executable, "scripts/run_mmseqs.py", "--config", str(config),
         "--proteins", str(proteins), "--database", "uniref50"],
        cwd=project, capture_output=True, text=True,
    )
    assert first.returncode == 0, first.stderr
    final = tmp_path / "results" / "final" / "mmseqs_similarity.tsv"
    assert not final.exists()
    second = subprocess.run(
        [sys.executable, "scripts/run_mmseqs.py", "--config", str(config),
         "--proteins", str(proteins), "--database", "uniref90",
         "--output", str(final)],
        cwd=project, capture_output=True, text=True,
    )
    assert second.returncode == 0, second.stderr
    assert final.is_file()
    table = pd.read_csv(final, sep="\t")
    assert not bool(table.loc[0, "strict_proxy_ood"])


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("qcov", -0.01),
        ("qcov", 1.01),
        ("qcov", float("nan")),
        ("qcov", float("inf")),
        ("tcov", -0.01),
        ("tcov", 1.01),
        ("tcov", float("nan")),
        ("tcov", float("inf")),
    ],
)
def test_summarize_rejects_invalid_coverage_at_public_boundary(
    column: str, value: float
) -> None:
    hits = _hits(
        ("q1", "t1", 0.5, 50.0, 0.35, 80, 1, 80, 100, 1, 80, 100, 0.80, 0.80)
    )
    hits.loc[0, column] = value

    with pytest.raises(ValueError, match=column):
        summarize_hits(hits, THRESHOLDS)


def _metadata_fake_mmseqs(
    path: Path,
    log: Path,
    *,
    output_evalue: float = 0.5,
    version: str = "fake-mmseqs-v1",
) -> None:
    path.write_text(
        "#!/usr/bin/env python3\n"
        "import json, pathlib, sys\n"
        f"log = pathlib.Path({str(log)!r})\n"
        "calls = json.loads(log.read_text()) if log.exists() else []\n"
        "calls.append(sys.argv[1:])\n"
        "log.write_text(json.dumps(calls))\n"
        "command = sys.argv[1]\n"
        f"if command == 'version': print({version!r})\n"
        "elif command == 'createdb':\n"
        " db = pathlib.Path(sys.argv[3])\n"
        " if db.exists(): sys.exit(12)\n"
        " db.write_text('db')\n"
        " for suffix, payload in [('.dbtype', 'type'), ('.index', 'index'), ('.lookup', 'lookup'), ('_h', 'headers'), ('_h.dbtype', 'type'), ('_h.index', 'index')]:\n"
        "  pathlib.Path(str(db) + suffix).write_text(payload)\n"
        "elif command == 'search':\n"
        " pathlib.Path(sys.argv[5]).mkdir(parents=True, exist_ok=True)\n"
        " pathlib.Path(sys.argv[4]).write_text('results')\n"
        "elif command == 'convertalis':\n"
        f" pathlib.Path(sys.argv[5]).write_text('q1\\tt1\\t{output_evalue}\\t80\\t42.5\\t85\\t1\\t85\\t100\\t2\\t86\\t120\\t0.85\\t0.708333\\n')\n",
        encoding="utf-8",
    )
    path.chmod(0o755)


def test_search_requests_required_evalue_and_retains_midrange_hit(tmp_path: Path) -> None:
    from esmfold_experiment.mmseqs import run_query_batch

    executable = tmp_path / "mmseqs"
    log = tmp_path / "calls.json"
    _metadata_fake_mmseqs(executable, log, output_evalue=0.5)
    target_db = tmp_path / "target-db"
    target_db.write_text("target-v1", encoding="utf-8")

    result = run_query_batch(
        executable=executable,
        database="uniref50",
        batch_id="00000",
        cohort=pd.DataFrame([{"protein_id": "q1", "sequence": "ACDEFGHIK"}]),
        target_db=target_db,
        work_root=tmp_path / "work",
        manifests_root=tmp_path / "manifests",
        thresholds=THRESHOLDS,
        threads=1,
        resume=False,
        reclaim_temp=True,
    )

    calls = json.loads(log.read_text(encoding="utf-8"))
    search = next(call for call in calls if call[0] == "search")
    assert search[search.index("-e") + 1] == "1.0"
    summary = pd.read_csv(result.summary_tsv, sep="\t")
    assert summary.loc[0, "hit_count"] == 1
    assert summary.loc[0, "selected_evalue"] == pytest.approx(0.5)


@pytest.mark.parametrize(
    "mutation",
    ["protein_id", "sequence", "target", "thresholds", "threads", "binary"],
)
def test_resume_reruns_when_scientific_or_command_provenance_changes(
    tmp_path: Path, mutation: str
) -> None:
    from esmfold_experiment.mmseqs import run_query_batch

    executable = tmp_path / "mmseqs"
    log = tmp_path / "calls.json"
    _metadata_fake_mmseqs(executable, log)
    target_db = tmp_path / "target-db"
    target_db.write_text("target-v1", encoding="utf-8")
    cohort = pd.DataFrame([{"protein_id": "q1", "sequence": "ACDEFGHIK"}])
    arguments = dict(
        executable=executable,
        database="uniref50",
        batch_id="00000",
        cohort=cohort,
        target_db=target_db,
        work_root=tmp_path / "work",
        manifests_root=tmp_path / "manifests",
        thresholds=THRESHOLDS,
        threads=1,
        reclaim_temp=True,
    )
    run_query_batch(resume=False, **arguments)

    if mutation == "protein_id":
        arguments["cohort"] = pd.DataFrame(
            [{"protein_id": "q2", "sequence": "ACDEFGHIK"}]
        )
    elif mutation == "sequence":
        arguments["cohort"] = pd.DataFrame(
            [{"protein_id": "q1", "sequence": "ACDEFGHIL"}]
        )
    elif mutation == "target":
        target_db.write_text("target-v2", encoding="utf-8")
    elif mutation == "thresholds":
        arguments["thresholds"] = SimilarityThresholds(identity=0.31)
    elif mutation == "threads":
        arguments["threads"] = 2
    elif mutation == "binary":
        executable.write_text(
            executable.read_text(encoding="utf-8") + "# changed binary build\n",
            encoding="utf-8",
        )

    result = run_query_batch(resume=True, **arguments)

    assert result.skipped is False


def test_similarity_thresholds_requires_scientific_evalue_boundary_one() -> None:
    with pytest.raises(ValueError, match="exactly 1.0"):
        SimilarityThresholds(evalue=0.5)


def _run_top_level(
    tmp_path: Path,
    executable: Path,
    fasta50: Path,
    fasta90: Path,
    *,
    resume: bool,
):
    from esmfold_experiment.mmseqs import run_uniref_searches

    return run_uniref_searches(
        executable=executable,
        cohort=pd.DataFrame([{"protein_id": "q1", "sequence": "ACDEFGHIK"}]),
        uniref50_fasta=fasta50,
        uniref90_fasta=fasta90,
        work_root=tmp_path / "work",
        manifests_root=tmp_path / "manifests",
        thresholds=THRESHOLDS,
        batch_size=1,
        threads=1,
        resume=resume,
        reclaim_temp=True,
    )


def _replace_preserving_metadata(path: Path, payload: bytes) -> None:
    previous = path.stat()
    assert len(payload) == previous.st_size
    path.write_bytes(payload)
    os.utime(path, ns=(previous.st_atime_ns, previous.st_mtime_ns))


@pytest.mark.parametrize("mutation", ["source", "database_artifact"])
def test_top_level_resume_rebuilds_after_same_metadata_content_change(
    tmp_path: Path, mutation: str
) -> None:
    executable = tmp_path / "mmseqs"
    _metadata_fake_mmseqs(executable, tmp_path / "calls.json")
    fasta50 = tmp_path / "uniref50.fasta"
    fasta90 = tmp_path / "uniref90.fasta"
    fasta50.write_text(">t50\nACDEFGHIK\n", encoding="utf-8")
    fasta90.write_text(">t90\nACDEFGHIK\n", encoding="utf-8")
    _run_top_level(tmp_path, executable, fasta50, fasta90, resume=False)

    manifest_path = tmp_path / "manifests" / "mmseqs" / "uniref50" / "database.json"
    database_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if mutation == "source":
        _replace_preserving_metadata(fasta50, b">t50\nACDEFGHIL\n")
    else:
        target = Path(database_manifest["target_db"])
        _replace_preserving_metadata(target, b"DB")

    results = _run_top_level(tmp_path, executable, fasta50, fasta90, resume=True)

    assert [result.skipped for result in results] == [False, True]
    rebuilt = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert (
        rebuilt["source_sha256"] != database_manifest["source_sha256"]
        or rebuilt["database_content_sha256"]
        != database_manifest["database_content_sha256"]
        or rebuilt["publication_id"] != database_manifest["publication_id"]
    )


def test_top_level_resume_hashes_each_source_and_database_artifact_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import esmfold_experiment.mmseqs as mmseqs_module

    executable = tmp_path / "mmseqs"
    _metadata_fake_mmseqs(executable, tmp_path / "calls.json")
    fasta50 = tmp_path / "uniref50.fasta"
    fasta90 = tmp_path / "uniref90.fasta"
    fasta50.write_text(">t50\nACDEFGHIK\n", encoding="utf-8")
    fasta90.write_text(">t90\nACDEFGHIK\n", encoding="utf-8")
    _run_top_level(tmp_path, executable, fasta50, fasta90, resume=False)
    manifests = [
        json.loads(
            (tmp_path / "manifests" / "mmseqs" / name / "database.json").read_text(
                encoding="utf-8"
            )
        )
        for name in ("uniref50", "uniref90")
    ]
    expected_paths = [fasta50.resolve(), fasta90.resolve()]
    for manifest in manifests:
        root = Path(manifest["database_root"])
        expected_paths.extend(root / artifact["relative_path"] for artifact in manifest["artifacts"])
    counts = {path: 0 for path in expected_paths}
    original_sha256 = mmseqs_module._sha256

    def counting_sha256(path: Path) -> str:
        resolved = Path(path).resolve()
        if resolved in counts:
            counts[resolved] += 1
        return original_sha256(path)

    monkeypatch.setattr(mmseqs_module, "_sha256", counting_sha256)

    results = _run_top_level(tmp_path, executable, fasta50, fasta90, resume=True)

    assert all(result.skipped for result in results)
    assert counts and set(counts.values()) == {1}


def test_top_level_rejects_mismatched_trusted_source_sha256(tmp_path: Path) -> None:
    executable = tmp_path / "mmseqs"
    _metadata_fake_mmseqs(executable, tmp_path / "calls.json")
    fasta50 = tmp_path / "uniref50.fasta"
    fasta90 = tmp_path / "uniref90.fasta"
    fasta50.write_text(">t50\nACDEFGHIK\n", encoding="utf-8")
    fasta90.write_text(">t90\nACDEFGHIK\n", encoding="utf-8")
    manifests = tmp_path / "manifests"
    manifests.mkdir()
    (manifests / "downloads.jsonl").write_text(
        json.dumps(
            {
                "final_path": str(fasta50.resolve()),
                "checksum_algorithm": "sha256",
                "checksum": "0" * 64,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="trusted source SHA-256"):
        _run_top_level(tmp_path, executable, fasta50, fasta90, resume=True)


@pytest.mark.parametrize(
    ("rows50", "rows90", "message"),
    [
        ([], [{"query": "q1", "status": "hit", "max_identity_primary": .4}], "non-empty"),
        ([{"query": "q1", "status": "hit", "max_identity_primary": .4}] * 2,
         [{"query": "q1", "status": "hit", "max_identity_primary": .4}], "unique"),
        ([{"query": "q1", "status": "failed", "max_identity_primary": None}],
         [{"query": "q1", "status": "hit", "max_identity_primary": .4}], "terminal"),
        ([{"query": "q1", "status": "hit", "max_identity_primary": .4}],
         [{"query": "q2", "status": "hit", "max_identity_primary": .4}], "identical"),
    ],
)
def test_proxy_publication_rejects_incomplete_database_summaries(
    tmp_path: Path, rows50, rows90, message: str,
):
    from esmfold_experiment.mmseqs import publish_proxy_ood_summary

    paths = []
    for name, rows in (("uniref50", rows50), ("uniref90", rows90)):
        path = tmp_path / f"{name}.tsv"
        pd.DataFrame(rows, columns=["query", "status", "max_identity_primary"]).to_csv(
            path, sep="\t", index=False
        )
        paths.append(path)
    output = tmp_path / "combined.tsv"
    with pytest.raises(ValueError, match=message):
        publish_proxy_ood_summary(paths[0], paths[1], .3, output)
    assert not output.exists()


@pytest.mark.parametrize(
    "row",
    [
        {"query": "q1", "status": "hit", "hit_count": 1,
         "max_identity_primary": float("nan"), "max_identity_all": .4,
         "selected_target": "t1", "selected_identity": .4,
         "selected_qcov": .9, "selected_tcov": .9, "selected_alnlen": 4,
         "selected_evalue": 1e-10, "selected_bits": 20},
        {"query": "q1", "status": "no_valid_hit", "hit_count": 0,
         "max_identity_primary": .2, "max_identity_all": None,
         "selected_target": None, "selected_identity": None,
         "selected_qcov": None, "selected_tcov": None, "selected_alnlen": None,
         "selected_evalue": None, "selected_bits": None},
    ],
)
def test_proxy_publication_rejects_status_metric_contract_violations(
    tmp_path: Path, row,
):
    from esmfold_experiment.mmseqs import publish_proxy_ood_summary

    paths = []
    for database in ("50", "90"):
        path = tmp_path / f"uniref{database}.tsv"
        pd.DataFrame([row]).to_csv(path, sep="\t", index=False)
        paths.append(path)
    with pytest.raises(ValueError, match="metric contract"):
        publish_proxy_ood_summary(paths[0], paths[1], .3, tmp_path / "out.tsv")


@pytest.mark.parametrize("selected_target", [float("nan"), pd.NA, "", "  ", 123])
def test_hit_selected_target_must_be_a_nonempty_string(selected_target):
    from esmfold_experiment.mmseqs import validate_summary_metric_contract

    summary = pd.DataFrame([{
        "query": "q1", "status": "hit", "hit_count": 1,
        "max_identity_primary": .4, "max_identity_all": .4,
        "selected_target": selected_target, "selected_identity": .4,
        "selected_qcov": .9, "selected_tcov": .9, "selected_alnlen": 4,
        "selected_evalue": 1e-10, "selected_bits": 20,
    }])
    with pytest.raises(ValueError, match="metric contract"):
        validate_summary_metric_contract(summary, "fixture")
