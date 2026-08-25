# ESMFold Identity–Perplexity Experiment Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and run a resumable `ESMFold_experiment` pipeline that downloads the trRosetta and UniRef proxy data, measures MMseqs sequence similarity, ESM-2 pseudo-perplexity and contact P@L, DCA evolutionary signal, and produces ID-preserving paired tables and scatter plots.

**Architecture:** A configuration-driven Python package owns scientific definitions and stage manifests; thin CLI scripts invoke download, preparation, MMseqs, ESM-2, DCA, merge, and analysis stages. Large artifacts live below a configurable data root and are written atomically. Every protein-level stage emits a stable-ID keyed table with status columns so interrupted work can resume without silently dropping failures.

**Tech Stack:** Python 3.9, PyTorch/fair-esm, NumPy, SciPy, pandas, matplotlib, Biopython, PyYAML, MMseqs2 CLI, pydca mfDCA, pytest.

**Spec:** `docs/superpowers/specs/2026-08-25-esmfold-identity-perplexity-design-ko.md`

## Global Constraints

- Preserve the published public trRosetta cohort of 15,051 proteins; do not invent the unavailable 14,842-ID ESMFold evaluation manifest.
- Treat UniRef50/90 searches as training-distribution proxies, not proof of ESM-2 train-set membership.
- Use E-value `< 1`, primary query coverage `>= 0.8`, identity `< 0.3`, and report coverage sensitivity at 0.5, 0.7, 0.8, and 0.9.
- Define contacts by Cα distance `< 8 Å`, long range by `|i-j| >= 24`, and P@L from the top `L` eligible predictions.
- Compute deterministic masked pseudo-perplexity by masking every residue once; batch independent masked copies without changing the definition.
- Keep sequence OOD, evolutionary-signal OOD, and strict OOD as separate fields. Never use structure-derived DCA P@L to assign an OOD label.
- Maintain at least 8 GiB free disk, stream-select UniRef50/90 from the archive, process MMseqs databases sequentially, and delete only explicitly configured disposable intermediates.
- Never truncate unsupported sequences silently. Record status and reason.

---

## Task 1: Scaffold the package, configuration, and manifests

**Files:**
- Create: `ESMFold_experiment/pyproject.toml`
- Create: `ESMFold_experiment/README.md`
- Create: `ESMFold_experiment/.gitignore`
- Create: `ESMFold_experiment/configs/experiment1.yaml`
- Create: `ESMFold_experiment/src/esmfold_experiment/__init__.py`
- Create: `ESMFold_experiment/src/esmfold_experiment/config.py`
- Create: `ESMFold_experiment/src/esmfold_experiment/io.py`
- Test: `ESMFold_experiment/tests/test_config.py`
- Test: `ESMFold_experiment/tests/test_io.py`

- [ ] Write failing tests for validated thresholds, relative path resolution, atomic TSV/JSON writes, free-space guard, and completed-ID manifest recovery.
- [ ] Run `python -m pytest ESMFold_experiment/tests/test_config.py ESMFold_experiment/tests/test_io.py -q` and confirm failure.
- [ ] Implement typed configuration dataclasses loaded from YAML. The public interface is:

```python
def load_config(path: Path) -> ExperimentConfig: ...
def require_free_space(path: Path, minimum_free_gib: float) -> None: ...
def atomic_write_tsv(frame: pd.DataFrame, destination: Path) -> None: ...
def read_completed_ids(path: Path) -> set[str]: ...
```

- [ ] Set explicit primary defaults in `experiment1.yaml`: identity 0.30, query coverage 0.80, E-value 1.0, contact distance 8.0 Å, long-range separation 24, minimum free space 8 GiB, DCA pseudocount 0.5, DCA minimum Neff 32, and 20 bootstrap replicates.
- [ ] Add console-script entry points only for implemented commands; avoid importing GPU dependencies during configuration-only commands.
- [ ] Run the two test files and `python -m compileall ESMFold_experiment/src`.
- [ ] Commit: `git add ESMFold_experiment && git commit -m "feat: scaffold ESMFold experiment pipeline"`.

## Task 2: Implement provenance-aware downloads and selective extraction

**Files:**
- Create: `ESMFold_experiment/src/esmfold_experiment/sources.py`
- Create: `ESMFold_experiment/src/esmfold_experiment/download.py`
- Create: `ESMFold_experiment/scripts/download_data.py`
- Test: `ESMFold_experiment/tests/test_download.py`

- [ ] Write failing tests using local `file://` fixtures for `.partial` files, retry-safe resume, expected-size validation, selective tar member extraction, atomic rename, and insufficient-space refusal.
- [ ] Run `python -m pytest ESMFold_experiment/tests/test_download.py -q` and confirm failure.
- [ ] Encode the official trRosetta URLs for `15051.tar.bz2`, `pdb.tar.bz2`, and `npz.tar.bz2`, plus the configured 2021_04 UniRef archive URL and expected byte sizes in `sources.py`.
- [ ] Implement:

```python
def download_atomic(source: Source, destination: Path, minimum_free_gib: float) -> DownloadRecord: ...
def extract_members_atomic(archive: Path, members: Mapping[str, Path]) -> list[ExtractionRecord]: ...
```

- [ ] Make `download_data.py --config ... --dataset trrosetta` fetch and verify all trRosetta artifacts.
- [ ] Make `download_data.py --config ... --dataset uniref` stream or selectively extract only UniRef50 and UniRef90 FASTA members; do not retain UniRef100 or XML.
- [ ] Persist URL, expected/observed bytes, timestamp, checksum when available, and final path in `manifests/downloads.jsonl`.
- [ ] Run the unit tests and a small local-fixture CLI smoke test.
- [ ] Commit: `git add ESMFold_experiment && git commit -m "feat: add resumable dataset downloads"`.

## Task 3: Prepare the trRosetta cohort, structures, and MSAs

**Files:**
- Create: `ESMFold_experiment/src/esmfold_experiment/dataset.py`
- Create: `ESMFold_experiment/src/esmfold_experiment/structure.py`
- Create: `ESMFold_experiment/src/esmfold_experiment/msa.py`
- Create: `ESMFold_experiment/scripts/prepare_trrosetta.py`
- Test: `ESMFold_experiment/tests/fixtures/trrosetta/`
- Test: `ESMFold_experiment/tests/test_dataset.py`
- Test: `ESMFold_experiment/tests/test_structure.py`
- Test: `ESMFold_experiment/tests/test_msa.py`

- [ ] Create synthetic FASTA/PDB/A3M fixtures containing missing residues, lowercase insertions, duplicate MSA rows, gaps, and one malformed record.
- [ ] Write failing tests for stable ID extraction, sequence–structure coordinate mapping, Cα distance maps, insertion removal, raw/unique MSA depth, sequence reweighting, Neff, and Neff/L.
- [ ] Run the three test files and confirm failure.
- [ ] Implement `load_cohort`, `load_ca_coordinates`, `build_contact_truth`, and:

```python
def normalize_a3m_to_query(a3m_path: Path) -> NormalizedMsa: ...
def compute_neff(msa: np.ndarray, identity_cutoff: float = 0.8) -> float: ...
```

- [ ] Emit `tables/proteins.tsv`, `tables/structures.tsv`, and `tables/msa_depth.tsv`, each with `protein_id`, status, and failure reason.
- [ ] Verify the full prepared cohort count is 15,051 or fail with a diagnostic listing missing/duplicate IDs.
- [ ] Run unit tests and a 3-protein fixture CLI smoke test.
- [ ] Commit: `git add ESMFold_experiment && git commit -m "feat: prepare trRosetta cohort and MSA metrics"`.

## Task 4: Build sequential UniRef databases and compute MMseqs metrics

**Files:**
- Create: `ESMFold_experiment/src/esmfold_experiment/mmseqs.py`
- Create: `ESMFold_experiment/scripts/run_mmseqs.py`
- Test: `ESMFold_experiment/tests/test_mmseqs.py`

- [ ] Write failing parser tests for empty hit sets, duplicate targets, E-value filtering, percent-to-fraction identity normalization, query/target coverage, maximum-identity hit selection, and four coverage thresholds.
- [ ] Write failing OOD-label tests covering UniRef50-only hit, UniRef90-only hit, short high-identity alignment, and no valid hit.
- [ ] Run `python -m pytest ESMFold_experiment/tests/test_mmseqs.py -q` and confirm failure.
- [ ] Implement batch FASTA generation and an argv-only subprocess wrapper around `mmseqs createdb`, `search`, and `convertalis`; request `query,target,evalue,bits,pident,alnlen,qstart,qend,qlen,tstart,tend,tlen,qcov,tcov`.
- [ ] Implement:

```python
def summarize_hits(hits: pd.DataFrame, thresholds: SimilarityThresholds) -> pd.DataFrame: ...
def classify_proxy_ood(uniref50: HitSummary, uniref90: HitSummary) -> OodLabels: ...
```

- [ ] Process UniRef50 and UniRef90 sequentially in configurable query batches. Avoid persistent `createindex`; preserve converted result TSVs and summary tables, then remove only configured MMseqs temporary directories after successful conversion.
- [ ] Emit hit count, max identity over all valid hits, max identity at each coverage threshold, qcov/tcov/alignment length for the selected hit, best E-value, bit score, and `strict_proxy_ood`.
- [ ] Add `--resume` based on completed query-batch manifests.
- [ ] Run unit tests, `mmseqs version`, and a tiny synthetic integration search.
- [ ] Commit: `git add ESMFold_experiment && git commit -m "feat: measure UniRef similarity with MMseqs"`.

## Task 5: Implement contact P@L and deterministic pseudo-perplexity

**Files:**
- Create: `ESMFold_experiment/src/esmfold_experiment/contacts.py`
- Create: `ESMFold_experiment/src/esmfold_experiment/perplexity.py`
- Create: `ESMFold_experiment/tests/test_contacts.py`
- Create: `ESMFold_experiment/tests/test_perplexity.py`

- [ ] Write failing contact tests for diagonal exclusion, `|i-j| >= 24`, missing-coordinate exclusion, symmetric scores, fewer-than-L eligible pairs, deterministic tie ordering, and exact top-L precision.
- [ ] Write failing pseudo-perplexity tests with a fake masked-LM for special-token exclusion, one mask per residue, correct log-probability gathering, batching invariance, and `exp(mean NLL)` aggregation.
- [ ] Run the two test files and confirm failure.
- [ ] Implement:

```python
def long_range_precision_at_l(scores: np.ndarray, contacts: np.ndarray, valid: np.ndarray, length: int) -> ContactMetric: ...
def masked_pseudo_perplexity(model: nn.Module, tokens: Tensor, mask_idx: int, position_batch_size: int) -> PerplexityMetric: ...
```

- [ ] Ensure numerical accumulation uses float64 CPU values after model log-softmax and records total NLL, scored positions, pseudo-perplexity, and status.
- [ ] Run tests and compile checks.
- [ ] Commit: `git add ESMFold_experiment && git commit -m "feat: define ESM contact and perplexity metrics"`.

## Task 6: Run ESM-2 150M and 650M checkpoints resumably

**Files:**
- Create: `ESMFold_experiment/src/esmfold_experiment/esm2.py`
- Create: `ESMFold_experiment/scripts/run_esm2.py`
- Test: `ESMFold_experiment/tests/test_esm2.py`

- [ ] Write failing tests with fake ESM model/alphabet objects for model-name mapping, contact-head invocation, per-protein atomic result append, resume skipping, unsupported length status, and OOM batch-size backoff.
- [ ] Run `python -m pytest ESMFold_experiment/tests/test_esm2.py -q` and confirm failure.
- [ ] Map experiment names to `esm2_t30_150M_UR50D` and `esm2_t33_650M_UR50D`, retaining `650M` in machine-readable output and `700M-class` only as a report alias.
- [ ] Load the released contact regression head through fair-esm, keep contact and pseudo-perplexity inference as separate passes, and run under inference mode with deterministic settings.
- [ ] Emit one long-format row per `(protein_id, model_name)` with length, pseudo-perplexity, NLL, scored positions, long-range P@L, eligible contacts, runtime, effective position batch, status, and reason.
- [ ] Checkpoint each completed protein immediately; on CUDA OOM halve only the position batch and retry, then record a failure after the configured retry limit.
- [ ] Run unit tests and one short-sequence GPU smoke test for each checkpoint.
- [ ] Commit: `git add ESMFold_experiment && git commit -m "feat: run resumable ESM-2 metrics"`.

## Task 7: Add DCA evolutionary-signal metrics and baseline P@L

**Files:**
- Create: `ESMFold_experiment/src/esmfold_experiment/dca.py`
- Create: `ESMFold_experiment/scripts/run_dca.py`
- Test: `ESMFold_experiment/tests/test_dca.py`

- [ ] Write failing tests for APC correction, long-range eligible-pair extraction, top-L score mean, background median and gap, bootstrap top-L Jaccard stability, deterministic seeds, shallow-MSA status, and DCA P@L separation from OOD fields.
- [ ] Run `python -m pytest ESMFold_experiment/tests/test_dca.py -q` and confirm failure.
- [ ] Implement a pydca mfDCA adapter with pseudocount 0.5. Normalize A3M columns to the query before invoking it and persist the normalized alignment plus command parameters.
- [ ] Implement:

```python
def apc_correct(scores: np.ndarray) -> np.ndarray: ...
def summarize_dca_signal(scores: np.ndarray, neff: float, length: int, separation: int) -> DcaSignal: ...
def bootstrap_rank_stability(msa: np.ndarray, replicates: int, seed: int) -> float: ...
```

- [ ] For `Neff < 32`, emit `dca_insufficient_depth` and null coupling-derived features; do not fabricate a weak-signal label.
- [ ] Save structure-independent features (`Neff/L`, top-L APC mean, background median, score gap, bootstrap stability) separately from structure-dependent DCA long-range P@L.
- [ ] Derive evolutionary-signal OOD thresholds only during analysis, within documented length/Neff strata; combine it with `strict_proxy_ood` into a separate strict OOD field.
- [ ] Run unit tests and one real small-MSA pydca smoke test.
- [ ] Commit: `git add ESMFold_experiment && git commit -m "feat: add DCA evolutionary signal metrics"`.

## Task 8: Merge paired outputs, statistics, rankings, and plots

**Files:**
- Create: `ESMFold_experiment/src/esmfold_experiment/analysis.py`
- Create: `ESMFold_experiment/src/esmfold_experiment/plots.py`
- Create: `ESMFold_experiment/scripts/analyze_results.py`
- Test: `ESMFold_experiment/tests/test_analysis.py`
- Test: `ESMFold_experiment/tests/test_plots.py`

- [ ] Write failing tests for one-to-one/one-to-many join validation, missingness preservation, Spearman/Pearson bootstrap reproducibility, length-bin robust z-scores, high-perplexity/low-P@L ranking, low-depth/low-perplexity ranking, and ID retention in plotting data.
- [ ] Run the two test files and confirm failure.
- [ ] Merge dataset, structure, MSA, UniRef50/90, ESM-2, and DCA outputs by stable `protein_id`; reject duplicate primary keys instead of silently multiplying rows.
- [ ] Emit `results/protein_metrics.tsv` and `results/model_pairs.tsv`. The latter must contain at least:

```text
protein_id,model_name,sequence_length,pseudo_perplexity,long_range_p_at_l,
uniref50_hit_count,uniref90_hit_count,max_identity_primary,qcov_primary,
neff,neff_over_l,dca_top_l_apc_mean,dca_rank_stability,
sequence_ood,evolutionary_signal_ood,strict_ood,status,failure_reason
```

- [ ] Generate model-specific pseudo-perplexity (x) versus P@L (y) scatter plots colored/panelled by hit count, identity, sequence OOD, and evolutionary-signal OOD; annotate ranked candidate protein IDs.
- [ ] Generate summary tables for log hit-count bins, identity/coverage/Neff bins, model size, coverage sensitivity, partial associations controlling length/contact density, and failure/missingness.
- [ ] Record exact candidate thresholds and raw values in `results/candidates.tsv`; use cautious names such as `memorization_candidate`, never a confirmed memorization label.
- [ ] Run tests and a synthetic end-to-end analysis smoke test.
- [ ] Commit: `git add ESMFold_experiment && git commit -m "feat: analyze identity perplexity experiment"`.

## Task 9: Add the stage orchestrator and end-to-end validation

**Files:**
- Create: `ESMFold_experiment/src/esmfold_experiment/pipeline.py`
- Create: `ESMFold_experiment/scripts/run_experiment.py`
- Create: `ESMFold_experiment/tests/test_pipeline.py`
- Modify: `ESMFold_experiment/README.md`

- [ ] Write failing tests for dependency ordering, `--from-stage`, `--to-stage`, `--resume`, failed-stage exit codes, manifest provenance, and dry-run command rendering.
- [ ] Run `python -m pytest ESMFold_experiment/tests/test_pipeline.py -q` and confirm failure.
- [ ] Implement stages `preflight`, `download-trrosetta`, `download-uniref`, `prepare`, `mmseqs-uniref50`, `mmseqs-uniref90`, `esm2-150m`, `esm2-650m`, `dca`, and `analyze`.
- [ ] Add preflight checks for free disk, Python imports, `mmseqs version`, CUDA devices/memory, configured source paths, and write permissions. Emit machine-readable `manifests/preflight.json`.
- [ ] Document exact setup, smoke-run, full-run, resume, and analysis-only commands in Korean README text.
- [ ] Run the complete unit suite: `python -m pytest ESMFold_experiment/tests -q`.
- [ ] Run lint/compile checks supported by the project and `git diff --check`.
- [ ] Run a 3-protein end-to-end fixture pipeline and inspect every emitted schema and plot.
- [ ] Commit: `git add ESMFold_experiment && git commit -m "feat: orchestrate ESMFold experiment stages"`.

## Task 10: Download data and execute the full experiment

**Files:**
- Produce: configured large-data root below `ESMFold_experiment/data/` or the explicit external path in the YAML
- Produce: `ESMFold_experiment/runs/experiment1/manifests/`
- Produce: `ESMFold_experiment/runs/experiment1/tables/`
- Produce: `ESMFold_experiment/runs/experiment1/results/`

- [ ] Run preflight and stop before download if projected peak storage violates the 8 GiB reserve.
- [ ] Download and verify trRosetta FASTA, PDB, NPZ, and MSA artifacts.
- [ ] Stream/select UniRef50 and UniRef90 from the historical archive, recording provenance and observed sizes.
- [ ] Prepare all 15,051 proteins and inspect invalid/missing structure/MSA counts.
- [ ] Build/search UniRef50, export summaries, verify them, and reclaim only disposable MMseqs intermediates.
- [ ] Repeat sequentially for UniRef90.
- [ ] Run ESM-2 150M and 650M checkpoints across the cohort, resuming from protein manifests after interruptions.
- [ ] Run DCA for eligible MSAs; preserve shallow-MSA status rows.
- [ ] Run final merge and analysis.
- [ ] Verify primary row counts, unique IDs, null/status accounting, scientific thresholds, candidate IDs, scatter axes, and provenance manifests.
- [ ] Record exact wall time, peak disk use, GPU model, software versions, and any incomplete rows in the final report.
- [ ] Commit only code, configuration, documentation, and small manifests; keep downloaded databases, model weights, and bulky results ignored unless the user explicitly requests versioning.

## Final Verification Checklist

- [ ] `python -m pytest ESMFold_experiment/tests -q` passes from a fresh shell in the documented environment.
- [ ] `python -m compileall ESMFold_experiment/src ESMFold_experiment/scripts` passes.
- [ ] `git diff --check` reports no whitespace errors.
- [ ] Every output row retains `protein_id` and explicit status/failure fields.
- [ ] `model_pairs.tsv` contains both pseudo-perplexity and long-range P@L for every successful protein–model pair.
- [ ] Scatter plots use pseudo-perplexity on x, P@L on y, preserve the plotting table, and annotate candidate IDs.
- [ ] DCA structure-independent features are never mixed with structure-derived DCA P@L when assigning OOD labels.
- [ ] UniRef-based labels are described as proxy OOD labels in tables and reports.
- [ ] The full run either completes or leaves a tested resume command and a precise list of remaining failed/pending IDs.
