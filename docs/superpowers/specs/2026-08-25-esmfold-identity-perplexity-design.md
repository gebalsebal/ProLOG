# ESMFold Identity–Perplexity Experiment Design

## Goal

Build a reproducible experiment under `ESMFold_experiment` that measures how
evolutionary depth and sequence similarity relate to ESM-2 contact precision
and pseudo-perplexity on the trRosetta contact-prediction dataset.

The experiment must identify proteins that have few homologous hits or low
sequence identity but unexpectedly low pseudo-perplexity. These proteins are
candidates for follow-up analysis, not proof of training-set memorization.

## Scientific scope

The experiment uses the same contact-prediction source described by the
ESMFold paper: the 15,051-protein trRosetta training collection. The paper's
14,842-protein evaluation ID manifest is not included in the ESM repository,
the ESM Zenodo release, or the official trRosetta download. Therefore the
reproducible primary cohort is every released trRosetta protein that passes the
documented sequence/structure integrity checks. If an authoritative 14,842-ID
manifest is later located, the pipeline can additionally emit a paper-exact
cohort without rerunning inference. It never guesses the unpublished split.

The released ESM-2 checkpoints already contain the fitted contact-regression
weights, so the primary run uses those weights instead of fitting a new probe.
Because at most a few dozen probe-fitting proteins may overlap the full public
cohort, the report labels this cohort explicitly and includes the possible
overlap as a limitation.

Two ESM-2 checkpoints are evaluated:

- `esm2_t30_150M_UR50D`
- `esm2_t33_650M_UR50D`, corresponding to the model called 700M in the paper

Ground-truth contacts use a C-alpha distance below 8 angstroms. Long-range
contacts have sequence separation of at least 24 residues. Long-range P@L is
the fraction of true contacts among the top L eligible predictions, where L is
the evaluated sequence length.

Per-sequence perplexity is deterministic pseudo-perplexity. Each residue is
masked once, the log probability of its true amino acid is recorded, and the
exponential of the mean negative log probability is reported. Masked positions
are batched to reduce GPU overhead without changing the definition.

## Data sources

The downloader obtains and validates the following assets:

1. The official trRosetta FASTA sequences, PDB structures, and NPZ files that
   contain MSAs and extracted geometry.
2. UniRef50 and UniRef90 FASTA data from release 2021_04, matching the public
   ESM-2 checkpoint naming and the training period as closely as the released
   archives permit.
3. The 150M and 650M ESM-2 checkpoints and their contact-regression weights.
4. A pinned MMseqs2 binary compatible with the host, unless a compatible local
   binary is already present.

UniRef100 and UniRef XML files are excluded. The exact sequence sampling log
used during ESM-2 training was not released. UniRef50 and UniRef90 searches are
therefore corpus proxies rather than proof that a particular sequence was
observed during optimization.

The historical UniRef release is distributed as a combined archive. The
downloader streams that archive and selectively extracts the UniRef50 and
UniRef90 FASTA members so the full archive is never stored on disk. Downloaded
members are validated using archive integrity checks, FASTA parsing, release
metadata, and sequence-count sanity checks.

## Storage policy

The workspace currently has approximately 84 GB free. The pipeline preserves
at least 8 GB of free space and processes the two UniRef targets sequentially.

For each target database, it performs these steps:

1. Materialize or reuse the compressed FASTA.
2. Build a compressed MMseqs sequence database without a persistent prefilter
   index.
3. Search bounded batches of trRosetta queries.
4. Immediately reduce alignments to compact per-query summaries and optional
   compressed alignment tables.
5. Remove only pipeline-owned temporary files and the completed MMseqs working
   database before starting the next target.

Raw downloaded FASTA files are retained when space permits. If retaining a raw
member would violate the 8 GB reserve, the validated FASTA is removed only
after its MMseqs summaries and provenance manifest have been committed to the
results directory. Every cleanup target is an explicit path beneath
`ESMFold_experiment/data/work`; the pipeline never recursively deletes a broad
or unresolved path.

Each stage estimates required space before starting and stops cleanly if the
reserve cannot be maintained. Completed downloads, batch results, and model
outputs are resumable.

## Repository structure

```text
ESMFold_experiment/
  README.md
  pyproject.toml
  configs/
    experiment1.yaml
  scripts/
    download_data.py
    build_mmseqs_db.py
    run_mmseqs.py
    run_esm2.py
    analyze.py
    run_experiment.py
  src/esmfold_experiment/
    config.py
    manifest.py
    datasets.py
    mmseqs.py
    contacts.py
    perplexity.py
    analysis.py
  tests/
  data/
    raw/
    work/
  results/
```

Generated data and results are excluded from Git. Small manifests, configs,
schemas, and test fixtures remain versioned.

## Pipeline stages

### 1. Environment and preflight

The runner verifies GPU visibility, ESM imports, checkpoint availability,
MMseqs version, free disk space, writable directories, and expected config
values. It records package versions, GPU information, Git revision, source
URLs, timestamps, checksums, and command lines in a run manifest.

### 2. Dataset preparation

The trRosetta loader derives stable protein identifiers, sequences, coordinates,
distance maps, and MSA statistics. It validates all 15,051 released IDs and
records every exclusion with a reason. The primary cohort is the resulting set
of valid released proteins. An optional paper cohort is accepted only as an
explicit ID manifest with provenance and a pinned checksum; the loader fails
rather than silently inventing the unpublished split.

For every protein, MSA-derived metrics include raw sequence count, unique
sequence count, query coverage, identity distribution, and Neff under a
documented sequence-weighting threshold.

### 3. UniRef similarity search

Each trRosetta sequence is searched separately against the UniRef50 and
UniRef90 proxy databases with MMseqs2. The default significance threshold is
E-value below 1, matching the paper figure. Output fields include query ID,
target ID, E-value, bit score, fractional identity, alignment length, query
start/end, target start/end, query length, and target length.

Per-query summaries contain:

- number of E-value-qualified hits
- maximum identity among all qualified hits
- maximum identity among hits satisfying the coverage threshold
- query and target coverage for the maximum-identity hit
- alignment length
- best E-value and bit score

Coverage is stored continuously. The primary OOD classification uses at least
80% query coverage; sensitivity analyses repeat classifications at 50%, 70%,
and 90%. A sequence is `strict_proxy_ood` only when both UniRef50 and UniRef90
have no qualifying hit at or above 30% identity under the primary coverage
threshold. This label explicitly refers to the public corpus proxy.

### 4. ESM-2 inference

Contact prediction and pseudo-perplexity run independently so either stage can
resume without recomputing the other. Contact inference uses the released
regression head and one forward pass per protein and model. Pseudo-perplexity
uses position batches selected from available GPU memory and writes one record
per protein immediately after completion.

Sequences exceeding the supported token length are not silently truncated.
Their status is recorded, and an explicitly configured windowing policy is
required before they can enter the primary analysis.

### 5. Analysis

The analysis joins dataset, MSA, UniRef50, UniRef90, contact, and perplexity
records by stable protein ID. It reports results separately for the 150M and
650M checkpoints and includes:

- Spearman and Pearson associations with bootstrap confidence intervals
- log-scaled hit-count bins comparable to the ESMFold figure
- P@L and pseudo-perplexity trends across hit, identity, coverage, and Neff bins
- partial associations controlling for sequence length and contact density
- comparison between the two model sizes
- coverage-threshold sensitivity analysis
- ranked low-depth/low-perplexity and low-identity/low-perplexity candidates
- missingness and failure summaries

Candidate rankings use robust within-length-bin z-scores and always expose the
underlying measurements. The report does not label a candidate as memorized
without independent evidence of actual training exposure.

## Output contract

Every tabular artifact uses a documented schema and stable protein ID. The main
merged result contains, at minimum:

- sequence metadata and length
- trRosetta MSA depth and Neff
- UniRef50 and UniRef90 hit counts
- maximum identity and coverage metrics
- proxy OOD labels
- 150M and 650M pseudo-perplexity
- 150M and 650M long-range P@L
- processing status and failure reason

The final report contains figures, summary tables, candidate tables, exact
configuration, provenance, and limitations. Intermediate outputs use TSV or
Parquet according to dependency availability; no new runtime dependency is
introduced solely to select a binary table format.

## Error handling and restart behavior

Downloads use partial files, retries with bounded backoff, size validation, and
atomic rename after validation. A failed or incomplete file is never marked
complete. Each compute stage writes atomically and maintains a manifest of
completed protein IDs or query batches.

Malformed sequences, missing coordinates, unsupported residues, absent MSA
fields, out-of-memory events, and MMseqs failures are recorded per protein or
batch. GPU out-of-memory handling reduces the position batch size and retries;
it does not change the scientific definition. Repeated failures terminate the
affected stage with a clear resume command.

## Testing and validation

Unit tests cover contact masks and P@L, pseudo-perplexity aggregation, identity
and coverage calculations, MMseqs parsing, OOD classification, manifests, disk
guards, and resumability. Tests use synthetic fixtures and do not require large
downloads or a GPU.

Integration validation proceeds in increasing cost:

1. Parse a tiny FASTA/PDB/MSA fixture and verify expected metrics.
2. Run MMseqs against a tiny local target and verify hit summaries.
3. Run both ESM-2 models on a few short proteins and compare contact output
   shape and pseudo-perplexity determinism across repeated runs.
4. Run an end-to-end subset and validate schemas, joins, plots, and resume.
5. Start the full run only after all preceding checks pass.

The full experiment is complete when every eligible primary-cohort protein has a
terminal status for every requested stage, aggregate outputs can be regenerated
from saved per-protein results, and the validation report records no unexplained
count mismatch or silent exclusion.

## Known limitations

- Public UniRef releases approximate, but do not reconstruct, the exact ESM-2
  training samples.
- The official public artifacts do not expose the paper's exact 14,842-protein
  evaluation ID manifest, so the primary run uses all valid released trRosetta
  proteins and labels that cohort explicitly.
- UniRef similarity therefore measures potential corpus exposure and homolog
  availability, not confirmed memorization.
- trRosetta MSA depth depends on the databases and search procedure originally
  used to construct those MSAs.
- Pseudo-perplexity is substantially more expensive than contact prediction
  because it requires one masked evaluation per residue.
- The 84 GB disk budget leaves little margin; the runner must honor sequential
  processing and the free-space guard.
