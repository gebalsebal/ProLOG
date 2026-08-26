# ESMFold identity–perplexity experiment

This package provides the configuration and resumable filesystem foundation for
an experiment relating sequence similarity, ESM-2 pseudo-perplexity, contact
precision, and evolutionary signal. Scientific thresholds and runtime paths are
owned by `configs/experiment1.yaml`; relative paths resolve from that file's
directory.

Identity and coverage values use fractions at Python boundaries. For example,
30% identity is represented as `0.30`, not `30`.

## Development

Create an environment and install the package with its test dependencies:

```bash
python -m pip install -e '.[test]'
python -m pytest
```

The primary configuration places large downloads and derived work under
`/home/nas/ESMFold_experiment/data`. Raw inputs live below `data/raw`; later
MMseqs databases and temporary files should live below `data/work`, keeping both
on the NAS mount. The repository retains source, small manifests, reports, and
compact final tables and plots. Runtime data below a repository-local `data/raw`
or `data/work` remains ignored for fixture and override configurations.

## Dataset downloads

The trRosetta inputs use resumable `.partial` files, authoritative byte counts,
and atomic final renames:

```bash
python scripts/download_data.py --config configs/experiment1.yaml --dataset trrosetta
```

UniRef 2021_04 is streamed once and validated against its official byte count
and MD5. The outer archive contains `uniref50.tar`, `uniref90.tar`, and
`uniref100.tar`; the command streams the selected inner tar files without
materializing them and retains only `uniref50.fasta.gz` and
`uniref90.fasta.gz`. The 169 GB outer archive, both inner tar files, UniRef100,
and XML payloads are never stored permanently. Both FASTA outputs remain
`.partial` files until the complete outer archive passes validation, then commit
together or roll back together:

```bash
python scripts/download_data.py \
  --config configs/experiment1.yaml \
  --dataset uniref
```

Both modes append URL, expected and observed bytes, timestamp, checksum, final
path, and the resolved outer-to-inner archive member chain to
`manifests/downloads.jsonl`. Exact outer and inner basename flags remain
available for controlled fixture archives.

## ESM-2 GPU runtime and resumable inference

ESM-2 inference uses a dedicated, gitignored `.venv-esm2` environment. The
legacy `ESMFold/setup_esmfold.sh` installs Torch 1.12/CUDA 11.3 and is not used:
that build predates Blackwell (`sm_120`). Build and verify the pinned runtime:

```bash
ESMFold_experiment/scripts/setup_esm2_runtime.sh
```

The setup installs the official `torch==2.7.1+cu128` wheel and
`fair-esm==2.0.0`, verifies CUDA availability, device name, CUDA runtime,
compute capability `(12, 0)`, and a CUDA tensor operation. Exact wheel/model
URLs and SHA-256 checksums, the observed host versions, and the checkpoint
length metadata are tracked in `configs/esm2-runtime.json`.

Both released checkpoint files and their released contact regression heads are
cached under `/home/nas/ESMFold_experiment/models`; no weights are stored in the
repository or on its local disk. Each released checkpoint records
`max_positions=1024` and `tokens_per_sample=1024`. With BOS and EOS this permits
at most 1022 biological residues. Longer inputs are recorded as
`unsupported_length`; the runner never truncates or windows them.

Run both exact machine-readable model names resumably:

```bash
ESMFold_experiment/.venv-esm2/bin/python scripts/run_esm2.py \
  --config configs/experiment1.yaml \
  --proteins /home/nas/ESMFold_experiment/data/work/trrosetta/tables/proteins.tsv \
  --structures /home/nas/ESMFold_experiment/data/work/trrosetta/tables/structures.tsv \
  --resume
```

Contact prediction and masked pseudo-perplexity are separate inference passes.
Each authoritative `(protein_id, model_name)` checkpoint is an atomic file under
`<output>.records`; the requested JSONL output is a deterministic, locked atomic
compaction created once after all requested model passes finish. Interrupted runs
resume from pair records even when that export is absent or stale. A legacy JSONL
without its record store is rejected for explicit quarantine or migration. Only a
pseudo-perplexity CUDA OOM triggers position-batch halving; contact OOM is
recorded separately and other runtime errors remain visible.
