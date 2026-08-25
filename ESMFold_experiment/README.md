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

UniRef 2021_04 is never materialized as a 169 GB archive. The command streams
the complete source once, validates its official byte count and MD5, and writes
only the selected UniRef50 and UniRef90 member payloads atomically. Supply exact
member basenames discovered from authoritative archive metadata; broad patterns
and guessed permanent names are deliberately rejected:

```bash
python scripts/download_data.py \
  --config configs/experiment1.yaml \
  --dataset uniref \
  --uniref50-member-basename <exact-UniRef50-FASTA-basename> \
  --uniref90-member-basename <exact-UniRef90-FASTA-basename>
```

Both modes append URL, expected and observed bytes, timestamp, checksum, final
path, and resolved archive member names to `manifests/downloads.jsonl`.
