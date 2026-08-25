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

Large downloads and generated results below `data/raw`, `data/work`, and
`results` are intentionally excluded from version control. Configuration,
source code, tests, and compact provenance manifests remain trackable.
