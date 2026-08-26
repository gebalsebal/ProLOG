# Task 2: nested UniRef archive streaming fix

## Root cause and RED evidence

The production stream searched the outer `uniref2021_04.tar.gz` directly for
FASTA basenames. The real release instead stores `uniref50.fasta.gz` and
`uniref90.fasta.gz` inside `uniref50.tar` and `uniref90.tar`.

The nested CLI fixture failed before the fix with:

```text
ValueError: Missing archive member basename(s): uniref50.fasta.gz, uniref90.fasta.gz
1 failed
```

## Implementation

- Added a nested streaming extractor that opens the outer source once, hashes
  every downloaded byte, and validates the complete expected size and checksum.
- Selected inner tar members are streamed directly from the outer tar member;
  neither outer nor inner archives are materialized.
- Only the exact selected FASTA basenames are written to sibling `.partial`
  files. Both outputs commit together after outer validation or roll back.
- Unsafe, duplicate, and missing selected outer and inner members are rejected.
- Extraction provenance records both resolved outer and inner member names.
- The CLI defaults to the verified 2021_04 chain:
  `uniref50.tar/uniref50.fasta.gz` and
  `uniref90.tar/uniref90.fasta.gz`; exact fixture overrides remain available.

## Verification

- `ESMFold_experiment/.venv/bin/python -m pytest ESMFold_experiment/tests/test_download.py -q`
  -> `29 passed`
- `ESMFold_experiment/.venv/bin/python -m compileall -q ESMFold_experiment/src ESMFold_experiment/scripts ESMFold_experiment/tests`
  -> exit 0
- `ESMFold_experiment/.venv-dca/bin/python -m pytest ESMFold_experiment/tests -q`
  -> `214 passed` (13 pre-existing dependency deprecation warnings)
- `git diff --check` -> clean
