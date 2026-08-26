# Task 8 Fix 1 Implementation Report

## Scope

Addressed the four Task 8 review findings in the analysis pipeline while
preserving existing output contracts.

## Changes

- Fixed the default expected model set to exactly
  `esm2_t30_150M_UR50D` and `esm2_t33_650M_UR50D`.
- Added missing rows for either default model even when that model is wholly
  absent from the ESM-2 input.
- Rejected observed or requested model names outside the two supported exact
  checkpoint names, including the `700M` alias.
- Made the CLI use the same two defaults when `--model` is omitted while
  preserving explicit `--model` replacement behavior.
- Changed evolutionary bottom-decile selection to ordinal
  `rank / N <= 0.10`, implemented as `floor(N * 0.10)`, while retaining
  the default minimum stratum size of 20.
- Combined sequence and evolutionary labels with pandas nullable boolean
  Kleene AND.
- Published component median, MAD, and zero-MAD handling flags alongside each
  candidate component z-score for every model and length-bin group.

## TDD Evidence

The new contract suite was run before implementation:

- `.venv/bin/python -m pytest tests/test_analysis_contracts.py -q`
- Result: 18 failed and 1 passed for the expected missing behaviors.
- The N=30 boundary passed before the fix because both ceil and floor select
  three rows there; N=21 and N=29 failed and distinguished the policy.

After implementation:

- `.venv/bin/python -m pytest tests/test_analysis_contracts.py -q`
- Result: 19 passed.
- An additional explicit CLI override regression test was observed failing,
  then passed after the argparse action fix.

## Verification

- Targeted analysis and plot suite:
  `.venv-dca/bin/python -m pytest tests/test_analysis.py tests/test_analysis_contracts.py tests/test_analysis_density.py tests/test_analysis_tables.py tests/test_plots.py -q`
  -> 29 passed.
- Full suite excluding the concurrent download RED:
  `.venv-dca/bin/python -m pytest -q --ignore=tests/test_download.py`
  -> 185 passed.
- Compilation:
  `.venv-dca/bin/python -m compileall -q src scripts tests`
  -> exit 0.
- Owned-file diff check:
  `git diff --check -- <owned files>`
  -> exit 0.

## External RED

The unfiltered full suite reached 206 passed and one failure in
`tests/test_download.py::test_download_cli_uses_local_sources_and_writes_jsonl_provenance`.
The parent agent confirmed this is another agent's intentional RED work in the
download lane. No download files were modified, staged, or included in this
Task 8 fix.
