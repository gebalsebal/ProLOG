# RfaH recycle trace design

## Result storage

Generated results are stored outside the Git working tree. The default is
`~/storage/Protein`, resolved by `scripts/paths.py`. Set `AF_BIAS_RESULTS_DIR`
to override it for all analysis and verification scripts:

```bash
export AF_BIAS_RESULTS_DIR="$HOME/storage/Protein"
```

`trace_colabfold.py` delegates its final result-directory argument to the
installed ColabFold CLI, so both explicit output arguments should use the same
root, for example `--trace-output "$AF_BIAS_RESULTS_DIR/recycle_trace"` and
`"$AF_BIAS_RESULTS_DIR/recycle_trace/full_run"`.

The matched recycling-state factorial is stored under
`$AF_BIAS_RESULTS_DIR/state_factorial`. `scripts/run_state_factorial.py` runs
all eight F/Z combinations of `prev_pos`, `prev_pair`, and
`prev_msa_first_row` at R1 and R2 while holding the processed feature slice and
PRNG subkey fixed. The driver also verifies that the FFF endpoint exactly
matches the full trajectory computed in the same Python process.

## Chosen approach

Runtime monkey patching is used by `scripts/trace_colabfold.py`. The installed
ColabFold and AlphaFold files remain byte-for-byte unchanged. The patch exists
only in the tracing Python process and calls the same installed model parameters,
feature pipeline, JAX apply function, callback, and stopping rules.

## Why a callback alone is insufficient

The installed `RunModel.predict` callback receives the result and recycle number,
but not the selected feature slice, PRNG key, or recycling state. The wrapper
therefore mirrors the short installed recycle loop and records those values around
the unchanged compiled `self.apply` call.

## Exact MSA row provenance

A temporary `msa_row_indices` feature is inserted before the installed feature
pipeline. It is added to the installed module's in-memory MSA feature-name list
and config only for this process, so the same random sampling and extra-MSA crop
are applied to row IDs and MSA tensors. The feature is removed before `self.apply`.
Selected numeric rows are matched back to the source A3M, including duplicate
occurrences, and written in selected order with their original headers and A3M
insertions.

## Saved per pass

- selected source row indices, numeric MSA, and `selected_msa.a3m`
- MSA-related processed features and their shapes
- JAX key before splitting, next key, and pass subkey
- input and output `prev_pos`, `prev_pair`, and `prev_msa_first_row`
- predicted coordinates, distogram logits, pLDDT, PAE, and pTM metrics

`scripts/test_recycle_trace.py` verifies query position, row order, decoded row
identity, feature shapes, and output tensor shapes.

## Replay order control

For zero-feedback replay only, the same entrypoint is invoked with
`--preserve-msa-order`.  A second process-local patch replaces the installed
`sample_msa` transform with an otherwise identical gather/split that uses input
order rather than a fresh random permutation.  Because each saved pass contains
exactly 512 query-cluster rows and replay uses `max_seq=512`, no row is discarded
and no extra-MSA row exists.  The replay trace records the actual model-input row
IDs and permits byte/hash and numeric equality checks against the saved pass.
