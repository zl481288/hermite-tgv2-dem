# Results

## `v3.1_locked/`

This directory contains the sealed v3.1 fresh-holdout artifacts produced before
inspecting holdout outcomes. It includes:

- `v31_method_summary.csv`: method-level pooled summaries;
- `v31_tile_summary.csv`: tile-level summaries;
- `v31_cell_metrics.csv`: all method-cell records;
- `v31_paired_contrasts.csv`: paired tile/cell contrasts and intervals;
- `v31_mad_filter_audit.csv`: MAD detection and false-rejection audit;
- `v31_staircase_audit.csv`: staircase-index audit;
- `v31_rng_audit.csv`: deterministic RNG audit;
- `v31_solver_weight_audit.csv`: solver-weight audit;
- `v31_kernel_parity.json`: Fourier/kernel consistency checks;
- `v31_run_audit.json`: runtime and output audit;
- `v31_decision.json`: machine-readable terminal decision;
- `v31_holdout_protocol.json`: locked acquisition and analysis protocol;
- `source_hashes.json`: hashes of the executed source files;
- `V3_1_HOLDOUT_REPORT.md` and `V3_1_HOLDOUT_DECISION.md`;
- `paper_a_v3_1_run.log`;
- `saved_dems_for_plots/`: selected reconstructed arrays used by the figure script.

The terminal decision was `NO_CONFIRMATORY_GO`: the principal corruption,
cross-region, clean non-inferiority, HC-protection, convergence, and runtime
checks passed, while the pre-registered flat-tile staircase relative-tolerance
gate did not pass for every cell.

## Generated run directories

`v3.1_prepared/` and `v3.1_run/` are created by `../run_v31.py` and are ignored by
Git. They prevent a recomputation from overwriting the locked artifacts.
