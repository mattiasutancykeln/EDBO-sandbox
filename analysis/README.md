# EDBO Analysis Scripts

This directory contains EDBO-specific analysis utilities for standalone agent runs.

Information leakage testing has been moved to `information_leakage/`.

Dataset ids for the CLIs are centralized in `benchmark_datasets.py` (superset of `src.data.datasets.available_datasets()` plus legacy tabulation names).

## Supported datasets

- `direct_arylation`
- `aryl_amination_2a` … `aryl_amination_2e` (Buchwald–Hartwig subsets from the paper grid)
- Tabulation-only / legacy: `aryl_amination` (full grid CSV), `direct_arylation_dft` (canonicalized to `direct_arylation` in plots)

The scripts assume runs were produced by `execute_standalone.py` and saved under:

```
results/
  standalone_edbo/
    <dataset>/
      agent-<backend>-<model>-b<batch>-t<budget>-n<n_init>-s<seed>/
        run_metadata.json
        campaign_history.json
        *indices.json  (or legacy *indices.pt)
```

## 1) Tabulate timestep metrics

`tabulate_results.py` computes timestep-level aggregated metrics across runs:

- best-so-far fitness
- regret (`1 - best_so_far_fitness`)
- recall at top 2% and top 0.5%
- precision at top 2% and top 0.5%
- human-likeness where a scorer exists (`direct_arylation` vs `arylation_game_summary.csv`)
- optional synthetic **Random** baseline rows (Monte Carlo; disable with `--no-random-baseline`)

It also writes a convergence table next to `--output`, named `<stem>_conv.csv`.

Example (from repo root):

```bash
python analysis/tabulate_results.py \
  --results-dir results/standalone_edbo \
  --data-dir data \
  --output analysis/all_results_edbo.csv
```

## 2) Convergence over number of runs

`compute_convergence.py` computes final-step metric convergence as `n_samples` grows
from 1 to N runs per `(dataset, backend, model)` group. Use this if you only need
convergence without re-tabulating the main timestep CSV (otherwise `tabulate_results.py`
already emits `*_conv.csv`).

Example:

```bash
python analysis/compute_convergence.py \
  --results-dir results/standalone_edbo \
  --data-dir data \
  --output-path analysis/convergence_edbo.csv
```
