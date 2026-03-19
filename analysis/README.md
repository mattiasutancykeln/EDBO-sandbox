# EDBO Analysis Scripts

This directory contains EDBO-specific analysis utilities for standalone agent runs.

Information leakage testing has been moved to `information_leakage/`.

## Supported datasets

- `direct_arylation`
- `aryl_amination`

The scripts assume runs were produced by `execute_standalone.py` and saved under:

```
results/
  standalone_edbo/
    <dataset>/
      <run-folder>/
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

Example:

```bash
python analysis/tabulate_results.py \
  --results-dir results/standalone_edbo \
  --data-dir data \
  --output analysis/all_results_edbo.csv
```

## 2) Convergence over number of runs

`compute_convergence.py` computes final-step metric convergence as `n_samples` grows
from 1 to N runs per `(dataset, backend, model)` group.

Example:

```bash
python analysis/compute_convergence.py \
  --results-dir results/standalone_edbo \
  --data-dir data \
  --output-path analysis/convergence_edbo.csv
```