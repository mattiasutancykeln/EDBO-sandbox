# EDBO Sandbox (Minimal Repo Notes)

This repo is a small working sandbox for EDBO runs and analysis.  
No grand framework, just scripts that run.

## Setup (uv + env)

```bash
uv sync
```

Set only the keys you need for the models you call:

- `OPENAI_API_KEY` for OpenAI models (for example `gpt-4o-mini`, `gpt-5.2`)
- `ANTHROPIC_API_KEY` for Claude models (for example `claude-sonnet-4-6`)
- `LAMBDA_API_KEY` for Lambda-hosted open models (for example Qwen/DeepSeek)

Optional local-model stack:

```bash
uv sync --extra local
```

## Main usage

- Run standalone EDBO agent:
  - `uv run python execute_standalone.py ...`
- Tabulate run metrics (fitness, regret, recall/precision, human-likeness):
  - `uv run python analysis/tabulate_results.py ...`
- Convergence table:
  - `uv run python analysis/compute_convergence.py ...`

## Repo layout

- `execute_standalone.py` - main benchmark entrypoint
- `src/` - core runtime code (`campaign`, `llm`, `data`, `io`, `config`)
- `data/` - EDBO datasets (+ human game summary CSV)
- `prompts/` - prompt templates used by the agent
- `results/` - standalone run outputs
- `analysis/` - aggregation scripts, human-likeness model, notebook
- `information_leakage/` - one-shot leakage script, report, minimal docs

## Figures and analysis outputs

`analysis/human_decision_models.py` is tree-only and provides:

- `train_trees()` for per-dimension decision-tree training and evaluation
- `score_trajectory(...)` as the human-likeness scorer
- `indices_to_trajectory(...)` to map optimizer indices into scorer inputs

It writes figures under `analysis/figures/`, including:

- `convergence_by_step.png`
- `decision_graph_dim_changes.png`
- `heatmap_*.png` (selection/change heatmaps)
- `transitions_*.png` (categorical transition matrices)

`analysis/visualization.ipynb` is a minimal 3-cell notebook:

- mean fitness (+/- SEM)
- max-fitness envelope
- human-likeness (+/- SEM)

## Information leakage module

- Script: `information_leakage/information_leakage_test.py`
- Default report: `information_leakage/information_leakage_report.md`

Runs vague vs full-search-space prompts, logs raw prompts/responses, and reports matches against ground-truth optima.
