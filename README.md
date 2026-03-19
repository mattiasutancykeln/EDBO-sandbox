# EDBO Sandbox
Quick minimal implementation of our agent benchmarking module without any excess code. I also had CODEX runsome analysis on human expert decision patterns and implement a minimal, crude Decision tree (70 % test-accuracy on a 80/20 train-test split) that could be used to predict human-likeness 	¯\_( ͡° ͜ʖ ͡°)_/¯

Finally, I ran a quick information leakage test on gpt-4o, -5.2 and sonnet 4.6. They all appear to be familliar with the EDBO paper and the task but struggle to at least one-shot the best candidates from memory. 

## Setup (uv + env)

```bash
uv sync
```

Set only the keys you need for the models you call:

- `OPENAI_API_KEY` for OpenAI models (for example `gpt-4o-mini`, `gpt-5.2`)
- `ANTHROPIC_API_KEY` for Claude models (for example `claude-sonnet-4-6`)
- `LAMBDA_API_KEY` for Lambda-hosted open models (for example Qwen/DeepSeek)

Optional local-model stack (directly based on the local-model api from our paper but I have not had the ability to test it in this implementation):

```bash
uv sync --extra local
```

## Main usage

- Run standalone EDBO agent:
  - `uv run python execute_standalone.py ...`
  - `--parallel-workers` defaults to `4` (set it lower/higher to control concurrent API runs).
- Tabulate run metrics (fitness, regret, recall/precision, human-likeness):
  - `uv run python analysis/tabulate_results.py ...`

### Minimal run -> tabulate -> plot flow

```bash
# 1) Run benchmark(s)
uv run python execute_standalone.py \
  --datasets direct_arylation aryl_amination \
  --mode agent \
  --llm-backend api \
  --model gpt-4o-mini \
  --data-dir data \
  --output-dir results/standalone_edbo

# 2) Tabulate metrics across run folders (this creates the CSV used by plotting)
uv run python analysis/tabulate_results.py \
  --results-dir results/standalone_edbo \
  --data-dir data \
  --output analysis/all_results_edbo.csv

# 3) (Optional) Compute run-count convergence curves
uv run python analysis/compute_convergence.py \
  --results-dir results/standalone_edbo \
  --data-dir data \
  --output-path analysis/convergence_edbo.csv
```

Then open `analysis/visualization.ipynb` and load `analysis/all_results_edbo.csv`.

## Repo layout

- `execute_standalone.py` - main benchmark entrypoint
- `src/` - core runtime code (`campaign`, `llm`, `data`, `io`, `config`)
- `data/` - EDBO datasets (+ human game summary CSV)
- `prompts/` - prompt templates used by the agent
- `results/` - standalone run outputs
- `analysis/` - aggregation scripts, human-likeness model, notebook
- `information_leakage/` - one-shot leakage script, report, minimal docs

## Figures and analysis outputs

`analysis/human_decision_models.py` is a simpler tree and provides:

- `train_trees()` for per-dimension decision-tree training and evaluation
- `score_trajectory(...)` as the human-likeness scorer
- `indices_to_trajectory(...)` to map optimizer indices into scorer inputs

It writes figures under `analysis/figures/`, including:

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
