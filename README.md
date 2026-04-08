# EDBO Sandbox
Quick minimal implementation of our agent benchmarking module without any excess code. Prompt surfaces come from `prompts/details.yaml` with a per-seed shuffle and optional generic aliases (`--alias`); Buchwald–Hartwig runs use the five 2(a)–2(e) halide subsets (`aryl_amination_2a` … `aryl_amination_2e`). I also had CODEX runsome analysis on human expert decision patterns and implement a minimal, crude Decision tree (70 % test-accuracy on a 80/20 train-test split) that could be used to predict human-likeness 	¯\_( ͡° ͜ʖ ͡°)_/¯

Finally, I ran a quick information leakage test on gpt-4o, -5.2 and sonnet 4.6. They all appear to be familiar with the EDBO paper and the task but struggle to at least one-shot the best candidates from memory. 

## Setup (uv + env)

```bash
uv sync
```

Set only the keys you need for the models you call:

- `OPENAI_API_KEY` for OpenAI models (for example `gpt-4o-mini`, GPT-5 snapshots)
- `ANTHROPIC_API_KEY` for Claude models (for example `claude-sonnet-4-6`)
- `OPENROUTER_API_KEY` for OpenRouter-backed open models (Qwen / DeepSeek aliases on `execute_standalone.py --model`)

Optional local-model stack (directly based on the local-model api from our paper but I have not had the ability to test it in this implementation):

```bash
uv sync --extra local
```

## Main usage

- Run standalone EDBO agent:
  - `uv run python execute_standalone.py ...`
  - `--backend` `api` or `local` (default `api`); `--parallel-workers` defaults to `3` (`1` forced for `local`).
  - Default `--model` is `gpt-5-2025-08-07` (aliases normalize; OpenRouter needs `OPENROUTER_API_KEY`). Optional `--alias`, `--max-context-chars`. Each run shares `benchmark_id` + `agent_analysis/llm_trace_bank.jsonl` under `--output-path`.
- Tabulate run metrics (fitness, regret, recall/precision, human-likeness):
  - `uv run python analysis/tabulate_results.py ...` — also writes `<output_stem>_conv.csv` for convergence.

### Minimal run -> tabulate -> plot flow

```bash
# 1) Run benchmark(s)
uv run python execute_standalone.py \
  --datasets direct_arylation aryl_amination_2a \
  --mode agent \
  --backend api \
  --model gpt-4o-mini \
  --data-dir data \
  --output-dir results/standalone_edbo

# 2) Tabulate metrics across run folders (main CSV + *_conv.csv for convergence)
uv run python analysis/tabulate_results.py \
  --results-dir results/standalone_edbo \
  --data-dir data \
  --output analysis/all_results_edbo.csv

# 3) (Optional) Convergence-only pass if you already have the main table
uv run python analysis/compute_convergence.py \
  --results-dir results/standalone_edbo \
  --data-dir data \
  --output-path analysis/convergence_edbo.csv
```

Then open `analysis/visualization.ipynb` and load `analysis/all_results_edbo.csv`.

## Repo layout

- `execute_standalone.py` - main benchmark entrypoint
- `src/` - core runtime (`campaign` incl. prompt assembly + logging, `llm` incl. `model_registry` / response parsing, `data` incl. subsets + scramble helpers, `io`, `config`)
- `data/` - EDBO datasets (+ human game summary CSV)
- `prompts/` - `edbo_agent_prompts.yaml` templates plus `details.yaml` (task text and search-space sources)
- `results/` - standalone run outputs (`run_metadata.json`, `campaign_history.json`, index `*.json`, optional `llm_transcript.txt`, …)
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
