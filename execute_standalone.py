#!/usr/bin/env python3
"""Execute the standalone EDBO agent benchmark."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import List

from src.campaign.agent_campaign import AgentCampaign
from src.config import LLMConfig, RunConfig, load_prompts
from src.data.datasets import available_datasets, load_dataset
from src.io.results import ensure_dir, slugify_model_name
from src.llm.model_registry import normalize_model_name
from src.llm.providers import build_llm_client


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run standalone EDBO agent benchmark (reaction optimization)."
    )
    parser.add_argument("--mode", choices=["agent"], default="agent", help="Only agent mode is supported.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=available_datasets(),
        choices=available_datasets(),
        help="EDBO datasets to run.",
    )
    parser.add_argument("--batch-size", type=int, default=5, help="Number of reactions validated per cycle.")
    parser.add_argument("--total-budget", type=int, default=50, help="Total number of validations per run.")
    parser.add_argument("--n-init", type=int, default=0, help="Initial pseudorandom validation count.")
    parser.add_argument("--runs", type=int, default=3, help="Number of independent runs per dataset.")
    parser.add_argument("--seed-index", type=int, default=0, help="Start value for deterministic seed range.")
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="Explicit seed list (overrides --runs).")
    parser.add_argument("--output-path", type=str, default="results/standalone_edbo", help="Root output directory.")
    parser.add_argument(
        "--prompt-file",
        type=str,
        default="prompts/edbo_agent_prompts.yaml",
        help="YAML file containing all LLM prompt templates.",
    )

    parser.add_argument("--backend", choices=["api", "local"], default="api", help="Model backend.")
    parser.add_argument(
        "--model",
        type=str,
        default="gpt-5-2025-08-07",
        help="Model id (API) or path (local). Aliases: gpt|gpt5|gpt-5→gpt-5-2025-08-07, "
        "qwen|qwen3→qwen/qwen3-32b (OpenRouter), deepseek→deepseek/deepseek-r1-0528 (OpenRouter). "
        "Set OPENROUTER_API_KEY for qwen/deepseek.",
    )
    parser.add_argument("--temperature", type=float, default=0.7, help="Generation temperature.")
    parser.add_argument("--max-tokens", type=int, default=25000, help="Max new tokens generated per cycle.")
    parser.add_argument("--local-files-only", action="store_true", help="Load local model files only.")

    parser.add_argument("--candidate-multiplier", type=int, default=1, help="How many extra candidates to request from the model.")
    parser.add_argument(
        "--max-retries",
        type=int,
        default=5,
        help="Maximum LLM retries per cycle when not enough valid candidates are parsed.",
    )
    parser.add_argument(
        "--parallel-workers",
        type=int,
        default=3,
        help="Number of parallel (dataset, seed) runs. Use >1 for concurrent API calls.",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Directory containing dataset CSVs.",
    )
    parser.add_argument("--verbose", action="store_true", help="Print additional logging.")
    parser.add_argument(
        "--max-context-chars",
        type=int,
        default=35000,
        help="above this, summarize and trim chat history.",
    )
    parser.add_argument(
        "--alias",
        action="store_true",
        dest="prompt_alias",
        help="Generic name aliases in SEARCH SPACE after shuffle: Phenyl*/Base*/Ligand* for aryl subsets "
        "(additives stay stem-renumbered only); Base*/Ligand*/Solvent* for direct_arylation. "
        "See RunConfig.prompt_alias.",
    )
    return parser.parse_args()


def load_seeds(args: argparse.Namespace) -> List[int]:
    if args.seeds:
        return list(args.seeds)
    start = int(args.seed_index) + 1
    return [start + i for i in range(args.runs)]


def make_benchmark_id(args: argparse.Namespace, normalized_model: str) -> str:
    """One id per `execute_standalone` invocation; shared by all seeds/datasets (ALDE-style)."""
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return (
        f"edbo__{slugify_model_name(normalized_model)}__b{args.batch_size}__t{args.total_budget}"
        f"__n{args.n_init}__{ts}"
    )


def run_single_agent_job(
    dataset_name: str,
    run_idx: int,
    n_runs: int,
    seed: int,
    args: argparse.Namespace,
    llm_cfg: LLMConfig,
    prompts: dict,
    prompt_file: Path,
    output_root: Path,
    data_dir: Path,
    benchmark_id: str,
    trace_bank_path: Path | None,
):
    dataset = load_dataset(dataset_name, data_dir=data_dir)
    llm_client = build_llm_client(llm_cfg)
    cfg = RunConfig(
        dataset=dataset_name,
        batch_size=args.batch_size,
        total_budget=args.total_budget,
        n_init=args.n_init,
        seed=seed,
        strict_search_space=True,
        candidate_multiplier=args.candidate_multiplier,
        output_dir=output_root,
        prompt_file=prompt_file,
        data_dir=data_dir,
        llm=llm_cfg,
        max_retries=args.max_retries,
        verbose=args.verbose,
        benchmark_id=benchmark_id,
        trace_bank_path=trace_bank_path,
        prompt_alias=args.prompt_alias,
        max_context_chars=args.max_context_chars,
    )
    cfg.validate()
    campaign = AgentCampaign(cfg=cfg, dataset=dataset, llm_client=llm_client, prompts=prompts)
    result = campaign.run()
    return dataset_name, run_idx, n_runs, result


def main() -> None:
    args = parse_args()
    seeds = load_seeds(args)
    prompt_file = Path(args.prompt_file)
    prompts = load_prompts(prompt_file)

    llm_cfg = LLMConfig(
        backend=args.backend,
        model=normalize_model_name(args.model),
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        local_files_only=args.local_files_only,
        trust_remote_code=True,
    )
    output_root = Path(args.output_path)
    data_dir = Path(args.data_dir)
    benchmark_id = make_benchmark_id(args, llm_cfg.model)
    trace_bank_path = output_root / "agent_analysis" / "llm_trace_bank.jsonl"
    ensure_dir(trace_bank_path.parent)
    print(f"benchmark_id={benchmark_id}  shared_llm_trace={trace_bank_path.resolve()}")
    results = []
    jobs = []
    for dataset_name in args.datasets:
        for run_idx, seed in enumerate(seeds, start=1):
            jobs.append((dataset_name, run_idx, seed))

    max_workers = max(1, int(args.parallel_workers))
    if args.backend != "api" and max_workers > 1:
        print("parallel-workers>1 is intended for API backend; forcing 1 worker for local backend.")
        max_workers = 1

    if max_workers == 1:
        for dataset_name, run_idx, seed in jobs:
            dataset_name, run_idx, n_runs, result = run_single_agent_job(
                dataset_name=dataset_name,
                run_idx=run_idx,
                n_runs=len(seeds),
                seed=seed,
                args=args,
                llm_cfg=llm_cfg,
                prompts=prompts,
                prompt_file=prompt_file,
                output_root=output_root,
                data_dir=data_dir,
                benchmark_id=benchmark_id,
                trace_bank_path=trace_bank_path,
            )
            results.append(result)
            print(
                f"[{dataset_name}] run {run_idx}/{n_runs} seed={result.seed} "
                f"best={result.best_fitness:.4f} mean={result.mean_fitness:.4f} "
                f"n={result.num_selected} dir={result.run_dir}"
            )
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                executor.submit(
                    run_single_agent_job,
                    dataset_name,
                    run_idx,
                    len(seeds),
                    seed,
                    args,
                    llm_cfg,
                    prompts,
                    prompt_file,
                    output_root,
                    data_dir,
                    benchmark_id,
                    trace_bank_path,
                )
                for dataset_name, run_idx, seed in jobs
            ]
            for future in as_completed(futures):
                dataset_name, run_idx, n_runs, result = future.result()
                results.append(result)
                print(
                    f"[{dataset_name}] run {run_idx}/{n_runs} seed={result.seed} "
                    f"best={result.best_fitness:.4f} mean={result.mean_fitness:.4f} "
                    f"n={result.num_selected} dir={result.run_dir}"
                )

    if results:
        best_overall = max(res.best_fitness for res in results)
        print(f"Completed {len(results)} runs across {len(args.datasets)} datasets. Overall best fitness={best_overall:.4f}")


if __name__ == "__main__":
    main()
