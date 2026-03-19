#!/usr/bin/env python3
"""Execute the standalone EDBO agent benchmark."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List

from src.campaign.agent_campaign import AgentCampaign
from src.config import LLMConfig, RunConfig
from src.data.datasets import available_datasets, load_dataset
from src.llm.providers import build_llm_client
from src.prompts import load_prompts


def _parse_args() -> argparse.Namespace:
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
    parser.add_argument("--total-budget", type=int, default=20, help="Total number of validations per run.")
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
    parser.add_argument("--model", type=str, default="gpt-4o-mini", help="Model name (API) or path/id (local).")
    parser.add_argument("--temperature", type=float, default=0.7, help="Generation temperature.")
    parser.add_argument("--max-tokens", type=int, default=1500, help="Max new tokens generated per cycle.")
    parser.add_argument("--local-files-only", action="store_true", help="Load local model files only.")

    parser.add_argument("--strict-search-space", action="store_true", default=True, help="Reject model candidates outside the search space.")
    parser.add_argument("--no-strict-search-space", action="store_false", dest="strict_search_space", help="Allow out-of-space candidates.")
    parser.add_argument("--candidate-multiplier", type=int, default=2, help="How many extra candidates to request from the model.")
    parser.add_argument(
        "--max-retries",
        type=int,
        default=5,
        help="Maximum LLM retries per cycle when not enough valid candidates are parsed.",
    )
    parser.add_argument(
        "--parallel-workers",
        type=int,
        default=4,
        help="Number of parallel (dataset, seed) runs. Use >1 for concurrent API calls.",
    )
    parser.add_argument("--verbose", action="store_true", help="Print additional logging.")
    return parser.parse_args()


def _load_seeds(args: argparse.Namespace) -> List[int]:
    if args.seeds:
        return list(args.seeds)
    start = int(args.seed_index) + 1
    return [start + i for i in range(args.runs)]


def _run_single(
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
):
    dataset = load_dataset(dataset_name, data_dir=data_dir)
    llm_client = build_llm_client(llm_cfg)
    cfg = RunConfig(
        dataset=dataset_name,
        batch_size=args.batch_size,
        total_budget=args.total_budget,
        n_init=args.n_init,
        seed=seed,
        strict_search_space=args.strict_search_space,
        candidate_multiplier=args.candidate_multiplier,
        output_dir=output_root,
        prompt_file=prompt_file,
        data_dir=data_dir,
        llm=llm_cfg,
        max_retries=args.max_retries,
        verbose=args.verbose,
    )
    cfg.validate()
    campaign = AgentCampaign(cfg=cfg, dataset=dataset, llm_client=llm_client, prompts=prompts)
    result = campaign.run()
    return dataset_name, run_idx, n_runs, result


def main() -> None:
    args = _parse_args()
    seeds = _load_seeds(args)
    prompt_file = Path(args.prompt_file)
    prompts = load_prompts(prompt_file)

    llm_cfg = LLMConfig(
        backend=args.backend,
        model=args.model,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        local_files_only=args.local_files_only,
        trust_remote_code=True,
    )
    output_root = Path(args.output_path)
    data_dir = Path("data")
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
            dataset_name, run_idx, n_runs, result = _run_single(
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
                    _run_single,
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