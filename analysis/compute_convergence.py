#!/usr/bin/env python3
"""Compute convergence curves (performance vs number of runs) for EDBO results."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from _edbo_analysis import discover_runs, load_dataset_fitness, metrics_for_indices, mean_and_sem


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute convergence for EDBO standalone runs.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["direct_arylation", "aryl_amination"],
        choices=["direct_arylation", "aryl_amination"],
        help="Datasets to include.",
    )
    parser.add_argument("--results-dir", default="../results/standalone_edbo", help="Root results directory.")
    parser.add_argument("--data-dir", default="../data", help="Data directory containing EDBO CSVs.")
    parser.add_argument("--output-path", required=True, help="Output CSV path.")
    parser.add_argument("--max-seed", type=int, default=10**12, help="Max seed value to include.")
    parser.add_argument("--verbose", action="store_true", help="Verbose output.")
    return parser.parse_args()


def _group_key(dataset: str, backend: str, model: str) -> Tuple[str, str, str]:
    return dataset, backend, model


def main() -> None:
    args = _parse_args()
    results_dir = Path(args.results_dir)
    data_dir = Path(args.data_dir)
    if not results_dir.exists():
        raise FileNotFoundError(f"results dir not found: {results_dir}")
    if not data_dir.exists():
        raise FileNotFoundError(f"data dir not found: {data_dir}")

    all_runs = [r for r in discover_runs(results_dir, args.datasets) if r.seed <= args.max_seed]
    if not all_runs:
        raise RuntimeError("No matching run tensors found.")

    dataset_y: Dict[str, np.ndarray] = {ds: load_dataset_fitness(ds, data_dir) for ds in args.datasets}
    grouped_runs: Dict[Tuple[str, str, str], List] = {}
    for run in all_runs:
        grouped_runs.setdefault(_group_key(run.dataset, run.backend, run.model), []).append(run)

    rows = []
    for (dataset, backend, model), runs in sorted(grouped_runs.items()):
        runs = sorted(runs, key=lambda r: (r.seed, str(r.tensor_path)))
        y = dataset_y[dataset]
        run_metrics = [metrics_for_indices(run.indices, y) for run in runs]
        for n in range(1, len(run_metrics) + 1):
            subset = run_metrics[:n]
            best_final = np.array([m["best_so_far_fitness"][-1] if len(m["best_so_far_fitness"]) else 0.0 for m in subset])
            regret_final = np.array([m["regret"][-1] if len(m["regret"]) else 1.0 for m in subset])
            recall2_final = np.array([m["recall2pc"][-1] if len(m["recall2pc"]) else 0.0 for m in subset])
            recall05_final = np.array([m["recall05pc"][-1] if len(m["recall05pc"]) else 0.0 for m in subset])

            best_mean, best_sem = mean_and_sem(best_final)
            regret_mean, regret_sem = mean_and_sem(regret_final)
            recall2_mean, recall2_sem = mean_and_sem(recall2_final)
            recall05_mean, recall05_sem = mean_and_sem(recall05_final)
            rows.append(
                {
                    "dataset": dataset,
                    "backend": backend,
                    "model": model,
                    "n_samples": n,
                    "mean_final_fitness": best_mean,
                    "sem_final_fitness": best_sem,
                    "mean_final_regret": regret_mean,
                    "sem_final_regret": regret_sem,
                    "mean_final_recall2pc": recall2_mean,
                    "sem_final_recall2pc": recall2_sem,
                    "mean_final_recall05pc": recall05_mean,
                    "sem_final_recall05pc": recall05_sem,
                }
            )

    out_df = pd.DataFrame(rows)
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_path, index=False)
    print(f"Saved {len(out_df)} convergence points to {output_path}")
    if args.verbose:
        print("Datasets:", sorted(out_df["dataset"].unique()))
        print("Backends:", sorted(out_df["backend"].unique()))
        print("Models:", sorted(out_df["model"].unique()))


if __name__ == "__main__":
    main()