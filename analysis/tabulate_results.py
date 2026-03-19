#!/usr/bin/env python3
"""Tabulate EDBO standalone-agent results into timestep-level summary CSV."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from _edbo_analysis import discover_runs, load_dataset_fitness, metrics_for_indices, mean_and_sem

try:
    from human_decision_models import (
        load_game_data, train_trees, score_trajectory, indices_to_trajectory,
    )
    HAS_HUMAN_MODEL = True
except ImportError:
    HAS_HUMAN_MODEL = False


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tabulate EDBO results.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["direct_arylation", "aryl_amination"],
        choices=["direct_arylation", "aryl_amination"],
        help="Datasets to include.",
    )
    parser.add_argument("--results-dir", default="../results/standalone_edbo", help="Root results directory.")
    parser.add_argument("--data-dir", default="../data", help="Data directory containing EDBO CSVs.")
    parser.add_argument("--output", default="all_results_edbo.csv", help="Output CSV path.")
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

    runs = [r for r in discover_runs(results_dir, args.datasets) if r.seed <= args.max_seed]
    if not runs:
        raise RuntimeError("No matching run tensors found.")

    dataset_y: Dict[str, np.ndarray] = {ds: load_dataset_fitness(ds, data_dir) for ds in args.datasets}

    # ── human-likeness model (direct_arylation only) ────────
    hl_trees = hl_le = hl_lvl = da_cond_df = None
    if HAS_HUMAN_MODEL:
        game_csv = data_dir / "arylation_game_summary.csv"
        da_csv = data_dir / "direct_arylation_with_names.csv"
        if game_csv.exists() and da_csv.exists():
            game_parts = load_game_data(str(game_csv))
            hl_trees, hl_le, hl_lvl, hl_summary = train_trees(game_parts, verbose=False)
            da_cond_df = pd.read_csv(da_csv)
            parts = [f"{d}: test={s['test_acc']:.2f}" for d, s in hl_summary.items()]
            print(f"Human-likeness model loaded ({', '.join(parts)})")

    grouped: Dict[Tuple[str, str, str], List[Dict[str, np.ndarray]]] = {}
    for run in runs:
        y = dataset_y[run.dataset]
        run_metrics = metrics_for_indices(run.indices, y)

        if run.dataset == "direct_arylation" and hl_trees is not None:
            safe_idx = run.indices[(run.indices >= 0) & (run.indices < len(da_cond_df))]
            traj = indices_to_trajectory(safe_idx, da_cond_df)
            run_metrics["human_likeness"] = score_trajectory(traj, hl_trees, hl_le, hl_lvl)
        else:
            n = len(run_metrics["best_so_far_fitness"])
            run_metrics["human_likeness"] = np.full(n, np.nan)

        key = _group_key(run.dataset, run.backend, run.model)
        grouped.setdefault(key, []).append(run_metrics)

    rows = []
    for (dataset, backend, model), metric_list in sorted(grouped.items()):
        max_len = max(len(m["best_so_far_fitness"]) for m in metric_list)
        for t in range(max_len):
            best_values = np.array([m["best_so_far_fitness"][t] for m in metric_list if t < len(m["best_so_far_fitness"])])
            regret_values = np.array([m["regret"][t] for m in metric_list if t < len(m["regret"])])
            recall2_values = np.array([m["recall2pc"][t] for m in metric_list if t < len(m["recall2pc"])])
            recall05_values = np.array([m["recall05pc"][t] for m in metric_list if t < len(m["recall05pc"])])
            precision2_values = np.array([m["precision2pc"][t] for m in metric_list if t < len(m["precision2pc"])])
            precision05_values = np.array([m["precision05pc"][t] for m in metric_list if t < len(m["precision05pc"])])

            best_mean, best_sem = mean_and_sem(best_values)
            regret_mean, regret_sem = mean_and_sem(regret_values)
            recall2_mean, recall2_sem = mean_and_sem(recall2_values)
            recall05_mean, recall05_sem = mean_and_sem(recall05_values)
            precision2_mean, precision2_sem = mean_and_sem(precision2_values)
            precision05_mean, precision05_sem = mean_and_sem(precision05_values)

            hl_values = np.array([m["human_likeness"][t] for m in metric_list if t < len(m["human_likeness"])])
            hl_valid = hl_values[~np.isnan(hl_values)]
            if hl_valid.size > 0:
                hl_mean, hl_sem = mean_and_sem(hl_valid)
            else:
                hl_mean, hl_sem = np.nan, np.nan

            rows.append(
                {
                    "dataset": dataset,
                    "backend": backend,
                    "model": model,
                    "timestep": t + 1,
                    "n_runs": int(best_values.size),
                    "best_fitness_mean": best_mean,
                    "best_fitness_sem": best_sem,
                    "reget_mean": regret_mean,
                    "reget_sem": regret_sem,
                    "recall2pc_mean": recall2_mean,
                    "recall2pc_sem": recall2_sem,
                    "recall05pc_mean": recall05_mean,
                    "recall05pc_sem": recall05_sem,
                    "precision2pc_mean": precision2_mean,
                    "precision2pc_sem": precision2_sem,
                    "precision05pc_mean": precision05_mean,
                    "precision05pc_sem": precision05_sem,
                    "human_likenesss_mean": hl_mean,
                    "human_likeness_sem": hl_sem,
                }
            )

    out_df = pd.DataFrame(rows)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_path, index=False)
    print(f"Saved {len(out_df)} rows to {output_path}")
    if args.verbose:
        print("Datasets:", sorted(out_df["dataset"].unique()))
        print("Backends:", sorted(out_df["backend"].unique()))
        print("Models:", sorted(out_df["model"].unique()))


if __name__ == "__main__":
    main()