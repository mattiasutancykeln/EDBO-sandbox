#!/usr/bin/env python3
"""Tabulate EDBO standalone-agent results into timestep-level summary CSV."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from benchmark_datasets import TABULATION_DATASETS, tabulation_dataset_choices
from _edbo_analysis import (
    RunRecord,
    canonical_dataset_name,
    discover_runs,
    filter_tabulable_runs,
    fitness_vector_for_random_mc_baseline,
    load_fitness_for_tabulation,
    mean_and_sem,
    metrics_for_indices,
    monte_carlo_random_metric_curves,
)
from compute_convergence import build_convergence_dataframe
from human_decision_models import indices_to_trajectory, load_direct_arylation_human_scorer, score_trajectory

_HL_SCORER_DIRECT: tuple | None = None


def _direct_arylation_human_scorer(game_csv: Path):
    global _HL_SCORER_DIRECT
    if _HL_SCORER_DIRECT is None:
        if not game_csv.is_file():
            raise FileNotFoundError(
                f"Human-likeness needs arylation game CSV at {game_csv} "
                "(direct_arylation agent trajectories only)."
            )
        _HL_SCORER_DIRECT = load_direct_arylation_human_scorer(game_csv)
    return _HL_SCORER_DIRECT


def _monte_carlo_random_human_likeness(
    y: np.ndarray,
    horizon: int,
    n_replicates: int,
    seed: int,
    condition_df: pd.DataFrame,
    scorer: tuple,
) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y, dtype=float)
    n = int(y.size)
    if n == 0 or horizon < 1 or n_replicates < 1:
        z = np.zeros(0, dtype=float)
        return z, z
    t_h = min(int(horizon), n)
    rng = np.random.default_rng(seed)
    stack = np.full((n_replicates, t_h), np.nan, dtype=float)
    for rep in range(n_replicates):
        perm = rng.permutation(n)[:t_h]
        hl = _human_likeness_per_step_direct_arylation(perm, condition_df, scorer)
        L = min(len(hl), t_h)
        stack[rep, :L] = hl[:L]
    mean_v = np.zeros(t_h, dtype=float)
    sem_v = np.zeros(t_h, dtype=float)
    for t in range(t_h):
        col = stack[:, t]
        valid = col[~np.isnan(col)]
        if valid.size == 0:
            mean_v[t] = np.nan
            sem_v[t] = np.nan
        else:
            m, s = mean_and_sem(valid)
            mean_v[t] = m
            sem_v[t] = s
    return mean_v, sem_v


def _human_likeness_per_step_direct_arylation(
    indices: np.ndarray,
    condition_df: pd.DataFrame,
    scorer: tuple,
) -> np.ndarray:
    trees, le, lvl = scorer
    traj = indices_to_trajectory(indices, condition_df)
    scores = score_trajectory(traj, trees, le, lvl)
    n = len(indices)
    out = np.full(n, np.nan)
    for t in range(min(n, len(scores))):
        out[t] = scores[t]
    return out


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tabulate EDBO results.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=tabulation_dataset_choices(),
        choices=list(TABULATION_DATASETS),
        help="Benchmark dataset ids (agent grids; raw statistical runs are skipped).",
    )
    parser.add_argument("--results-dir", default="../results/standalone_edbo", help="Root results directory.")
    parser.add_argument("--data-dir", default="../data", help="Data directory containing EDBO CSVs.")
    parser.add_argument("--output", default="all_results_edbo.csv", help="Output CSV path.")
    parser.add_argument("--max-seed", type=int, default=10**12, help="Max seed value to include.")
    parser.add_argument(
        "--random-mc-replicates",
        type=int,
        default=10_000,
        help="Monte Carlo replicates for the synthetic Random baseline rows (per dataset).",
    )
    parser.add_argument(
        "--random-mc-seed",
        type=int,
        default=0,
        help="RNG seed for Random baseline Monte Carlo.",
    )
    parser.add_argument(
        "--no-random-baseline",
        action="store_true",
        help="Omit synthetic Random baseline rows from the CSV.",
    )
    parser.add_argument("--verbose", action="store_true", help="Verbose output.")
    return parser.parse_args()


def _group_key(dataset: str, backend: str, model: str, acquisition: str) -> Tuple[str, str, str, str]:
    return dataset, backend, model, acquisition


def main() -> None:
    args = _parse_args()
    results_dir = Path(args.results_dir)
    data_dir = Path(args.data_dir)
    if not results_dir.exists():
        raise FileNotFoundError(f"results dir not found: {results_dir}")
    if not data_dir.exists():
        raise FileNotFoundError(f"data dir not found: {data_dir}")

    runs = [r for r in discover_runs(results_dir, args.datasets) if r.seed <= args.max_seed]
    runs = filter_tabulable_runs(runs, warn=True)
    if not runs:
        raise RuntimeError(
            "No tabulable runs after skipping raw statistical bundles. "
            "Point --results-dir at agent output, or use pre-tabulated CSVs for statistical rows."
        )

    condition_df_direct: pd.DataFrame | None = None
    hl_scorer = None
    if any(canonical_dataset_name(r.dataset) == "direct_arylation" for r in runs):
        condition_df_direct = pd.read_csv(data_dir / "direct_arylation_with_names.csv")
        hl_scorer = _direct_arylation_human_scorer(data_dir / "arylation_game_summary.csv")

    runs_by_canon: Dict[str, List[RunRecord]] = {}
    for run in runs:
        runs_by_canon.setdefault(canonical_dataset_name(run.dataset), []).append(run)

    grouped: Dict[Tuple[str, str, str, str], List[Dict[str, np.ndarray]]] = {}
    for run in runs:
        y = load_fitness_for_tabulation(run, data_dir)
        run_metrics = metrics_for_indices(run.indices, y)
        n = len(run_metrics["best_so_far_fitness"])
        if (
            canonical_dataset_name(run.dataset) == "direct_arylation"
            and condition_df_direct is not None
            and hl_scorer is not None
        ):
            run_metrics["human_likeness"] = _human_likeness_per_step_direct_arylation(
                run.indices, condition_df_direct, hl_scorer
            )
        else:
            run_metrics["human_likeness"] = np.full(n, np.nan)

        canon = canonical_dataset_name(run.dataset)
        key = _group_key(canon, run.backend, run.model, run.acquisition)
        grouped.setdefault(key, []).append(run_metrics)

    rows = []
    for (dataset, backend, model, acquisition), metric_list in sorted(grouped.items()):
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
                    "acquisition": acquisition,
                    "timestep": t + 1,
                    "n_runs": int(best_values.size),
                    "best_fitness_mean": best_mean,
                    "best_fitness_sem": best_sem,
                    "regret_mean": regret_mean,
                    "regret_sem": regret_sem,
                    "recall2pc_mean": recall2_mean,
                    "recall2pc_sem": recall2_sem,
                    "recall05pc_mean": recall05_mean,
                    "recall05pc_sem": recall05_sem,
                    "precision2pc_mean": precision2_mean,
                    "precision2pc_sem": precision2_sem,
                    "precision05pc_mean": precision05_mean,
                    "precision05pc_sem": precision05_sem,
                    "human_likeness_mean": hl_mean,
                    "human_likeness_sem": hl_sem,
                }
            )

    max_t_by_dataset: Dict[str, int] = {}
    for (dataset, _b, _m, _a), metric_list in grouped.items():
        ml = max(len(m["best_so_far_fitness"]) for m in metric_list)
        max_t_by_dataset[dataset] = max(max_t_by_dataset.get(dataset, 0), ml)

    if not args.no_random_baseline and args.random_mc_replicates > 0:
        n_mc = int(args.random_mc_replicates)
        mc_seed = int(args.random_mc_seed)
        for canon_ds in sorted(max_t_by_dataset.keys()):
            t_max = max_t_by_dataset[canon_ds]
            canon_runs = runs_by_canon.get(canon_ds, [])
            y = fitness_vector_for_random_mc_baseline(canon_ds, canon_runs, data_dir)
            if y.size == 0 or t_max < 1:
                continue
            t_mc = min(t_max, int(y.size))
            curves = monte_carlo_random_metric_curves(y, t_mc, n_mc, mc_seed)
            bm, bs = curves["best_so_far_fitness"]
            rm, rs = curves["regret"]
            r2m, r2s = curves["recall2pc"]
            r05m, r05s = curves["recall05pc"]
            p2m, p2s = curves["precision2pc"]
            p05m, p05s = curves["precision05pc"]
            if (
                canon_ds == "direct_arylation"
                and condition_df_direct is not None
                and hl_scorer is not None
            ):
                hlm, hls = _monte_carlo_random_human_likeness(
                    y, t_mc, n_mc, mc_seed, condition_df_direct, hl_scorer
                )
            else:
                hlm = np.full(t_mc, np.nan)
                hls = np.full(t_mc, np.nan)
            for t in range(t_max):
                j = min(t, t_mc - 1)
                rows.append(
                    {
                        "dataset": canon_ds,
                        "backend": "baseline",
                        "model": "mc_uniform_sequential",
                        "acquisition": "",
                        "timestep": t + 1,
                        "n_runs": n_mc,
                        "best_fitness_mean": float(bm[j]),
                        "best_fitness_sem": float(bs[j]),
                        "regret_mean": float(rm[j]),
                        "regret_sem": float(rs[j]),
                        "recall2pc_mean": float(r2m[j]),
                        "recall2pc_sem": float(r2s[j]),
                        "recall05pc_mean": float(r05m[j]),
                        "recall05pc_sem": float(r05s[j]),
                        "precision2pc_mean": float(p2m[j]),
                        "precision2pc_sem": float(p2s[j]),
                        "precision05pc_mean": float(p05m[j]),
                        "precision05pc_sem": float(p05s[j]),
                        "human_likeness_mean": float(hlm[j]) if np.isfinite(hlm[j]) else np.nan,
                        "human_likeness_sem": float(hls[j]) if np.isfinite(hls[j]) else np.nan,
                    }
                )
            if args.verbose:
                print(
                    f"Random baseline: dataset={canon_ds} horizon={t_max} mc={n_mc} |Omega|={y.size} seed={mc_seed}"
                )

    out_df = pd.DataFrame(rows)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_path, index=False)
    print(f"Saved {len(out_df)} rows to {output_path}")

    conv_path = output_path.with_name(f"{output_path.stem}_conv.csv")
    conv_df = build_convergence_dataframe(data_dir, args.datasets, results_dir, max_seed=args.max_seed)
    if conv_df.empty:
        print(f"No convergence rows (skipped {conv_path})")
    else:
        conv_df.to_csv(conv_path, index=False)
        print(f"Saved {len(conv_df)} convergence rows to {conv_path}")

    if args.verbose:
        print("Datasets:", sorted(out_df["dataset"].unique()))
        print("Backends:", sorted(out_df["backend"].unique()))
        print("Models:", sorted(out_df["model"].unique()))
        if "acquisition" in out_df.columns:
            print("Acquisitions:", sorted(out_df["acquisition"].unique()))


if __name__ == "__main__":
    main()
