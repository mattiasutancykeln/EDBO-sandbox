#!/usr/bin/env python3
"""Compute convergence curves (performance vs number of runs) for EDBO results."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple, Union

import numpy as np
import pandas as pd

_ANALYSIS_DIR = Path(__file__).resolve().parent
_EDBO_ROOT = _ANALYSIS_DIR.parent
if str(_EDBO_ROOT) not in sys.path:
    sys.path.insert(0, str(_EDBO_ROOT))
if str(_ANALYSIS_DIR) not in sys.path:
    sys.path.insert(0, str(_ANALYSIS_DIR))

from benchmark_datasets import TABULATION_DATASETS, tabulation_dataset_choices
from _edbo_analysis import (
    canonical_dataset_name,
    discover_runs,
    filter_tabulable_runs,
    load_fitness_for_tabulation,
    mean_and_sem,
    metrics_for_indices,
)

_CONVERGENCE_DATASETS = list(TABULATION_DATASETS)

ResultsDirSpec = Union[Path, Sequence[Path]]


def build_convergence_dataframe(
    data_dir: Path,
    datasets: Iterable[str],
    results_dirs: ResultsDirSpec,
    *,
    max_seed: int = 10**12,
) -> pd.DataFrame:
    dirs: List[Path] = [results_dirs] if isinstance(results_dirs, Path) else list(results_dirs)
    all_runs = [r for rd in dirs if rd.is_dir() for r in discover_runs(rd, datasets) if r.seed <= max_seed]
    all_runs = filter_tabulable_runs(all_runs, warn=True)
    if not all_runs:
        return pd.DataFrame()

    grouped_runs: Dict[Tuple[str, str, str, str], List] = {}
    for run in all_runs:
        canon = canonical_dataset_name(run.dataset)
        grouped_runs.setdefault(_group_key(canon, run.backend, run.model, run.acquisition), []).append(run)

    y_cache: Dict[Tuple[str, str], np.ndarray] = {}

    rows: List[dict] = []
    for (dataset, backend, model, acquisition), runs in sorted(grouped_runs.items()):
        runs = sorted(runs, key=lambda r: (r.seed, str(r.tensor_path)))
        y_key = (dataset, backend)
        if y_key not in y_cache:
            y_cache[y_key] = load_fitness_for_tabulation(runs[0], data_dir)
        y = y_cache[y_key]
        run_metrics = [metrics_for_indices(run.indices, y) for run in runs]
        for n in range(1, len(run_metrics) + 1):
            subset = run_metrics[:n]
            best_final = np.array(
                [m["best_so_far_fitness"][-1] if len(m["best_so_far_fitness"]) else 0.0 for m in subset],
                dtype=float,
            )
            regret_final = np.array([m["regret"][-1] if len(m["regret"]) else 1.0 for m in subset])
            recall2_final = np.array([m["recall2pc"][-1] if len(m["recall2pc"]) else 0.0 for m in subset])
            recall05_final = np.array([m["recall05pc"][-1] if len(m["recall05pc"]) else 0.0 for m in subset])

            best_mean, best_sem = mean_and_sem(best_final)
            regret_mean, regret_sem = mean_and_sem(regret_final)
            recall2_mean, recall2_sem = mean_and_sem(recall2_final)
            recall05_mean, recall05_sem = mean_and_sem(recall05_final)
            var_best = float(np.var(best_final, ddof=1)) if n > 1 else float("nan")
            var_r2 = float(np.var(recall2_final, ddof=1)) if n > 1 else float("nan")

            rows.append(
                {
                    "dataset": dataset,
                    "backend": backend,
                    "model": model,
                    "acquisition": acquisition,
                    "n_samples": n,
                    "mean_final_fitness": best_mean,
                    "sem_final_fitness": best_sem,
                    "var_final_fitness": var_best,
                    "mean_final_regret": regret_mean,
                    "sem_final_regret": regret_sem,
                    "mean_final_recall2pc": recall2_mean,
                    "sem_final_recall2pc": recall2_sem,
                    "var_final_recall2pc": var_r2,
                    "mean_final_recall05pc": recall05_mean,
                    "sem_final_recall05pc": recall05_sem,
                }
            )

    return pd.DataFrame(rows)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute convergence for EDBO standalone runs.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=tabulation_dataset_choices(),
        choices=_CONVERGENCE_DATASETS,
        help="Dataset ids (raw statistical runs are skipped).",
    )
    parser.add_argument("--results-dir", default="../results/standalone_edbo", help="Root results directory.")
    parser.add_argument("--data-dir", default="../data", help="Data directory containing EDBO CSVs.")
    parser.add_argument("--output-path", required=True, help="Output CSV path.")
    parser.add_argument("--max-seed", type=int, default=10**12, help="Max seed value to include.")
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

    out_df = build_convergence_dataframe(data_dir, args.datasets, results_dir, max_seed=args.max_seed)
    if out_df.empty:
        raise RuntimeError("No tabulable runs found (after skipping raw statistical bundles).")
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_path, index=False)
    print(f"Saved {len(out_df)} convergence points to {output_path}")
    if args.verbose:
        print("Datasets:", sorted(out_df["dataset"].unique()))
        print("Backends:", sorted(out_df["backend"].unique()))
        print("Models:", sorted(out_df["model"].unique()))
        if "acquisition" in out_df.columns:
            print("Acquisitions:", sorted(out_df["acquisition"].unique()))


if __name__ == "__main__":
    main()
