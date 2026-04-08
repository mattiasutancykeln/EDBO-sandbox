from __future__ import annotations

import json
import re
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

# Repo root is parent of `analysis/` (package root for `src.*` imports).
_EDBO_ROOT = Path(__file__).resolve().parents[1]
if str(_EDBO_ROOT) not in sys.path:
    sys.path.insert(0, str(_EDBO_ROOT))

STATISTICAL_BUNDLE_NAME = "statistical_bundle.json"
_STAT_SEED_SUFFIX = re.compile(r"^(?P<base>statistical-gp.+)-s(?P<seed>\d+)$")
_AGENT_RUN_DIR_RE = re.compile(
    r"^(?P<kind>agent|workflow)-(?P<backend>[^-]+)-(?P<model>.+)-b(?P<b>\d+)-t(?P<t>\d+)-n(?P<n>\d+)-s(?P<seed>\d+)$"
)

import numpy as np
import pandas as pd

from src.data.aryl_constants import ARYL_SUBSET_DATASET_NAMES


class RawStatisticalTabulationError(RuntimeError):
    """Raised when tabulating on-disk statistical bundles without a paper-domain yield loader."""


@dataclass
class RunRecord:
    dataset: str
    backend: str
    model: str
    acquisition: str
    seed: int
    run_dir: Path
    tensor_path: Path
    indices: np.ndarray


def canonical_dataset_name(dataset: str) -> str:
    """Merge tabular and DFT direct arylation for reporting/plots."""
    if dataset in ("direct_arylation", "direct_arylation_dft"):
        return "direct_arylation"
    return dataset


def _fitness_minmax_from_frame(frame: pd.DataFrame, col: str = "fitness") -> np.ndarray:
    y = frame[col].astype(float).to_numpy()
    y_min = float(np.min(y))
    y_max = float(np.max(y))
    if y_max > y_min:
        return (y - y_min) / (y_max - y_min)
    return np.zeros_like(y, dtype=float)


def load_dataset_fitness(dataset: str, data_dir: Path) -> np.ndarray:
    """
    Fitness on the **agent / ReactionDataset** grid (min–max normalized per dataset).
    Suzuki and other paper-only grids are omitted in the sandbox.
    """
    from src.data.datasets import load_dataset as load_rd

    ds = canonical_dataset_name(dataset)
    if ds == "direct_arylation":
        r = load_rd("direct_arylation", data_dir)
        return r.frame[r.fitness_column].to_numpy(dtype=float)
    # Legacy full-grid runs saved under dataset name ``aryl_amination`` (pre-subset benchmarks).
    if dataset == "aryl_amination" or ds == "aryl_amination":
        csv_path = data_dir / "aryl_amination_string.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(csv_path)
        frame = pd.read_csv(csv_path)
        return _fitness_minmax_from_frame(frame)
    if ds in ARYL_SUBSET_DATASET_NAMES:
        r = load_rd(ds, data_dir)
        return r.frame[r.fitness_column].to_numpy(dtype=float)
    raise ValueError(
        f"Unsupported dataset '{dataset}' for sandbox fitness loading. "
        f"Expected: direct_arylation, direct_arylation_dft, aryl_amination (legacy), or "
        f"{', '.join(sorted(ARYL_SUBSET_DATASET_NAMES))}"
    )


def load_fitness_for_tabulation(run: RunRecord, data_dir: Path) -> np.ndarray:
    """
    Row-aligned fitness for integer indices in ``run.indices``.

    Agent runs use :class:`ReactionDataset` row order. Raw statistical bundles are not supported
    in the sandbox (no Shields preprocessing); call sites should skip those runs or use CSV exports.
    """
    from src.data.datasets import load_dataset as load_rd

    if run.backend == "statistical":
        raise RawStatisticalTabulationError(
            "Sandbox cannot load fitness vectors for raw statistical runs (no paper-domain stack). "
            "Skip these runs, or merge pre-tabulated rows from a reference CSV."
        )

    ds = run.dataset
    if ds == "aryl_amination":
        csv_path = data_dir / "aryl_amination_string.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(csv_path)
        frame = pd.read_csv(csv_path)
        return _fitness_minmax_from_frame(frame)
    if ds in ARYL_SUBSET_DATASET_NAMES:
        r = load_rd(ds, data_dir)
        return r.frame[r.fitness_column].to_numpy(dtype=float)
    if ds in ("direct_arylation", "direct_arylation_dft"):
        r = load_rd("direct_arylation", data_dir)
        return r.frame[r.fitness_column].to_numpy(dtype=float)
    raise ValueError(f"Unknown agent dataset {ds!r}")


def fitness_vector_for_random_mc_baseline(
    canonical_dataset: str,
    runs: List[RunRecord],
    data_dir: Path,
) -> np.ndarray:
    """
    Monte Carlo random baselines always use the **agent / ReactionDataset** grid in the sandbox,
    even if the only discovered runs are statistical (statistical indices are not aligned to it).
    """
    _ = runs
    return load_dataset_fitness(canonical_dataset, data_dir)


def filter_tabulable_runs(runs: List[RunRecord], *, warn: bool = True) -> List[RunRecord]:
    """Drop raw statistical runs that cannot be fitness-aligned in the sandbox."""
    out: List[RunRecord] = []
    for r in runs:
        if r.backend != "statistical":
            out.append(r)
            continue
        if warn:
            warnings.warn(
                f"Skipping raw statistical run dataset={r.dataset!r} model={r.model!r} "
                f"acquisition={r.acquisition!r} seed={r.seed}: sandbox has no yield grid loader.",
                UserWarning,
                stacklevel=2,
            )
    return out


def monte_carlo_random_metric_curves(
    y: np.ndarray,
    horizon: int,
    n_replicates: int,
    seed: int,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    y = np.asarray(y, dtype=float)
    n = int(y.size)
    if n == 0 or horizon < 1 or n_replicates < 1:
        z = np.zeros(0, dtype=float)
        empty = {"best_so_far_fitness": (z, z), "regret": (z, z), "recall2pc": (z, z), "recall05pc": (z, z)}
        empty["precision2pc"] = (z, z)
        empty["precision05pc"] = (z, z)
        return empty

    t_horizon = min(int(horizon), n)
    rng = np.random.default_rng(seed)
    keys = [
        "best_so_far_fitness",
        "regret",
        "recall2pc",
        "recall05pc",
        "precision2pc",
        "precision05pc",
    ]
    stacks: Dict[str, np.ndarray] = {k: np.empty((n_replicates, t_horizon), dtype=float) for k in keys}

    for rep in range(n_replicates):
        perm = rng.permutation(n)[:t_horizon]
        m = metrics_for_indices(perm, y)
        for k in keys:
            stacks[k][rep, :] = m[k]

    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for k in keys:
        arr = stacks[k]
        mean_v = np.mean(arr, axis=0)
        if n_replicates <= 1:
            sem_v = np.zeros(t_horizon, dtype=float)
        else:
            sem_v = np.std(arr, axis=0, ddof=1) / np.sqrt(float(n_replicates))
        out[k] = (mean_v, sem_v)
    return out


def _infer_metadata_from_path(tensor_path: Path) -> Dict[str, object]:
    run_dir = tensor_path.parent
    dataset = run_dir.parent.name
    file_stem = tensor_path.name
    seed = -1
    if (
        "indices.pt" in file_stem
        or "indices.json" in file_stem
        or "indicesjson" in file_stem
    ) and "_" in file_stem:
        seed_part = (
            file_stem.rsplit("_", 1)[-1]
            .replace("indices.pt", "")
            .replace("indices.json", "")
            .replace("indicesjson", "")
        )
        if seed_part.isdigit():
            seed = int(seed_part)
    model = "unknown"
    backend = "unknown"
    m_agent = _AGENT_RUN_DIR_RE.match(run_dir.name)
    if m_agent:
        backend = m_agent.group("backend")
        model = m_agent.group("model")
        seed = int(m_agent.group("seed"))
    elif run_dir.name.startswith("agent-") or run_dir.name.startswith("workflow-"):
        stripped = re.sub(r"-b\d+-t\d+-n\d+-s\d+$", "", run_dir.name)
        prefix = "workflow-" if stripped.startswith("workflow-") else "agent-"
        rest = stripped[len(prefix) :]
        if "-" in rest:
            backend, model = rest.split("-", 1)
        else:
            backend, model = rest, "unknown"
    acquisition = ""
    if run_dir.name.startswith("statistical-gp-"):
        backend = "statistical"
        try:
            rest = run_dir.name[len("statistical-gp-") :]
            acq_part = rest.split("-b", 1)[0]
            acquisition = acq_part.replace("-", "_").upper()
        except Exception:
            acquisition = ""
    return {
        "dataset": dataset,
        "backend": backend,
        "model": model,
        "acquisition": acquisition,
        "seed": seed,
    }


def _legacy_statistical_superseded_by_bundle(run_dir: Path) -> bool:
    m = _STAT_SEED_SUFFIX.match(run_dir.name)
    if not m:
        return False
    base = m.group("base")
    seed_s = m.group("seed")
    bundle = run_dir.parent / base / STATISTICAL_BUNDLE_NAME
    if not bundle.exists():
        return False
    try:
        data = json.loads(bundle.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return False
    return seed_s in data.get("seeds", {})


def discover_runs(results_dir: Path, datasets: Iterable[str]) -> List[RunRecord]:
    dataset_filter = set(datasets)
    records: List[RunRecord] = []

    for bundle_path in sorted(results_dir.rglob(STATISTICAL_BUNDLE_NAME)):
        try:
            data = json.loads(bundle_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        meta = data.get("meta") or {}
        dataset = str(meta.get("dataset", "") or bundle_path.parent.parent.name)
        if dataset_filter and dataset not in dataset_filter:
            continue
        seeds = data.get("seeds") or {}
        if not isinstance(seeds, dict):
            continue
        for seed_str, idx_list in seeds.items():
            try:
                seed = int(seed_str)
            except (TypeError, ValueError):
                continue
            arr = np.array(idx_list, dtype=int).reshape(-1)
            records.append(
                RunRecord(
                    dataset=dataset,
                    backend=str(meta.get("backend", "statistical")),
                    model=str(meta.get("model", "GP_Matern")),
                    acquisition=str(meta.get("acquisition", "")),
                    seed=seed,
                    run_dir=bundle_path.parent,
                    tensor_path=bundle_path,
                    indices=arr,
                )
            )

    index_paths = (
        sorted(results_dir.rglob("*indices.pt"))
        + sorted(results_dir.rglob("*indices.json"))
        + sorted(results_dir.rglob("*indicesjson"))
    )
    for tensor_path in index_paths:
        if "state_dict" in tensor_path.name:
            continue
        run_dir = tensor_path.parent
        if _legacy_statistical_superseded_by_bundle(run_dir):
            continue
        metadata_path = run_dir / "run_metadata.json"
        if metadata_path.exists():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        else:
            metadata = _infer_metadata_from_path(tensor_path)
        dataset = str(metadata.get("dataset", ""))
        if dataset_filter and dataset not in dataset_filter:
            continue
        is_json_indices = tensor_path.suffix == ".json" or tensor_path.name.endswith("indicesjson")
        if is_json_indices:
            arr = np.array(json.loads(tensor_path.read_text(encoding="utf-8")), dtype=int).reshape(-1)
        else:
            try:
                import torch
            except ImportError as exc:
                raise RuntimeError(
                    f"Cannot read legacy tensor file '{tensor_path.name}' without torch installed."
                ) from exc

            tensor = torch.load(tensor_path, map_location="cpu")
            if isinstance(tensor, torch.Tensor):
                arr = tensor.detach().cpu().numpy().astype(int).reshape(-1)
            else:
                arr = np.array(tensor, dtype=int).reshape(-1)
        records.append(
            RunRecord(
                dataset=dataset,
                backend=str(metadata.get("backend", "unknown")),
                model=str(metadata.get("model", "unknown")),
                acquisition=str(metadata.get("acquisition", "")),
                seed=int(metadata.get("seed", -1)),
                run_dir=run_dir,
                tensor_path=tensor_path,
                indices=arr,
            )
        )
    return records


def metrics_for_indices(indices: np.ndarray, y: np.ndarray) -> Dict[str, np.ndarray]:
    safe_idx = indices[(indices >= 0) & (indices < len(y))]
    if len(safe_idx) == 0:
        z = np.zeros(0, dtype=float)
        return {
            "best_so_far_fitness": z,
            "regret": z,
            "recall2pc": z,
            "recall05pc": z,
            "precision2pc": z,
            "precision05pc": z,
        }

    top2 = float(np.percentile(y, 98))
    top05 = float(np.percentile(y, 99.5))
    positives2 = max(1, int(np.sum(y >= top2)))
    positives05 = max(1, int(np.sum(y >= top05)))

    best = np.zeros(len(safe_idx), dtype=float)
    regret = np.zeros(len(safe_idx), dtype=float)
    recall2 = np.zeros(len(safe_idx), dtype=float)
    recall05 = np.zeros(len(safe_idx), dtype=float)
    precision2 = np.zeros(len(safe_idx), dtype=float)
    precision05 = np.zeros(len(safe_idx), dtype=float)

    for t in range(len(safe_idx)):
        subset = safe_idx[: t + 1]
        vals = y[subset]
        best[t] = float(np.max(vals))
        regret[t] = 1.0 - best[t]

        tp2 = int(np.sum(vals >= top2))
        tp05 = int(np.sum(vals >= top05))
        recall2[t] = tp2 / positives2
        recall05[t] = tp05 / positives05
        precision2[t] = tp2 / len(subset)
        precision05[t] = tp05 / len(subset)

    return {
        "best_so_far_fitness": best,
        "regret": regret,
        "recall2pc": recall2,
        "recall05pc": recall05,
        "precision2pc": precision2,
        "precision05pc": precision05,
    }


def mean_and_sem(values: np.ndarray) -> tuple[float, float]:
    mean = float(np.mean(values))
    if values.size <= 1:
        return mean, 0.0
    return mean, float(np.std(values, ddof=1) / np.sqrt(values.size))