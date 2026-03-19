from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd


DATASET_FITNESS_FILE = {
    "direct_arylation": "direct_arylation_with_names.csv",
    "aryl_amination": "aryl_amination_string.csv",
}


@dataclass
class RunRecord:
    dataset: str
    backend: str
    model: str
    seed: int
    run_dir: Path
    tensor_path: Path
    indices: np.ndarray


def load_dataset_fitness(dataset: str, data_dir: Path) -> np.ndarray:
    if dataset not in DATASET_FITNESS_FILE:
        raise ValueError(f"Unsupported dataset '{dataset}'")
    csv_path = data_dir / DATASET_FITNESS_FILE[dataset]
    frame = pd.read_csv(csv_path)
    y = frame["fitness"].to_numpy(dtype=float)
    y_min = float(np.min(y))
    y_max = float(np.max(y))
    if y_max > y_min:
        return (y - y_min) / (y_max - y_min)
    return np.zeros_like(y, dtype=float)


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
    pieces = run_dir.name.split("-")
    if len(pieces) >= 3 and pieces[0] == "agent":
        backend = pieces[1]
        model = pieces[2]
    return {
        "dataset": dataset,
        "backend": backend,
        "model": model,
        "seed": seed,
    }


def discover_runs(results_dir: Path, datasets: Iterable[str]) -> List[RunRecord]:
    dataset_filter = set(datasets)
    records: List[RunRecord] = []
    index_paths = (
        sorted(results_dir.rglob("*indices.pt"))
        + sorted(results_dir.rglob("*indices.json"))
        + sorted(results_dir.rglob("*indicesjson"))
    )
    for tensor_path in index_paths:
        if "state_dict" in tensor_path.name:
            continue
        run_dir = tensor_path.parent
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
            # Backwards compatibility for older runs that wrote torch tensors.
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
