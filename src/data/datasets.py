from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd


def _normalize_component(value: object) -> str:
    if isinstance(value, float):
        if np.isfinite(value) and float(value).is_integer():
            return str(int(value))
        return f"{value:g}"
    return str(value).strip()


def _row_key(row: pd.Series, component_columns: List[str]) -> str:
    return ",".join(_normalize_component(row[col]) for col in component_columns)


@dataclass
class ReactionDataset:
    name: str
    frame: pd.DataFrame
    component_columns: List[str]
    fitness_column: str
    key_column: str = "values"

    def __post_init__(self) -> None:
        if self.fitness_column not in self.frame.columns:
            raise ValueError(f"Missing fitness column '{self.fitness_column}' for {self.name}")
        for col in self.component_columns:
            if col not in self.frame.columns:
                raise ValueError(f"Missing component column '{col}' for {self.name}")
        self.frame = self.frame.copy()
        self.frame[self.key_column] = self.frame.apply(
            lambda row: _row_key(row, self.component_columns),
            axis=1,
        )
        fitness = self.frame[self.fitness_column].astype(float)
        min_fit = float(fitness.min())
        max_fit = float(fitness.max())
        if max_fit > min_fit:
            self.frame[self.fitness_column] = (fitness - min_fit) / (max_fit - min_fit)
        else:
            self.frame[self.fitness_column] = 0.0
        self.key_to_index: Dict[str, int] = {
            key: int(idx) for idx, key in self.frame[self.key_column].items()
        }

    def random_initial_indices(self, n_init: int, seed: int) -> List[int]:
        if n_init == 0:
            return []
        rng = np.random.default_rng(seed)
        indices = np.arange(len(self.frame), dtype=int)
        chosen = rng.choice(indices, size=min(n_init, len(indices)), replace=False)
        return chosen.tolist()

    def unseen_indices(self, seen_indices: Iterable[int]) -> List[int]:
        seen = set(int(idx) for idx in seen_indices)
        return [idx for idx in range(len(self.frame)) if idx not in seen]

    def key_exists(self, key: str) -> bool:
        return key in self.key_to_index

    def key_to_row_index(self, key: str) -> int:
        return self.key_to_index[key]

    def rows_for_indices(self, indices: List[int]) -> pd.DataFrame:
        return self.frame.iloc[indices].copy()

    def top_table(self, indices: List[int], n: int = 10) -> str:
        if not indices:
            return "No validated reactions yet."
        sub = self.rows_for_indices(indices)
        cols = [self.key_column, self.fitness_column]
        return sub[cols].sort_values(by=self.fitness_column, ascending=False).head(n).to_string(index=False)

    def search_space_summary(self, max_values: int = 30) -> str:
        chunks: List[str] = []
        for col in self.component_columns:
            uniques = sorted({_normalize_component(v) for v in self.frame[col].tolist()})
            view = uniques[:max_values]
            suffix = "" if len(uniques) <= max_values else f" ... (+{len(uniques) - max_values} more)"
            chunks.append(f"{col}: {view}{suffix}")
        return "\n".join(chunks)


def available_datasets() -> List[str]:
    return ["direct_arylation", "aryl_amination"]


def load_dataset(dataset_name: str, data_dir: Path) -> ReactionDataset:
    dataset_name = dataset_name.strip()
    if dataset_name == "direct_arylation":
        csv_path = data_dir / "direct_arylation_with_names.csv"
        frame = pd.read_csv(csv_path)
        return ReactionDataset(
            name=dataset_name,
            frame=frame,
            component_columns=["Base", "Ligand", "Solvent", "Temp_C", "Concentration"],
            fitness_column="fitness",
        )
    if dataset_name == "aryl_amination":
        csv_path = data_dir / "aryl_amination_string.csv"
        frame = pd.read_csv(csv_path)
        return ReactionDataset(
            name=dataset_name,
            frame=frame,
            component_columns=[
                "Aryl_halide_SMILES",
                "Additive_SMILES",
                "Base_SMILES",
                "Ligand_SMILES",
            ],
            fitness_column="fitness",
        )
    raise ValueError(
        f"Unsupported dataset '{dataset_name}'. Expected one of: {', '.join(available_datasets())}"
    )
