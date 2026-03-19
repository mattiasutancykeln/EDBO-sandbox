from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np

from src.config import RunConfig
from src.data.datasets import ReactionDataset
from src.io.results import (
    ensure_dir,
    save_campaign_history,
    save_cycle_summary,
    save_indices_tensor,
    save_metadata,
    slugify_model_name,
)
from src.llm.parsing import extract_candidate_keys, pick_valid_keys
from src.llm.providers import BaseLLMClient


@dataclass
class CampaignResult:
    dataset: str
    seed: int
    run_dir: Path
    num_selected: int
    best_fitness: float
    mean_fitness: float


class AgentCampaign:
    def __init__(
        self,
        cfg: RunConfig,
        dataset: ReactionDataset,
        llm_client: BaseLLMClient,
        prompts: Dict[str, str],
    ) -> None:
        self.cfg = cfg
        self.dataset = dataset
        self.llm = llm_client
        self.prompts = prompts
        self.max_cycles = math.ceil((cfg.total_budget - cfg.n_init) / cfg.batch_size)
        model_slug = slugify_model_name(cfg.llm.model)
        self.run_name = (
            f"agent-{cfg.llm.backend}-{model_slug}-b{cfg.batch_size}-t{cfg.total_budget}-n{cfg.n_init}"
        )
        self.run_dir = cfg.output_dir / cfg.dataset / f"{self.run_name}-s{cfg.seed}"
        ensure_dir(self.run_dir)
        self.history: List[Dict] = []
        self.selected_indices: List[int] = dataset.random_initial_indices(cfg.n_init, cfg.seed)

    def _remaining_budget(self) -> int:
        return max(0, self.cfg.total_budget - len(self.selected_indices))

    def _sample_random_unseen(self, n: int) -> List[int]:
        unseen = self.dataset.unseen_indices(self.selected_indices)
        if not unseen:
            return []
        rng = np.random.default_rng(self.cfg.seed + len(self.selected_indices) + 13)
        take = min(n, len(unseen))
        return rng.choice(np.array(unseen, dtype=int), size=take, replace=False).tolist()

    def _cycle_prompt(self, cycle: int, retry_context: str = "") -> str:
        known_table = self.dataset.top_table(self.selected_indices, n=15)
        return self.prompts["initial_prompt"].format(
            dataset_name=self.dataset.name,
            cycle=cycle,
            max_cycles=self.max_cycles,
            batch_size=self.cfg.batch_size,
            remaining_budget=self._remaining_budget(),
            candidate_pool_size=self.cfg.candidate_pool_size,
            search_space=self.dataset.search_space_summary(),
            known_results=known_table,
            retry_context=retry_context,
        )

    def _feedback_message(self, cycle: int, cycle_indices: List[int]) -> str:
        cycle_rows = self.dataset.rows_for_indices(cycle_indices)[["values", "fitness"]]
        return self.prompts["feedback_prompt"].format(
            cycle=cycle,
            cycle_results=cycle_rows.round(4).to_string(index=False),
            best_so_far=float(self.dataset.rows_for_indices(self.selected_indices)["fitness"].max()),
            mean_so_far=float(self.dataset.rows_for_indices(self.selected_indices)["fitness"].mean()),
        )

    def _resolve_indices(self, keys: List[str], requested: int) -> List[int]:
        indices: List[int] = []
        for key in keys:
            if not self.dataset.key_exists(key):
                continue
            idx = self.dataset.key_to_row_index(key)
            if idx in self.selected_indices or idx in indices:
                continue
            indices.append(idx)
            if len(indices) >= requested:
                break
        return indices

    def run(self) -> CampaignResult:
        metadata = {
            "dataset": self.dataset.name,
            "seed": self.cfg.seed,
            "batch_size": self.cfg.batch_size,
            "total_budget": self.cfg.total_budget,
            "n_init": self.cfg.n_init,
            "backend": self.cfg.llm.backend,
            "model": self.cfg.llm.model,
            "strict_search_space": self.cfg.strict_search_space,
            "candidate_pool_size": self.cfg.candidate_pool_size,
        }
        save_metadata(self.run_dir, metadata)
        cycle = 0
        retry_context = ""

        while self._remaining_budget() > 0:
            cycle += 1
            desired = min(self.cfg.batch_size, self._remaining_budget())
            prompt = self._cycle_prompt(cycle, retry_context=retry_context)
            response = self.llm.generate(self.prompts["system_prompt"], prompt)
            candidates = extract_candidate_keys(response)
            valid_keys = pick_valid_keys(
                candidates=candidates,
                key_exists=self.dataset.key_exists,
                already_selected=self.dataset.rows_for_indices(self.selected_indices)["values"].tolist(),
                batch_size=desired,
                strict_search_space=self.cfg.strict_search_space,
            )
            cycle_indices = self._resolve_indices(valid_keys, requested=desired)
            if len(cycle_indices) < desired:
                cycle_indices.extend(self._sample_random_unseen(desired - len(cycle_indices)))

            self.selected_indices.extend(cycle_indices)
            cycle_rows = self.dataset.rows_for_indices(cycle_indices)
            full_rows = self.dataset.rows_for_indices(self.selected_indices)
            cycle_summary = {
                "cycle": cycle,
                "n_selected_this_cycle": len(cycle_indices),
                "selected_values": cycle_rows["values"].tolist(),
                "cycle_mean_fitness": float(cycle_rows["fitness"].mean()) if not cycle_rows.empty else 0.0,
                "cycle_max_fitness": float(cycle_rows["fitness"].max()) if not cycle_rows.empty else 0.0,
                "overall_mean_fitness": float(full_rows["fitness"].mean()) if not full_rows.empty else 0.0,
                "overall_max_fitness": float(full_rows["fitness"].max()) if not full_rows.empty else 0.0,
                "raw_model_response": response,
            }
            self.history.append(cycle_summary)
            save_cycle_summary(self.run_dir, cycle, cycle_summary)
            retry_context = self.prompts["retry_prompt"].format(
                previous_response=response,
                invalid_or_duplicate_count=max(0, desired - len(valid_keys)),
                feedback=self._feedback_message(cycle, cycle_indices),
            )

        tensor_name = (
            f"AGENT-{self.dataset.name}-{self.cfg.llm.backend}-"
            f"{slugify_model_name(self.cfg.llm.model)}_{self.cfg.seed}indices.pt"
        )
        save_indices_tensor(self.run_dir, tensor_name, self.selected_indices)
        save_campaign_history(self.run_dir, self.history)

        full = self.dataset.rows_for_indices(self.selected_indices)
        return CampaignResult(
            dataset=self.dataset.name,
            seed=self.cfg.seed,
            run_dir=self.run_dir,
            num_selected=len(self.selected_indices),
            best_fitness=float(full["fitness"].max()),
            mean_fitness=float(full["fitness"].mean()),
        )
