from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

from src.config import RunConfig
from src.data.datasets import ReactionDataset
from src.io.results import (
    ensure_dir,
    save_campaign_history,
    save_cycle_summary,
    save_indices_tensor,
    save_metadata,
    save_response_bank,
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
        self.response_bank: List[Dict] = []
        self.selected_indices: List[int] = dataset.random_initial_indices(cfg.n_init, cfg.seed)
        self.allowed_values_by_component: List[List[str]] = [
            sorted({str(v).strip() for v in self.dataset.frame[col].tolist()}, key=str)
            for col in self.dataset.component_columns
        ]

    def _remaining_budget(self) -> int:
        return max(0, self.cfg.total_budget - len(self.selected_indices))

    def _cycle_prompt(
        self,
        cycle: int,
        retry_context: str = "",
        target_batch_size: int | None = None,
        candidate_pool_size: int | None = None,
    ) -> str:
        actual_batch = target_batch_size if target_batch_size is not None else self.cfg.batch_size
        pool_size = (
            candidate_pool_size
            if candidate_pool_size is not None
            else max(actual_batch, math.ceil(actual_batch * 1.5))
        )
        known_table = self.dataset.top_table(self.selected_indices, n=25)
        return self.prompts["initial_prompt"].format(
            dataset_name=self.dataset.name,
            cycle=cycle,
            max_cycles=self.max_cycles,
            batch_size=actual_batch,
            remaining_budget=self._remaining_budget(),
            candidate_pool_size=pool_size,
            search_space=self.dataset.search_space_summary(),
            known_results=known_table,
            retry_context=retry_context,
        )

    def _build_retry_context(
        self, valid_keys: List[str], bad_keys: List[str], needed: int
    ) -> str:
        valid_str = ", ".join(valid_keys) if valid_keys else "none"
        bad_str = ", ".join(bad_keys) if bad_keys else "none"
        return self.prompts["selection_retry_prompt"].format(
            valid_candidates=valid_str,
            bad_candidates=bad_str,
            needed=needed,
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

        while self._remaining_budget() > 0:
            cycle += 1
            # How many experiments we will actually commit this cycle.
            to_select = min(self.cfg.batch_size, self._remaining_budget())
            # Ask the model for 1.5× that amount so invalid candidates have a
            # buffer to absorb without triggering a retry.
            desired = min(math.ceil(to_select * 1.5), self._remaining_budget())

            all_valid_keys: List[str] = []
            all_bad_keys: List[str] = []
            retry_context = ""
            last_response = ""
            retries_per_cycle = min(self.cfg.max_retries, 5)

            # Total attempts = 1 initial call + retries_per_cycle retries.
            for attempt in range(retries_per_cycle + 1):
                needed = to_select - len(all_valid_keys)
                pool_this_attempt = (
                    desired
                    if attempt == 0
                    else min(math.ceil(needed * 1.5), self._remaining_budget())
                )
                prompt = self._cycle_prompt(
                    cycle,
                    retry_context=retry_context,
                    target_batch_size=to_select,
                    candidate_pool_size=pool_this_attempt,
                )
                last_response = self.llm.generate(self.prompts["system_prompt"], prompt)
                candidates = extract_candidate_keys(
                    last_response,
                    expected_num_components=len(self.dataset.component_columns),
                    allowed_values_by_component=self.allowed_values_by_component,
                )

                already_selected_values = (
                    self.dataset.rows_for_indices(self.selected_indices)["values"].tolist()
                    + all_valid_keys
                )
                new_valid = pick_valid_keys(
                    candidates=candidates,
                    key_exists=self.dataset.key_exists,
                    already_selected=already_selected_values,
                    batch_size=needed,
                    strict_search_space=self.cfg.strict_search_space,
                )
                bad_set = set(all_bad_keys)
                new_bad = [c for c in candidates if c not in set(new_valid)]
                all_valid_keys.extend(new_valid)
                all_bad_keys.extend(b for b in new_bad if b not in bad_set)

                self.response_bank.append(
                    {
                        "cycle": cycle,
                        "attempt": attempt + 1,
                        "to_select": to_select,
                        "desired_with_padding": desired,
                        "needed_this_attempt": needed,
                        "retry_context": retry_context,
                        "prompt": prompt,
                        "raw_model_response": last_response,
                    }
                )

                if len(all_valid_keys) >= to_select:
                    break

                retry_context = self._build_retry_context(
                    all_valid_keys, all_bad_keys, to_select - len(all_valid_keys)
                )

            cycle_indices = self._resolve_indices(all_valid_keys, requested=to_select)
            if len(cycle_indices) < to_select:
                msg = (
                    f"Cycle {cycle}: max retries reached ({retries_per_cycle}) but only "
                    f"{len(cycle_indices)}/{to_select} valid candidate(s) were parsed. "
                    "Failing fast to surface parser/output-schema issues."
                )
                # Persist raw model outputs gathered so far to simplify debugging.
                save_response_bank(self.run_dir, self.response_bank)
                warnings.warn(msg, RuntimeWarning, stacklevel=2)
                raise RuntimeError(msg)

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
                "raw_model_response": last_response,
            }
            self.history.append(cycle_summary)
            save_cycle_summary(self.run_dir, cycle, cycle_summary)

        tensor_name = (
            f"AGENT-{self.dataset.name}-{self.cfg.llm.backend}-"
            f"{slugify_model_name(self.cfg.llm.model)}_{self.cfg.seed}indices.pt"
        )
        save_indices_tensor(self.run_dir, tensor_name, self.selected_indices)
        save_campaign_history(self.run_dir, self.history)
        save_response_bank(self.run_dir, self.response_bank)

        full = self.dataset.rows_for_indices(self.selected_indices)
        return CampaignResult(
            dataset=self.dataset.name,
            seed=self.cfg.seed,
            run_dir=self.run_dir,
            num_selected=len(self.selected_indices),
            best_fitness=float(full["fitness"].max()),
            mean_fitness=float(full["fitness"].mean()),
        )
