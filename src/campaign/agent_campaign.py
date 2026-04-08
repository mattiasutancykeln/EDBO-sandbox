"""Standalone LLM agent campaign: sequential batch selection over a reaction dataset."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from src.campaign.log import (
    append_trace_record,
    init_verbose_transcript,
    log_llm_exchange,
)
from src.campaign.prompt import (
    build_cycle_user_prompt,
    build_prompt_surface_for_dataset,
    default_details_path,
    joint_canonical_to_display,
    joint_display_to_canonical_for_parse,
    load_edbo_prompt_details,
    pool_size_for_batch,
    task_key_blobs,
)
from src.config import RunConfig
from src.data.datasets import ReactionDataset
from src.io.results import (
    build_edbo_run_id,
    ensure_dir,
    save_campaign_history,
    save_cycle_summary,
    save_indices_tensor,
    save_metadata,
    save_response_bank,
    slugify_model_name,
)
from src.llm.providers import BaseLLMClient
from src.llm.parsing import extract_candidate_keys, pick_valid_keys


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
        self.details = load_edbo_prompt_details(default_details_path())
        self._prompt_surface = build_prompt_surface_for_dataset(
            dataset_name=dataset.name,
            details=self.details,
            seed=cfg.seed,
            prompt_alias=cfg.prompt_alias,
        )
        model_slug = slugify_model_name(cfg.llm.model)
        self.run_name = (
            f"agent-{cfg.llm.backend}-{model_slug}-b{cfg.batch_size}-t{cfg.total_budget}-n{cfg.n_init}"
        )
        self.run_dir = cfg.output_dir / cfg.dataset / f"{self.run_name}-s{cfg.seed}"
        ensure_dir(self.run_dir)
        self._run_id = build_edbo_run_id(self.dataset.name, self.cfg.llm.model, self.cfg.seed)
        self.history: List[Dict] = []
        self.response_bank: List[Dict] = []
        self.selected_indices: List[int] = dataset.random_initial_indices(cfg.n_init, cfg.seed) # Will almost always be an empty list

    def _best_fitness_so_far(self) -> float | None:
        if not self.selected_indices:
            return None
        rows = self.dataset.rows_for_indices(self.selected_indices)
        if rows.empty:
            return None
        return float(rows["fitness"].max())

    def _joint_parse(self, key: str) -> str:
        return joint_display_to_canonical_for_parse(
            key,
            self._prompt_surface,
            len(self.dataset.component_columns),
        )

    def _joint_display(self, key: str) -> str:
        return joint_canonical_to_display(
            key,
            self._prompt_surface,
            len(self.dataset.component_columns),
        )

    def _init_verbose_transcript(self) -> None:
        init_verbose_transcript(
            run_dir=self.run_dir, cfg=self.cfg, dataset_name=self.dataset.name
        )

    def _cycle_prompt(
        self,
        cycle: int,
        retry_context: str = "",
        target_batch_size: int | None = None,
        candidate_pool_size: int | None = None,
    ) -> str:
        return build_cycle_user_prompt(
            cfg=self.cfg,
            dataset=self.dataset,
            prompts=self.prompts,
            surface=self._prompt_surface,
            blobs=task_key_blobs(
                dataset_name=self.dataset.name,
                details=self.details,
                surface=self._prompt_surface,
            ),
            selected_indices=self.selected_indices,
            cycle=cycle,
            retry_context=retry_context,
            target_batch_size=target_batch_size,
            candidate_pool_size=candidate_pool_size,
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
        metadata: Dict[str, Any] = {
            "dataset": self.dataset.name,
            "seed": self.cfg.seed,
            "batch_size": self.cfg.batch_size,
            "total_budget": self.cfg.total_budget,
            "n_init": self.cfg.n_init,
            "backend": self.cfg.llm.backend,
            "model": self.cfg.llm.model,
            "strict_search_space": self.cfg.strict_search_space,
            "prompt_alias": self.cfg.prompt_alias,
            "fitness_scale": "min_max_normalized_0_1_per_dataset",
            "candidate_pool_size": self.cfg.candidate_pool_size,
            "acquisition": "",
            "benchmark_id": self.cfg.benchmark_id,
            "run_id": self._run_id,
            "trace_bank_path": str(self.cfg.trace_bank_path.resolve())
            if self.cfg.trace_bank_path
            else None,
        }
        if self._prompt_surface is not None:
            metadata["prompt_surface"] = self._prompt_surface.to_metadata_dict()
        save_metadata(self.run_dir, metadata)
        init_verbose_transcript(run_dir=self.run_dir, cfg=self.cfg, dataset_name=self.dataset.name)
        cycle = 0

        while True:
            slots_left = self.cfg.total_budget - len(self.selected_indices)
            if slots_left <= 0:
                break
            cycle += 1
            to_select = min(self.cfg.batch_size, slots_left)

            already_selected_keys = [
                str(self.dataset.frame.iloc[idx][self.dataset.key_column]).strip()
                for idx in self.selected_indices
            ]
            expected_num_components = len(self.dataset.component_columns)

            retry_context = ""
            cycle_keys_accum: List[str] = []
            cycle_indices: List[int] = []
            last_response = ""
            parsed_candidates: List[str] = []
            gen: Dict[str, Any] = {}

            pool_size_this_cycle = pool_size_for_batch(self.cfg, to_select)

            for attempt in range(self.cfg.max_retries + 1):
                remaining = to_select - len(cycle_keys_accum)
                if remaining <= 0:
                    break

                prompt = self._cycle_prompt(
                    cycle,
                    retry_context=retry_context,
                    target_batch_size=to_select,
                    candidate_pool_size=pool_size_this_cycle,
                )
                system_prompt = self.prompts["system_prompt"]
                gen = self.llm.generate_with_details(system_prompt, prompt)
                last_response = str(gen.get("response_text") or "")
                reasoning_trace = gen.get("reasoning_trace")
                parsed_raw = extract_candidate_keys(
                    last_response,
                    expected_num_components=expected_num_components,
                )
                parsed_candidates = []
                for k in parsed_raw:
                    k_resolved = self._joint_parse(k)
                    canon = self.dataset.canonicalize_candidate_key(k_resolved)
                    parsed_candidates.append(canon if canon is not None else k_resolved)

                reserved_keys = list(already_selected_keys) + cycle_keys_accum
                candidate_keys = pick_valid_keys(
                    parsed_candidates,
                    key_exists=self.dataset.key_exists,
                    already_selected=reserved_keys,
                    batch_size=remaining,
                    strict_search_space=self.cfg.strict_search_space,
                )
                cycle_keys_accum.extend(candidate_keys)
                cycle_indices = [
                    self.dataset.key_to_row_index(k) for k in cycle_keys_accum if self.dataset.key_exists(k)
                ]

                log_llm_exchange(
                    run_dir=self.run_dir,
                    cfg=self.cfg,
                    dataset_name=self.dataset.name,
                    cycle=cycle,
                    attempt=attempt,
                    system_prompt=system_prompt,
                    user_prompt=prompt,
                    raw_response=last_response,
                    reasoning_trace=reasoning_trace if reasoning_trace is None else str(reasoning_trace),
                    parsed_keys=parsed_raw,
                    enough_valid=len(cycle_keys_accum) >= to_select,
                    best_fitness_so_far=self._best_fitness_so_far(),
                )
                append_trace_record(
                    trace_path=self.cfg.trace_bank_path,
                    benchmark_id=self.cfg.benchmark_id,
                    run_id=self._run_id,
                    dataset_name=self.dataset.name,
                    cfg=self.cfg,
                    cycle=cycle,
                    attempt=attempt,
                    system_prompt=system_prompt,
                    user_prompt=prompt,
                    gen=gen,
                    parsed_candidate_keys=parsed_raw,
                    valid_selected_count=len(cycle_indices),
                    batch_size_this_cycle=to_select,
                    enough_valid=len(cycle_keys_accum) >= to_select,
                    run_dir=self.run_dir,
                )

                if len(cycle_keys_accum) >= to_select:
                    cycle_indices = cycle_indices[:to_select]
                    cycle_keys_accum = cycle_keys_accum[:to_select]
                    break

                reserved_set = set(already_selected_keys) | set(cycle_keys_accum)
                accepted_this_attempt = set(candidate_keys)
                bad_keys: List[str] = []
                for k in parsed_candidates:
                    if k in accepted_this_attempt:
                        continue
                    if k in reserved_set:
                        if k not in bad_keys:
                            bad_keys.append(k)
                        continue
                    if self.dataset.key_exists(k):
                        if k not in bad_keys:
                            bad_keys.append(k)
                    else:
                        if k not in bad_keys:
                            bad_keys.append(k)

                needed_batch = max(0, to_select - len(cycle_keys_accum))
                needed_pool = max(0, pool_size_this_cycle - len(cycle_keys_accum))
                retry_context = self.prompts["selection_retry_prompt"].format(
                    valid_candidates="\n".join(self._joint_display(k) for k in cycle_keys_accum)
                    if cycle_keys_accum
                    else "<none>",
                    bad_candidates="\n".join(self._joint_display(k) for k in bad_keys)
                    if bad_keys
                    else "<none>",
                    needed_pool=needed_pool,
                    needed_batch=needed_batch,
                    candidate_pool_size=pool_size_this_cycle,
                    n_accepted_pool=len(cycle_keys_accum),
                    batch_size_this_cycle=to_select,
                )

            if len(cycle_indices) == 0:
                unseen = self.dataset.unseen_indices(self.selected_indices)
                if not unseen:
                    warnings.warn(
                        f"Cycle {cycle}: no valid LLM candidates and no unseen reactions left; stopping.",
                        UserWarning,
                        stacklevel=2,
                    )
                    break
                rng = np.random.default_rng(self.cfg.seed + 17 * cycle + len(self.selected_indices))
                cycle_indices = [int(rng.choice(unseen))]
                warnings.warn(
                    f"Cycle {cycle}: no valid LLM candidates after retries; using random unseen index {cycle_indices[0]}.",
                    UserWarning,
                    stacklevel=2,
                )
            elif len(cycle_indices) < to_select:
                warnings.warn(
                    f"Cycle {cycle}: only {len(cycle_indices)}/{to_select} valid candidate(s) after retries; "
                    "continuing with a partial batch.",
                    UserWarning,
                    stacklevel=2,
                )

            cycle_rows = self.dataset.rows_for_indices(cycle_indices)
            full_rows = self.dataset.rows_for_indices(self.selected_indices + cycle_indices)

            self.response_bank.append(
                {
                    "cycle": cycle,
                    "prompt": prompt,
                    "strategies": [],
                    "raw_model_response": last_response,
                    "reasoning_trace": gen.get("reasoning_trace"),
                    "raw_api_response": gen.get("raw_response"),
                    "selected_local_indices": cycle_indices,
                    "selected_global_indices": cycle_indices,
                    "parsed_candidate_keys": parsed_candidates,
                }
            )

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

            self.selected_indices.extend(cycle_indices)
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
