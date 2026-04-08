"""Load ``details.yaml``, build shuffled search-space surfaces, and assemble user prompts."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List

from src.config import RunConfig
from src.data.aryl_constants import ARYL_SUBSET_DATASET_NAMES
from src.data.datasets import ReactionDataset
from src.data.scramble_prompt import (
    PromptSurface,
    build_search_space_surface,
    load_resolved_edbo_details,
    translate_joint_canonical_to_display,
    translate_joint_display_to_canonical,
)


def default_details_path() -> Path:
    return Path(__file__).resolve().parents[2] / "prompts" / "details.yaml"


def load_edbo_prompt_details(path: Path | None = None) -> Dict[str, str]:
    return load_resolved_edbo_details(path or default_details_path())


def build_prompt_surface_for_dataset(
    *,
    dataset_name: str,
    details: Dict[str, str],
    seed: int,
    prompt_alias: bool,
) -> PromptSurface | None:
    """
    Return a scrambled (optionally alias-mapped) surface for ``direct_arylation`` and
    ``aryl_amination_2a``–``2e``; return ``None`` for unknown dataset names.
    """
    if dataset_name != "direct_arylation" and dataset_name not in ARYL_SUBSET_DATASET_NAMES:
        return None
    if dataset_name == "direct_arylation":
        ss_key = "direct_arylation_search_space"
    else:
        ss_key = f"{dataset_name}_search_space"
    raw = details[ss_key]
    return build_search_space_surface(
        dataset=dataset_name,  # type: ignore[arg-type]
        raw_search_space=raw,
        seed=seed,
        prompt_alias=prompt_alias,
    )


def task_key_blobs(
    *,
    dataset_name: str,
    details: Dict[str, str],
    surface: PromptSurface | None,
) -> Dict[str, str]:
    """Return task-specific prompt blobs from ``prompts/details.yaml``."""
    if dataset_name == "direct_arylation":
        search_space = (
            surface.text
            if surface is not None
            else details["direct_arylation_search_space"]
        )
        return {
            "task_information": details["direct_arylation_task_information"],
            "background": details["direct_arylation_background"],
            "search_space": search_space,
            "output_format": details["direct_arylation_output_format"],
        }
    if dataset_name in ARYL_SUBSET_DATASET_NAMES:
        ss_key = f"{dataset_name}_search_space"
        search_space = (
            surface.text if surface is not None else details[ss_key]
        )
        return {
            "task_information": details[f"{dataset_name}_task_information"],
            "background": details[f"{dataset_name}_background"],
            "search_space": search_space,
            "output_format": details[f"{dataset_name}_output_format"],
        }
    raise ValueError(f"Unsupported dataset for prompt details: {dataset_name}")


def joint_display_to_canonical_for_parse(
    key: str,
    surface: PromptSurface | None,
    n_components: int,
) -> str:
    """Map a joint key from prompt (display/shuffled) form to canonical dataset keys for parsing."""
    if surface is None:
        return key
    return translate_joint_display_to_canonical(
        key,
        surface.component_display_to_canonical,
        n_components,
    )


def joint_canonical_to_display(
    key: str,
    surface: PromptSurface | None,
    n_components: int,
) -> str:
    """Map a canonical joint key to the display form shown in the prompt/search space."""
    if surface is None:
        return key
    return translate_joint_canonical_to_display(
        key,
        surface.component_canonical_to_display,
        n_components,
    )


def validated_reactions_table(
    dataset: ReactionDataset,
    selected_indices: List[int],
    surface: PromptSurface | None,
    *,
    n: int = 50,
) -> str:
    """Format a text table of top validated reactions (optionally with display key labels)."""
    if not selected_indices:
        return "No validated reactions yet."
    sub = dataset.rows_for_indices(selected_indices).copy()
    col = dataset.key_column
    if surface is not None:
        n_comp = len(dataset.component_columns)
        sub[col] = sub[col].map(
            lambda v: joint_canonical_to_display(str(v).strip(), surface, n_comp)
        )
    cols = [col, dataset.fitness_column]
    return sub[cols].sort_values(by=dataset.fitness_column, ascending=False).head(n).to_string(
        index=False
    )


def remaining_budget(cfg: RunConfig, n_selected: int) -> int:
    return max(0, cfg.total_budget - n_selected)


def display_max_cycles(cfg: RunConfig, cycle: int) -> int:
    max_cycles = math.ceil((cfg.total_budget - cfg.n_init) / cfg.batch_size)
    return max(max_cycles, cycle)


def pool_size_for_batch(cfg: RunConfig, reactions_this_cycle: int) -> int:
    return max(
        reactions_this_cycle,
        reactions_this_cycle * cfg.candidate_multiplier,
    )


def build_cycle_user_prompt(
    *,
    cfg: RunConfig,
    dataset: ReactionDataset,
    prompts: Dict[str, str],
    surface: PromptSurface | None,
    blobs: Dict[str, str],
    selected_indices: List[int],
    cycle: int,
    retry_context: str = "",
    target_batch_size: int | None = None,
    candidate_pool_size: int | None = None,
) -> str:
    actual_batch = target_batch_size if target_batch_size is not None else cfg.batch_size
    pool = (
        candidate_pool_size
        if candidate_pool_size is not None
        else pool_size_for_batch(cfg, actual_batch)
    )
    known_table = validated_reactions_table(dataset, selected_indices, surface, n=25)
    n_validated = len(selected_indices)
    overview = prompts["initial_prompt"].format(
        dataset_name=dataset.name,
        cycle=cycle,
        max_cycles=display_max_cycles(cfg, cycle),
        total_budget=cfg.total_budget,
        n_validated_so_far=n_validated,
        n_completed_llm_rounds=max(0, cycle - 1),
        batch_size=actual_batch,
        remaining_budget=remaining_budget(cfg, n_validated),
        candidate_pool_size=pool,
    )
    parts: List[str] = [overview.rstrip(), f"## BACKGROUND\n{blobs['background'].strip()}"]
    task_info = blobs.get("task_information", "").strip()
    if task_info:
        parts.append(f"## TASK FRAMING\n{task_info}")
    parts.extend(
        [
            f"## SEARCH SPACE\n{blobs['search_space'].strip()}",
            f"## VALIDATED REACTIONS SO FAR\n{known_table}",
            f"## OUTPUT FORMAT\n{blobs['output_format'].strip()}",
        ]
    )
    body = "\n\n".join(parts) + "\n"
    feedback = retry_context.strip()
    if feedback:
        body = (
            f"{body}\n---\n"
            f"## FEEDBACK ON YOUR LAST PROPOSAL (READ THIS LAST)\n{feedback}\n"
        )
    return body
