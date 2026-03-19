from __future__ import annotations

from pathlib import Path
from typing import Dict

import yaml


_SELECTION_RETRY_DEFAULT = (
    "Some of your previous suggestions were invalid or already selected.\n"
    "The following candidates were accepted: {valid_candidates}\n"
    "The following were rejected (invalid, duplicate, or already selected): {bad_candidates}\n\n"
    "Please propose {needed} more valid candidate(s) to complete the batch.\n"
    "All new suggestions must be within the search space and must not duplicate any already-accepted candidates."
)


def load_prompts(prompt_file: Path) -> Dict[str, str]:
    with prompt_file.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Prompt file must contain a mapping: {prompt_file}")
    required = ["system_prompt", "initial_prompt", "retry_prompt", "feedback_prompt"]
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError(f"Missing required prompt keys in {prompt_file}: {missing}")
    prompts = {k: str(v) for k, v in data.items()}
    prompts.setdefault("selection_retry_prompt", _SELECTION_RETRY_DEFAULT)
    return prompts
