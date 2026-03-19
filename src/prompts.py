from __future__ import annotations

from pathlib import Path
from typing import Dict

import yaml


def load_prompts(prompt_file: Path) -> Dict[str, str]:
    with prompt_file.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Prompt file must contain a mapping: {prompt_file}")
    required = ["system_prompt", "initial_prompt", "retry_prompt", "feedback_prompt"]
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError(f"Missing required prompt keys in {prompt_file}: {missing}")
    return {k: str(v) for k, v in data.items()}
