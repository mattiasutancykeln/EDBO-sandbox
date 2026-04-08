from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import yaml

@dataclass(frozen=True)
class LLMConfig:
    backend: str       # "api" | "local"
    model: str         # model name/id; provider is inferred from the name
    temperature: float
    max_tokens: int
    local_files_only: bool = False
    trust_remote_code: bool = False


@dataclass(frozen=True)
class RunConfig:
    dataset: str
    batch_size: int
    total_budget: int
    n_init: int
    seed: int
    strict_search_space: bool
    candidate_multiplier: int
    output_dir: Path
    prompt_file: Path
    data_dir: Path
    llm: LLMConfig
    max_retries: int = 5
    verbose: bool = False
    prompt_alias: bool = False
    benchmark_id: str = ""
    trace_bank_path: Optional[Path] = None
    max_context_chars: int = 35000

    @property
    def candidate_pool_size(self) -> int:
        return max(self.batch_size, self.batch_size * self.candidate_multiplier)

    def validate(self) -> None:
        if self.batch_size <= 0:
            raise ValueError("batch_size must be > 0")
        if self.total_budget <= 0:
            raise ValueError("total_budget must be > 0")
        if self.total_budget < self.batch_size:
            raise ValueError("total_budget must be >= batch_size")
        if self.n_init < 0:
            raise ValueError("n_init must be >= 0")
        if self.n_init >= self.total_budget:
            raise ValueError("n_init must be smaller than total_budget")
        if self.candidate_multiplier <= 0:
            raise ValueError("candidate_multiplier must be > 0")
        if self.max_retries < 0:
            raise ValueError("max_retries must be >= 0")


def load_prompts(prompt_file: Path) -> Dict[str, str]:
    with prompt_file.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Prompt file must contain a mapping: {prompt_file}")
    required = ["system_prompt", "initial_prompt", "selection_retry_prompt"]
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError(f"Missing required prompt keys in {prompt_file}: {missing}")
    return {k: str(v) for k, v in data.items()}
