from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import torch


def slugify_model_name(model_name: str) -> str:
    return "".join(ch if ch.isalnum() else "-" for ch in model_name).strip("-").lower()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def save_metadata(run_dir: Path, metadata: Dict[str, Any]) -> None:
    with (run_dir / "run_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)


def save_cycle_summary(run_dir: Path, cycle: int, cycle_data: Dict[str, Any]) -> None:
    with (run_dir / f"cycle_{cycle}_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(cycle_data, handle, indent=2)


def save_campaign_history(run_dir: Path, campaign_history: List[Dict[str, Any]]) -> None:
    with (run_dir / "campaign_history.json").open("w", encoding="utf-8") as handle:
        json.dump(campaign_history, handle, indent=2)


def save_indices_tensor(run_dir: Path, tensor_name: str, indices: List[int]) -> None:
    out_path = run_dir / tensor_name
    torch.save(torch.tensor(indices, dtype=torch.long), out_path)
