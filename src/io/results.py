from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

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


def save_response_bank(run_dir: Path, response_bank: List[Dict[str, Any]]) -> None:
    with (run_dir / "response_bank.json").open("w", encoding="utf-8") as handle:
        json.dump(response_bank, handle, indent=2)


def save_indices_tensor(run_dir: Path, tensor_name: str, indices: List[int]) -> None:
    # Keep the function name for backwards compatibility, but store plain JSON
    # so API-mode runs do not depend on torch.
    out_name = tensor_name[:-3] + ".json" if tensor_name.endswith(".pt") else tensor_name
    out_path = run_dir / out_name
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump([int(i) for i in indices], handle, indent=2)
