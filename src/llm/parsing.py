from __future__ import annotations

import re
from typing import Iterable, List


SELECTION_BLOCK_RE = re.compile(r"<selection>(.*?)</selection>", re.IGNORECASE | re.DOTALL)


def _normalize_key(key: str) -> str:
    key = key.strip().strip('"').strip("'")
    key = re.sub(r"\s*,\s*", ",", key)
    return key


def extract_candidate_keys(response_text: str) -> List[str]:
    blocks = SELECTION_BLOCK_RE.findall(response_text)
    if not blocks:
        blocks = [response_text]

    candidates: List[str] = []
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            lines = [s.strip() for s in block.split(";") if s.strip()]
        for line in lines:
            line = re.sub(r"^[\-\*\d\.\)\s]+", "", line).strip()
            if not line:
                continue
            # Handles "1.base=...,2.ligand=...,3.solvent=..."
            if "=" in line and "," in line:
                parts = []
                for token in [tok.strip() for tok in line.split(",") if tok.strip()]:
                    if "=" in token:
                        parts.append(token.split("=", 1)[1].strip())
                if parts:
                    candidates.append(_normalize_key(",".join(parts)))
                    continue
            if line.count(",") >= 3:
                candidates.append(_normalize_key(line))

    deduped: List[str] = []
    seen = set()
    for key in candidates:
        if key and key not in seen:
            deduped.append(key)
            seen.add(key)
    return deduped


def pick_valid_keys(
    candidates: Iterable[str],
    key_exists: callable,
    already_selected: Iterable[str],
    batch_size: int,
    strict_search_space: bool,
) -> List[str]:
    selected: List[str] = []
    seen = set(already_selected)
    for key in candidates:
        if key in seen:
            continue
        if strict_search_space and not key_exists(key):
            continue
        selected.append(key)
        seen.add(key)
        if len(selected) >= batch_size:
            break
    return selected
