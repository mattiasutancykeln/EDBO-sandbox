from __future__ import annotations

import re
from typing import Iterable, List, Sequence


# Matches both:
# - <selection>...</selection>
# - <selection1>...</selection1> (and similar numeric/variant suffixes)
SELECTION_BLOCK_RE = re.compile(
    r"<selection[^>]*>(.*?)</selection[^>]*>", re.IGNORECASE | re.DOTALL
)
ANGLE_BLOCK_RE = re.compile(r"<([^<>]+)>", re.DOTALL)


def _normalize_key(key: str) -> str:
    key = key.strip().strip('"').strip("'")
    key = re.sub(r"\s*,\s*", ",", key)
    return key


def _normalize_for_match(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def _strip_list_prefix(text: str) -> str:
    # Remove only list markers like "1) ", "1. ", "-", "*", but do not strip
    # chemistry names that legitimately start with "1-" (for example 1-bromo-...).
    text = re.sub(r"^\s*\d+[\.\)]\s+", "", text).strip()
    text = re.sub(r"^\s*[\-\*]\s+", "", text).strip()
    return text


def _extract_values_from_labeled_tokens(tokens: List[str]) -> List[str]:
    cleaned: List[str] = []
    for token in tokens:
        part = token.strip()
        if not part:
            continue
        if ":" in part:
            left, right = part.split(":", 1)
            # If left side looks like a short label, keep only right side.
            if re.fullmatch(r"[A-Za-z0-9_\-\.\s]{1,40}", left.strip()):
                part = right.strip()
        elif "=" in part:
            left, right = part.split("=", 1)
            left_str = left.strip()
            left_norm = left_str.lower()
            # Only split on '=' when the LHS looks like an actual label (e.g. "1.base")
            # rather than a component value that may itself contain '=' (e.g. SMILES).
            looks_like_label = (
                re.fullmatch(r"[A-Za-z0-9_\-\.\s]{1,40}", left_str) is not None
                and (
                    "." in left_norm
                    or re.match(r"^\d", left_norm) is not None
                    or any(
                        kw in left_norm
                        for kw in (
                            "base",
                            "ligand",
                            "solvent",
                            "temperature",
                            "concentration",
                            "aryl_halide",
                            "aryl",
                            "additive",
                            "halide",
                        )
                    )
                )
            )
            if looks_like_label:
                part = right.strip()
        part = _strip_list_prefix(part)
        if part:
            cleaned.append(part)
    return cleaned


def _match_components_from_text(
    text: str, allowed_values_by_component: Sequence[Sequence[str]]
) -> str | None:
    lower_text = text.lower()
    norm_text = _normalize_for_match(text)
    matched: List[str] = []
    for allowed_values in allowed_values_by_component:
        hits = [v for v in allowed_values if v.lower() in lower_text]
        if not hits:
            hits = [v for v in allowed_values if _normalize_for_match(v) in norm_text]
        if not hits:
            return None
        # Prefer the most specific textual hit when multiple are present.
        hits.sort(key=len, reverse=True)
        matched.append(hits[0])
    return _normalize_key(",".join(matched))


def extract_candidate_keys(
    response_text: str,
    expected_num_components: int | None = None,
    allowed_values_by_component: Sequence[Sequence[str]] | None = None,
) -> List[str]:
    blocks = SELECTION_BLOCK_RE.findall(response_text)
    if not blocks:
        # Fall back to any angle-bracket blocks, then full response.
        angle_blocks = [b.strip() for b in ANGLE_BLOCK_RE.findall(response_text) if b.strip()]
        blocks = angle_blocks or [response_text]

    candidates: List[str] = []
    for block in blocks:
        if (
            allowed_values_by_component is not None
            and expected_num_components is not None
            and len(allowed_values_by_component) == expected_num_components
        ):
            # Try recovering one full tuple directly from the block text.
            matched_block = _match_components_from_text(block, allowed_values_by_component)
            if matched_block is not None:
                candidates.append(matched_block)

        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            lines = [s.strip() for s in block.split(";") if s.strip()]
        for line in lines:
            line = _strip_list_prefix(line)
            if not line:
                continue
            tokens = [tok.strip() for tok in line.split(",") if tok.strip()]
            values_only = _extract_values_from_labeled_tokens(tokens)

            if expected_num_components is not None and values_only:
                if len(values_only) >= expected_num_components:
                    candidates.append(_normalize_key(",".join(values_only[:expected_num_components])))
                    # Keep going: line-level fuzzy matching can still recover
                    # a valid tuple when comma tokenization is noisy.
            elif line.count(",") >= 3:
                candidates.append(_normalize_key(",".join(values_only) if values_only else line))

            if (
                allowed_values_by_component is not None
                and expected_num_components is not None
                and len(allowed_values_by_component) == expected_num_components
            ):
                matched = _match_components_from_text(line, allowed_values_by_component)
                if matched is not None:
                    candidates.append(matched)
                    continue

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
