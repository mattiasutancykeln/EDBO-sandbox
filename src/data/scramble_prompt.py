"""
Build model-facing SEARCH SPACE text with shuffled table rows and optional aliasing.

Canonical joint keys in the dataset are unchanged; maps translate display tokens
parsed from the model back to canonical component labels before canonicalization.

Buchwald–Hartwig subsets ``aryl_amination_2a``–``2e`` store a shared suffix and per-letter
halide blocks in ``prompts/details.yaml``; call :func:`load_resolved_edbo_details` before
reading ``*_search_space`` / ``*_output_format`` so the flat keys match what the agent and
tests expect.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

import yaml

from src.data.aryl_constants import ARYL_AMINATION_SUBSET_LETTERS, ARYL_SUBSET_DATASET_NAMES

# Keys in details.yaml used only to assemble per-subset prompts (stripped from resolved output).
_ARYL_DETAILS_INTERNAL_KEYS: frozenset[str] = frozenset(
    {
        "aryl_amination_subsets",
        "aryl_amination_common_search_space_suffix",
        "aryl_amination_shared_output_format",
    }
)


def _join_detail_blocks(head: str, tail: str) -> str:
    """Join halide-specific prefix and shared aryl-amination tables (matches prior blank-line layout)."""
    tail_stripped = tail.lstrip("\n")
    return f"{head.rstrip()}\n\n{tail_stripped}\n"


def load_raw_edbo_details_mapping(path: Path) -> Dict[str, Any]:
    """Load ``details.yaml`` without expanding aryl subset fragments."""
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(loaded)}")
    return loaded


def load_resolved_edbo_details(path: Path) -> Dict[str, str]:
    """
    Load ``prompts/details.yaml`` and expand Buchwald–Hartwig subset fragments into
    ``aryl_amination_2*_search_space`` / ``*_output_format`` keys.

    Internal-only keys (shared suffix blocks) are omitted from the returned mapping so callers
    behave like the pre-refactor flat YAML.
    """
    raw = load_raw_edbo_details_mapping(path)
    out: Dict[str, str] = {}
    for k, v in raw.items():
        if k in _ARYL_DETAILS_INTERNAL_KEYS:
            continue
        out[k] = str(v)

    subs = raw.get("aryl_amination_subsets")
    if not isinstance(subs, dict):
        return out

    common_full = raw.get("aryl_amination_common_search_space_suffix")
    shared_of = raw.get("aryl_amination_shared_output_format")
    if common_full is None or shared_of is None:
        raise ValueError(
            f"{path}: aryl_amination_subsets requires "
            "aryl_amination_common_search_space_suffix and "
            "aryl_amination_shared_output_format"
        )
    common_full_s = str(common_full)
    shared_of_s = str(shared_of)

    for letter in ARYL_AMINATION_SUBSET_LETTERS:
        block = subs.get(letter)
        if not isinstance(block, dict):
            raise ValueError(f"{path}: aryl_amination_subsets[{letter!r}] must be a mapping")
        prefix = f"aryl_amination_2{letter}"
        for req in ("task_information", "background", "halide_search_space"):
            if req not in block:
                raise ValueError(f"{path}: aryl_amination_subsets[{letter!r}] missing {req!r}")
        out[f"{prefix}_task_information"] = str(block["task_information"])
        out[f"{prefix}_background"] = str(block["background"])
        of = block.get("output_format")
        out[f"{prefix}_output_format"] = str(of) if of is not None else shared_of_s
        out[f"{prefix}_search_space"] = _join_detail_blocks(
            str(block["halide_search_space"]), common_full_s
        )
    return out


def merged_full_search_space_text_for_alias_scan(details: Dict[str, str]) -> str:
    """
    Concatenate ``*_search_space`` blobs so Name,SMILES alias parsing sees the same
    tokens (order: sorted by key for stability).
    """
    keys = sorted(
        k
        for k in details
        if k.endswith("_search_space") and k != "aryl_amination_string_search_space"
    )
    return "\n\n".join(details[k].rstrip() for k in keys)


DatasetName = Literal[
    "direct_arylation",
    "aryl_amination_2a",
    "aryl_amination_2b",
    "aryl_amination_2c",
    "aryl_amination_2d",
    "aryl_amination_2e",
]


def _is_aryl_subset_scramble_dataset(dataset: str) -> bool:
    return dataset in ARYL_SUBSET_DATASET_NAMES


@dataclass
class ParsedTable:
    title: str
    header: Optional[str]
    rows: List[str]


@dataclass
class PromptSurface:
    text: str
    component_display_to_canonical: List[Dict[str, str]]
    component_canonical_to_display: List[Dict[str, str]]
    prompt_alias: bool
    scramble_seed: int

    def to_metadata_dict(self) -> Dict[str, object]:
        return {
            "prompt_scramble_seed": self.scramble_seed,
            "prompt_alias": self.prompt_alias,
            "component_display_to_canonical": [
                dict(sorted(m.items())) for m in self.component_display_to_canonical
            ],
            "component_canonical_to_display": [
                dict(sorted(m.items())) for m in self.component_canonical_to_display
            ],
        }


def _classify_table_title(title: str) -> str:
    t = title.strip().lower()
    if "key features" in t and "class" in t:
        return "class_summary"
    if "additive" in t and "molecules" in t:
        return "additive"
    if "ligand" in t:
        return "ligand"
    if "base" in t:
        return "base"
    if "solvent" in t:
        return "solvent"
    if "temperature" in t:
        return "temp"
    if "concentration" in t:
        return "conc"
    if "###" in title or "phenyl" in t:
        return "halide"
    return "unknown"


def _is_csvish_header_line(line: str) -> bool:
    s = line.strip()
    if "," in s:
        return True
    return s in ("Name", "T(C)", "C(M)")


def _parse_tables(text: str) -> List[Union[str, ParsedTable]]:
    """Split search space into alternating preamble strings and tables."""
    raw_lines = text.splitlines()
    lines = [ln.rstrip() for ln in raw_lines]
    out: List[Union[str, ParsedTable]] = []
    buf: List[str] = []
    i = 0
    n = len(lines)

    def flush_buf() -> None:
        nonlocal buf
        if not buf:
            return
        chunk = "\n".join(buf).rstrip()
        if chunk:
            out.append(chunk)
        buf = []

    while i < n:
        line = lines[i]
        if line.strip() == "":
            buf.append(line)
            i += 1
            continue
        stripped = line.strip()
        if stripped.endswith(":"):
            flush_buf()
            title = line
            i += 1
            while i < n and lines[i].strip() == "":
                i += 1
            if i >= n:
                out.append(ParsedTable(title=title, header=None, rows=[]))
                break
            first = lines[i]
            if _is_csvish_header_line(first):
                header = first
                i += 1
                rows: List[str] = []
                while i < n and lines[i].strip() != "":
                    rows.append(lines[i])
                    i += 1
                out.append(ParsedTable(title=title, header=header, rows=rows))
            else:
                rows = []
                while i < n and lines[i].strip() != "":
                    rows.append(lines[i])
                    i += 1
                out.append(ParsedTable(title=title, header=None, rows=rows))
            continue
        buf.append(line)
        i += 1
    flush_buf()
    return out


def _split_first_cell(row: str) -> Tuple[str, str]:
    if "," not in row:
        return row.strip(), ""
    a, b = row.split(",", 1)
    return a.strip(), b.strip()


def _join_first_cell(name: str, rest: str) -> str:
    if not rest:
        return name
    return f"{name},{rest}"


def _additive_renumbered_name(old_name: str, stem_counts: Dict[str, int]) -> str:
    name = old_name.strip()
    stem = re.sub(r"\d+$", "", name).rstrip() or name
    stem_counts[stem] = stem_counts.get(stem, 0) + 1
    n = stem_counts[stem]
    if stem == name.rstrip():
        return name
    return f"{stem}{n}"


def _render_table(t: ParsedTable) -> str:
    parts = [t.title.rstrip()]
    if t.header is not None:
        parts.append("")
        parts.append(t.header.rstrip())
    if t.rows:
        parts.append("")
        parts.extend(row.rstrip() for row in t.rows)
    return "\n".join(parts)


def _render_segments(segments: List[Union[str, ParsedTable]]) -> str:
    chunks: List[str] = []
    for seg in segments:
        if isinstance(seg, str):
            chunks.append(seg.rstrip())
        else:
            chunks.append(_render_table(seg))
    return "\n\n".join(c for c in chunks if c).strip() + "\n"


def _table_component_index(dataset: DatasetName, kind: str) -> Optional[int]:
    if _is_aryl_subset_scramble_dataset(dataset):
        return {"halide": 0, "additive": 1, "base": 2, "ligand": 3}.get(kind)
    if dataset == "direct_arylation":
        return {"base": 0, "ligand": 1, "solvent": 2, "temp": 3, "conc": 4}.get(kind)
    return None


def _alias_prefix(kind: str, dataset: DatasetName) -> Optional[str]:
    if _is_aryl_subset_scramble_dataset(dataset):
        return {"halide": "Phenyl", "base": "Base", "ligand": "Ligand"}.get(kind)
    if dataset == "direct_arylation":
        return {"base": "Base", "ligand": "Ligand", "solvent": "Solvent"}.get(kind)
    return None


def build_search_space_surface(
    *,
    dataset: DatasetName,
    raw_search_space: str,
    seed: int,
    prompt_alias: bool,
) -> PromptSurface:
    """
    Shuffle data rows within each list/table; for ``aryl_amination_2a``–``2e`` always renumber
    additive ``Name`` tokens (stem + running index). If ``prompt_alias``, replace
    name-column tokens with Phenyl*/Base*/Ligand* for aryl subsets (additives stay renumbered
    only) or Base*/Ligand*/Solvent* for ``direct_arylation``.
    """
    segments = _parse_tables(raw_search_space)
    rng = random.Random(int(seed))

    n_comp = 5 if dataset == "direct_arylation" else 4
    d2c: List[Dict[str, str]] = [{} for _ in range(n_comp)]
    c2d: List[Dict[str, str]] = [{} for _ in range(n_comp)]

    new_segments: List[Union[str, ParsedTable]] = []
    for seg in segments:
        if isinstance(seg, str):
            new_segments.append(seg)
            continue
        t = seg
        kind = _classify_table_title(t.title)
        if kind == "class_summary" or kind == "unknown":
            new_segments.append(
                ParsedTable(title=t.title, header=t.header, rows=list(t.rows))
            )
            continue
        rows = list(t.rows)
        rng.shuffle(rows)

        comp_idx = _table_component_index(dataset, kind)
        if _is_aryl_subset_scramble_dataset(dataset) and kind == "additive":
            stem_counts: Dict[str, int] = {}
            new_rows: List[str] = []
            for row in rows:
                canon, rest = _split_first_cell(row)
                ren = _additive_renumbered_name(canon, stem_counts)
                new_rows.append(_join_first_cell(ren, rest))
                if ren != canon:
                    d2c[1][ren] = canon
                    c2d[1][canon] = ren
            rows = new_rows

        if prompt_alias:
            prefix = _alias_prefix(kind, dataset)
            if prefix is not None and comp_idx is not None:
                updated: List[str] = []
                for j, row in enumerate(rows, start=1):
                    first, rest = _split_first_cell(row)
                    canon = d2c[comp_idx].get(first, first)
                    alias_tok = f"{prefix}{j}"
                    if first in d2c[comp_idx]:
                        del d2c[comp_idx][first]
                    d2c[comp_idx][alias_tok] = canon
                    c2d[comp_idx][canon] = alias_tok
                    updated.append(_join_first_cell(alias_tok, rest))
                rows = updated

        new_segments.append(ParsedTable(title=t.title, header=t.header, rows=rows))

    text = _render_segments(new_segments)
    return PromptSurface(
        text=text,
        component_display_to_canonical=d2c,
        component_canonical_to_display=c2d,
        prompt_alias=prompt_alias,
        scramble_seed=int(seed),
    )


def normalize_display_token(tok: str) -> str:
    return tok.replace("\u2013", "-").replace("\u2014", "-").replace("\u2212", "-").strip()


def translate_joint_display_to_canonical(
    display_key: str,
    component_display_to_canonical: List[Dict[str, str]],
    n_components: int,
) -> str:
    parts = [p.strip() for p in display_key.split(",")]
    if len(parts) != n_components:
        return display_key
    out: List[str] = []
    for i, p in enumerate(parts):
        m = component_display_to_canonical[i] if i < len(component_display_to_canonical) else {}
        if not m:
            out.append(p)
            continue
        pn = normalize_display_token(p)
        c = m.get(p) or m.get(pn) or m.get(p.lower()) or m.get(pn.lower())
        out.append(c if c is not None else p)
    return ",".join(out)


def translate_joint_canonical_to_display(
    canonical_key: str,
    component_canonical_to_display: List[Dict[str, str]],
    n_components: int,
) -> str:
    parts = [p.strip() for p in canonical_key.split(",")]
    if len(parts) != n_components:
        return canonical_key
    out: List[str] = []
    for i, p in enumerate(parts):
        m = component_canonical_to_display[i] if i < len(component_canonical_to_display) else {}
        if not m:
            out.append(p)
            continue
        d = m.get(p) or m.get(normalize_display_token(p))
        out.append(d if d is not None else p)
    return ",".join(out)


def main() -> None:
    p = argparse.ArgumentParser(description="Print scrambled search space (debug).")
    _aryl = sorted(ARYL_SUBSET_DATASET_NAMES)
    p.add_argument("--dataset", choices=["direct_arylation", *_aryl], required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--alias", action="store_true")
    p.add_argument(
        "--details",
        type=str,
        default="",
        help="Path to details.yaml (default: edbo/prompts/details.yaml next to package).",
    )
    args = p.parse_args()
    root = Path(__file__).resolve().parents[2]
    path = Path(args.details) if args.details else root / "prompts" / "details.yaml"
    loaded = load_resolved_edbo_details(path)
    if args.dataset == "direct_arylation":
        key = "direct_arylation_search_space"
    else:
        key = f"{args.dataset}_search_space"
    raw = str(loaded[key])
    surf = build_search_space_surface(
        dataset=args.dataset,
        raw_search_space=raw,
        seed=args.seed,
        prompt_alias=args.alias,
    )
    print(surf.text)
    print("--- metadata ---", flush=True)
    print(json.dumps(surf.to_metadata_dict(), indent=2))


if __name__ == "__main__":
    main()
