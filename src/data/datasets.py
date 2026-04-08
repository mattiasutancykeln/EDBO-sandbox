from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set

import numpy as np
import pandas as pd

from src.data.aryl_constants import ARYL_SUBSET_DATASET_NAMES, aryl_subset_halides_frozenset


def _normalize_component(value: object) -> str:
    if isinstance(value, float):
        if np.isfinite(value) and float(value).is_integer():
            return str(int(value))
        return f"{value:g}"
    return str(value).strip()


def _row_key(row: pd.Series, component_columns: List[str]) -> str:
    return ",".join(_normalize_component(row[col]) for col in component_columns)


def _coerce_joint_key_numeric_tokens(
    frame: pd.DataFrame, component_columns: List[str], key: str
) -> Optional[str]:
    """
    Align a comma-joined model key with how ``ReactionDataset`` builds row keys:
    numeric fields use the same formatting as ``_normalize_component`` (e.g. 0.100 → 0.1).
    """
    parts = [p.strip() for p in key.split(",")]
    if len(parts) != len(component_columns):
        return None
    out: List[str] = []
    for col, tok in zip(component_columns, parts):
        if pd.api.types.is_numeric_dtype(frame[col]):
            try:
                v = float(tok)
            except ValueError:
                return None
            out.append(_normalize_component(v))
        else:
            out.append(tok)
    return ",".join(out)


def _is_temperature_column(name: str) -> bool:
    n = name.strip().lower()
    return n == "temp_c" or n.endswith("_temp") or n == "temperature"


def _is_concentration_column(name: str) -> bool:
    n = name.strip().lower()
    return n == "concentration" or n.endswith("_conc") or "concentration" in n


def _canonicalize_reaction_tuple_key(
    frame: pd.DataFrame, component_columns: List[str], key: str
) -> Optional[str]:
    """
    Last-resort alignment for tabular reactions (e.g. direct_arylation) when pandas dtypes
    are object/strings so :func:`_coerce_joint_key_numeric_tokens` never parses numerics.

    Always parses temperature / concentration tokens as floats. Resolves base/ligand/solvent
    labels case-insensitively to the exact spelling used in the dataframe.
    """
    parts = [p.strip() for p in key.split(",")]
    if len(parts) != len(component_columns):
        return None
    out: List[str] = []
    for col, raw in zip(component_columns, parts):
        tok = raw.replace("\u2013", "-").replace("\u2212", "-").strip()
        if _is_temperature_column(col) or _is_concentration_column(col):
            try:
                out.append(_normalize_component(float(tok)))
            except ValueError:
                return None
            continue
        series = frame[col].map(_normalize_component)
        uniques = series.drop_duplicates().tolist()
        if tok in uniques:
            out.append(tok)
            continue
        tok_l = tok.lower()
        hits = [u for u in uniques if str(u).lower() == tok_l]
        if len(hits) == 1:
            out.append(str(hits[0]))
        else:
            return None
    return ",".join(out)


def _norm_match_key(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(s).lower())


def _norm_ligand_abbrev(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def _ligand_abbrev_lookup_keys(abbrev: str) -> List[str]:
    """
    Prompts use ``tBuBrettPhos`` (tert-butyl spelled out); :data:`LIGAND_ABBREV_TO_PROMPT`
    keys use ``tbbrettphos`` (``tb`` + ``brett``). Normalize so both hit the same row.
    """
    keys = [abbrev]
    if len(abbrev) > 4 and abbrev.startswith("tbu") and abbrev[3] == "b":
        keys.append("tb" + abbrev[3:])
    return keys


_COMPACT_SMILES_RE = re.compile(r"^[A-Za-z0-9@\[\]\(\)\+\-\=#%:\/\\\.%@]+$")


def _looks_like_compact_smiles(candidate: str) -> bool:
    s = candidate.strip()
    if len(s) < 3 or not _COMPACT_SMILES_RE.fullmatch(s):
        return False
    return any(ch.isdigit() for ch in s) or "(" in s or "[" in s


def _parse_details_name_smiles_aliases(details_path: Path) -> Dict[str, str]:
    """
    Scan resolved search-space text for lines `Name,SMILES` (SMILES inorganic / compact) to map
    prompt tokens like ``Cl-4-pyridyl`` or ``Benzoxazole3`` to canonical SMILES.
    """
    from src.data.scramble_prompt import (
        load_resolved_edbo_details,
        merged_full_search_space_text_for_alias_scan,
    )

    text = merged_full_search_space_text_for_alias_scan(load_resolved_edbo_details(details_path))
    aliases: Dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if "," not in line:
            continue
        if line.startswith("#") or line.startswith("- ") or line.startswith("*"):
            continue
        if "Name," in line and "SMILES" in line.replace(" ", ""):
            continue
        name, rest = line.split(",", 1)
        name = name.strip()
        candidate = rest.strip()
        if not name or not candidate:
            continue
        if "," in candidate:
            candidate = candidate.split(",", 1)[0].strip()
        if not _looks_like_compact_smiles(candidate):
            continue
        aliases[_normalize_token_for_alias_key(name)] = candidate
    return aliases


def _normalize_token_for_alias_key(name: str) -> str:
    """Lowercase and map unicode dashes so prompt / model spellings align."""
    return name.replace("\u2013", "-").replace("\u2014", "-").strip().lower()


def _parse_smiles_to_display_name(details_path: Path) -> Dict[str, str]:
    """
    Invert ``Name,SMILES`` lines from resolved search spaces: compact SMILES -> first Name seen.
    Used to rewrite CSV systematic names to the same labels shown in SEARCH SPACE.
    """
    from src.data.scramble_prompt import (
        load_resolved_edbo_details,
        merged_full_search_space_text_for_alias_scan,
    )

    text = merged_full_search_space_text_for_alias_scan(load_resolved_edbo_details(details_path))
    out: Dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if "," not in line:
            continue
        if line.startswith("#") or line.startswith("- ") or line.startswith("*"):
            continue
        if "Name," in line and "SMILES" in line.replace(" ", ""):
            continue
        name, rest = line.split(",", 1)
        name = name.strip()
        candidate = rest.strip()
        if not name or not candidate:
            continue
        if "," in candidate:
            candidate = candidate.split(",", 1)[0].strip()
        if not _looks_like_compact_smiles(candidate):
            continue
        if candidate not in out:
            out[candidate] = name
    return out


# CSV ligand strings -> prompt tokens in ``details.yaml`` (aryl amination tasks).
ARYL_LIGAND_CSV_TO_PROMPT: Dict[str, str] = {
    "Pd0-X-Phos": "XPhos",
    "Pd0-t-Bu-X-Phos": "tBuXPhos",
    "Pd0-t-Bu-BrettPhos": "tBuBrettPhos",
    "Pd0-Ad-BrettPhos": "AdBrettPhos",
}


def _register_legacy_label(
    legacy: Dict[str, str],
    old_label: str,
    new_label: str,
) -> None:
    if old_label == new_label:
        return
    legacy[_normalize_token_for_alias_key(old_label)] = new_label
    legacy[old_label.strip().lower()] = new_label


def _rewrite_aryl_frame_prompt_labels(
    frame: pd.DataFrame,
    frame_i: pd.DataFrame,
    component_columns: List[str],
    details_path: Path,
) -> Dict[str, str]:
    """
    Replace systematic / CSV-only reagent strings with the exact names from ``details.yaml``
    so joint keys, ``top_table``, and SEARCH SPACE stay consistent. Also record legacy
    spellings so model outputs using old names still resolve.
    """
    smiles_to_name = _parse_smiles_to_display_name(details_path)
    legacy: Dict[str, str] = {}
    add_col = component_columns[1]
    lig_col = component_columns[3]
    for i in range(len(frame)):
        smi_add = str(frame_i.iloc[i][add_col]).strip()
        old_add = _normalize_component(frame.at[i, add_col])
        new_add = smiles_to_name.get(smi_add, old_add)
        if new_add != old_add:
            frame.at[i, add_col] = new_add
            _register_legacy_label(legacy, old_add, new_add)

        old_lig = _normalize_component(frame.at[i, lig_col])
        new_lig = ARYL_LIGAND_CSV_TO_PROMPT.get(old_lig, old_lig)
        if new_lig != old_lig:
            frame.at[i, lig_col] = new_lig
            _register_legacy_label(legacy, old_lig, new_lig)

    return legacy


def _split_aryl_four_tuple_trailing_base_ligand(
    key: str,
    ctx: "ArylResolutionContext",
) -> Optional[List[str]]:
    """
    Parse ``aryl,additive,base,ligand`` when ``additive`` contains commas (CSV systematic names).
    Anchors the finite base and ligand sets at the tail.
    """
    key = key.strip()
    bases = ctx.label_sets[2]
    ligands = sorted(ctx.label_sets[3], key=len, reverse=True)
    for lig in ligands:
        if not key.endswith(lig):
            continue
        prefix = key[: -len(lig)].rstrip()
        if not prefix.endswith(","):
            continue
        prefix = prefix[:-1].rstrip()
        for base in bases:
            if not prefix.endswith(base):
                continue
            head = prefix[: -len(base)].rstrip()
            if not head.endswith(","):
                continue
            head = head[:-1].strip()
            idx = head.find(",")
            if idx == -1:
                continue
            aryl = head[:idx].strip()
            additive = head[idx + 1 :].strip()
            if aryl and additive:
                return [aryl, additive, base, lig]
    return None


@dataclass
class ArylResolutionContext:
    smiles_to_label: List[Dict[str, str]]
    label_sets: List[Set[str]]
    lower_to_label: List[Dict[str, str]]
    alias_to_smiles: Dict[str, str]
    legacy_label_to_canonical: Dict[str, str] = field(default_factory=dict)


# Keys are ``_norm_ligand_abbrev`` forms; values match prompt ligand tokens after CSV rewrite.
LIGAND_ABBREV_TO_PROMPT = {
    "xphos": "XPhos",
    "tbuxphos": "tBuXPhos",
    "tbbrettphos": "tBuBrettPhos",
    "adbrettphos": "AdBrettPhos",
}


def _build_aryl_resolution(
    frame: pd.DataFrame,
    component_columns: List[str],
    data_dir: Path,
    *,
    experiment_index_frame: Optional[pd.DataFrame] = None,
    legacy_label_to_canonical: Optional[Dict[str, str]] = None,
) -> ArylResolutionContext:
    if experiment_index_frame is None:
        index_path = data_dir / "aryl_amination" / "experiment_index.csv"
        if not index_path.is_file():
            raise FileNotFoundError(f"Missing {index_path} for aryl_amination SMILES map")
        frame_i = pd.read_csv(index_path)
    else:
        frame_i = experiment_index_frame
    if len(frame_i) != len(frame):
        raise ValueError(
            f"experiment_index length {len(frame_i)} != string table length {len(frame)}; cannot align SMILES maps"
        )
    smiles_to_label: List[Dict[str, str]] = []
    for col in component_columns:
        mapping: Dict[str, str] = {}
        for i in range(len(frame)):
            smi = str(frame_i.iloc[i][col]).strip()
            lab = _normalize_component(frame.iloc[i][col])
            mapping[smi] = lab
        smiles_to_label.append(mapping)
    label_sets = [set(_normalize_component(v) for v in frame[c].tolist()) for c in component_columns]
    lower_to_label: List[Dict[str, str]] = []
    for col in component_columns:
        low: Dict[str, str] = {}
        for v in frame[col].unique():
            s = _normalize_component(v)
            low[s.lower()] = s
            if "\u2013" in s or "\u2014" in s:
                low[s.replace("\u2013", "-").replace("\u2014", "-").lower()] = s
        lower_to_label.append(low)
    details_path = data_dir.parent / "prompts" / "details.yaml"
    alias_to_smiles: Dict[str, str] = {}
    if details_path.is_file():
        alias_to_smiles = _parse_details_name_smiles_aliases(details_path)
    legacy = dict(legacy_label_to_canonical or {})
    return ArylResolutionContext(
        smiles_to_label=smiles_to_label,
        label_sets=label_sets,
        lower_to_label=lower_to_label,
        alias_to_smiles=alias_to_smiles,
        legacy_label_to_canonical=legacy,
    )


def _resolve_aryl_token(token: str, col_idx: int, ctx: ArylResolutionContext) -> Optional[str]:
    t = token.strip()
    if not t:
        return None
    labels = ctx.label_sets[col_idx]
    if t in labels:
        return t
    lk = _normalize_token_for_alias_key(t)
    if lk in ctx.legacy_label_to_canonical:
        can = ctx.legacy_label_to_canonical[lk]
        if can in labels:
            return can
    low = ctx.lower_to_label[col_idx]
    if t.lower() in low:
        return low[t.lower()]
    if lk in low:
        return low[lk]
    nm = _norm_match_key(t)
    hits = [x for x in labels if _norm_match_key(x) == nm]
    if len(hits) == 1:
        return hits[0]
    sm_map = ctx.smiles_to_label[col_idx]
    akey = lk
    if akey in ctx.alias_to_smiles:
        smi = ctx.alias_to_smiles[akey]
        if smi in sm_map:
            return sm_map[smi]
    if t in sm_map:
        return sm_map[t]
    if col_idx == 3:
        abbrev = _norm_ligand_abbrev(t)
        for key in _ligand_abbrev_lookup_keys(abbrev):
            cand = LIGAND_ABBREV_TO_PROMPT.get(key)
            if cand is not None and cand in labels:
                return cand
    return None


@dataclass
class ReactionDataset:
    name: str
    frame: pd.DataFrame
    component_columns: List[str]
    fitness_column: str
    key_column: str = "values"
    aryl_resolution: Optional[ArylResolutionContext] = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.fitness_column not in self.frame.columns:
            raise ValueError(f"Missing fitness column '{self.fitness_column}' for {self.name}")
        for col in self.component_columns:
            if col not in self.frame.columns:
                raise ValueError(f"Missing component column '{col}' for {self.name}")
        self.frame = self.frame.copy()
        self.frame[self.key_column] = self.frame.apply(
            lambda row: _row_key(row, self.component_columns),
            axis=1,
        )
        fitness = self.frame[self.fitness_column].astype(float)
        min_fit = float(fitness.min())
        max_fit = float(fitness.max())
        if max_fit > min_fit:
            self.frame[self.fitness_column] = (fitness - min_fit) / (max_fit - min_fit)
        else:
            self.frame[self.fitness_column] = 0.0
        self.key_to_index: Dict[str, int] = {
            key: int(idx) for idx, key in self.frame[self.key_column].items()
        }

    def random_initial_indices(self, n_init: int, seed: int) -> List[int]:
        if n_init == 0:
            return []
        rng = np.random.default_rng(seed)
        indices = np.arange(len(self.frame), dtype=int)
        chosen = rng.choice(indices, size=min(n_init, len(indices)), replace=False)
        return chosen.tolist()

    def unseen_indices(self, seen_indices: Iterable[int]) -> List[int]:
        seen = set(int(idx) for idx in seen_indices)
        return [idx for idx in range(len(self.frame)) if idx not in seen]

    def key_exists(self, key: str) -> bool:
        return key in self.key_to_index

    def canonicalize_candidate_key(self, key: str) -> Optional[str]:
        """
        Map model output to a CSV joint key when possible: numeric token formatting
        (direct_arylation, etc.), then aryl_amination SMILES / alias resolution.
        """
        key = key.strip()
        if self.key_exists(key):
            return key
        coerced = _coerce_joint_key_numeric_tokens(self.frame, self.component_columns, key)
        if coerced is not None and self.key_exists(coerced):
            return coerced
        if self.aryl_resolution is None:
            tuned = _canonicalize_reaction_tuple_key(self.frame, self.component_columns, key)
            if tuned is not None and self.key_exists(tuned):
                return tuned
            return None
        ctx = self.aryl_resolution
        parts = [p.strip() for p in key.split(",")]
        if len(parts) != len(self.component_columns):
            alt = _split_aryl_four_tuple_trailing_base_ligand(key, ctx)
            if alt is None:
                return None
            parts = alt
        if len(parts) != len(self.component_columns):
            return None
        resolved: List[str] = []
        for idx, tok in enumerate(parts):
            cell = _resolve_aryl_token(tok, idx, ctx)
            if cell is None:
                return None
            resolved.append(cell)
        out = ",".join(resolved)
        return out if self.key_exists(out) else None

    def key_to_row_index(self, key: str) -> int:
        return self.key_to_index[key]

    def rows_for_indices(self, indices: List[int]) -> pd.DataFrame:
        return self.frame.iloc[indices].copy()

    def top_table(self, indices: List[int], n: int = 10) -> str:
        if not indices:
            return "No validated reactions yet."
        sub = self.rows_for_indices(indices)
        cols = [self.key_column, self.fitness_column]
        return sub[cols].sort_values(by=self.fitness_column, ascending=False).head(n).to_string(index=False)

    def search_space_summary(self, max_values: int = 30) -> str:
        chunks: List[str] = []
        for col in self.component_columns:
            uniques = sorted({_normalize_component(v) for v in self.frame[col].tolist()})
            view = uniques[:max_values]
            suffix = "" if len(uniques) <= max_values else f" ... (+{len(uniques) - max_values} more)"
            chunks.append(f"{col}: {view}{suffix}")
        return "\n".join(chunks)


def available_datasets() -> List[str]:
    aryl_sub = sorted(ARYL_SUBSET_DATASET_NAMES)
    return ["direct_arylation", *aryl_sub]


def load_dataset(dataset_name: str, data_dir: Path) -> ReactionDataset:
    dataset_name = dataset_name.strip()
    if dataset_name == "direct_arylation":
        csv_path = data_dir / "direct_arylation_with_names.csv"
        frame = pd.read_csv(csv_path)
        return ReactionDataset(
            name=dataset_name,
            frame=frame,
            component_columns=["Base", "Ligand", "Solvent", "Temp_C", "Concentration"],
            fitness_column="fitness",
        )
    if dataset_name == "aryl_amination":
        raise ValueError(
            "Dataset 'aryl_amination' (full string grid) is not supported; "
            "use aryl_amination_2a through aryl_amination_2e."
        )
    if dataset_name in ARYL_SUBSET_DATASET_NAMES:
        csv_path = data_dir / "aryl_amination_string.csv"
        index_path = data_dir / "aryl_amination" / "experiment_index.csv"
        if not index_path.is_file():
            raise FileNotFoundError(f"Missing {index_path} for aryl_amination SMILES map")
        frame = pd.read_csv(csv_path)
        frame_i = pd.read_csv(index_path)
        if len(frame) != len(frame_i):
            raise ValueError(
                f"experiment_index length {len(frame_i)} != string table length {len(frame)}; cannot align SMILES maps"
            )
        component_columns = [
            "Aryl_halide_SMILES",
            "Additive_SMILES",
            "Base_SMILES",
            "Ligand_SMILES",
        ]
        subset = aryl_subset_halides_frozenset(dataset_name)
        mask = frame_i["Aryl_halide_SMILES"].isin(subset)
        frame = frame.loc[mask].reset_index(drop=True)
        frame_i = frame_i.loc[mask].reset_index(drop=True)
        frame = frame.copy()
        details_path = data_dir.parent / "prompts" / "details.yaml"
        legacy_map: Dict[str, str] = {}
        if details_path.is_file():
            legacy_map = _rewrite_aryl_frame_prompt_labels(
                frame, frame_i, component_columns, details_path
            )
        aryl_ctx = _build_aryl_resolution(
            frame,
            component_columns,
            data_dir,
            experiment_index_frame=frame_i,
            legacy_label_to_canonical=legacy_map,
        )
        return ReactionDataset(
            name=dataset_name,
            frame=frame,
            component_columns=component_columns,
            fitness_column="fitness",
            aryl_resolution=aryl_ctx,
        )
    raise ValueError(
        f"Unsupported dataset '{dataset_name}'. Expected one of: {', '.join(available_datasets())}"
    )
