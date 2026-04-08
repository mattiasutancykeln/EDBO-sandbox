"""Shared Buchwald–Hartwig aryl-amination benchmark subsets 2(a)–2(e) (Science grid).

Subset index 1..5 maps to dataset ids ``aryl_amination_2a`` … ``aryl_amination_2e``.
"""

from __future__ import annotations

from typing import Dict, FrozenSet, Tuple

# Paper reaction classes 2(a)–2(e): three aryl halides each (Cl, Br, I).
ARYL_AMINATION_SUBSET_BY_INDEX: Dict[int, Tuple[str, str, str]] = {
    1: (
        "FC(F)(F)c1ccc(Cl)cc1",
        "FC(F)(F)c1ccc(Br)cc1",
        "FC(F)(F)c1ccc(I)cc1",
    ),
    2: (
        "COc1ccc(Cl)cc1",
        "COc1ccc(Br)cc1",
        "COc1ccc(I)cc1",
    ),
    3: (
        "CCc1ccc(Cl)cc1",
        "CCc1ccc(Br)cc1",
        "CCc1ccc(I)cc1",
    ),
    4: (
        "Clc1ccccn1",
        "Brc1ccccn1",
        "Ic1ccccn1",
    ),
    5: (
        "Clc1cccnc1",
        "Brc1cccnc1",
        "Ic1cccnc1",
    ),
}

ARYL_AMINATION_SUBSET_LETTERS: Tuple[str, ...] = tuple("abcde")

ARYL_SUBSET_DATASET_TO_INDEX: Dict[str, int] = {
    f"aryl_amination_2{letter}": idx for idx, letter in enumerate(ARYL_AMINATION_SUBSET_LETTERS, start=1)
}

ARYL_SUBSET_DATASET_NAMES: FrozenSet[str] = frozenset(ARYL_SUBSET_DATASET_TO_INDEX.keys())


def aryl_subset_halides_frozenset(dataset_name: str) -> FrozenSet[str]:
    idx = ARYL_SUBSET_DATASET_TO_INDEX[dataset_name]
    return frozenset(ARYL_AMINATION_SUBSET_BY_INDEX[idx])


# Backward compatibility
ARYL_AMINATION_SUBSET_2_HALIDE_SMILES: Tuple[str, str, str] = ARYL_AMINATION_SUBSET_BY_INDEX[2]
