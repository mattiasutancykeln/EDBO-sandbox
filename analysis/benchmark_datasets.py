"""Dataset ids for tabulation / convergence CLIs (no suzuki; no src.statistical)."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.data.datasets import available_datasets

# Names that may appear in metadata, legacy agent runs, or DFT aliases.
_EXTRA_TABULATION_IDS = frozenset({"direct_arylation_dft", "aryl_amination"})


_TAB_SET = frozenset(available_datasets()) | _EXTRA_TABULATION_IDS
TABULATION_DATASETS: tuple[str, ...] = tuple(sorted(_TAB_SET))


def tabulation_dataset_choices() -> list[str]:
    return list(TABULATION_DATASETS)
