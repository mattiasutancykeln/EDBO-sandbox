#!/usr/bin/env python3
"""Build a human-readable aryl amination table from SMILES inputs."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def _load_mapping(path: Path, smiles_col: str, name_col: str) -> dict[str, str]:
    frame = pd.read_csv(path, usecols=[smiles_col, name_col]).dropna()
    frame[smiles_col] = frame[smiles_col].astype(str).str.strip()
    frame[name_col] = frame[name_col].astype(str).str.strip()
    pairs = frame.drop_duplicates(subset=[smiles_col, name_col])
    dup_counts = pairs.groupby(smiles_col)[name_col].nunique()
    ambiguous = dup_counts[dup_counts > 1]
    if not ambiguous.empty:
        raise ValueError(
            f"Ambiguous mapping in {path.name} for {len(ambiguous)} entries: "
            f"{', '.join(ambiguous.index.tolist()[:5])}"
        )
    return dict(pairs[[smiles_col, name_col]].itertuples(index=False, name=None))


def build_aryl_amination_string_csv(data_dir: Path, output_path: Path) -> None:
    source = data_dir / "aryl_amination.csv"
    frame = pd.read_csv(source)

    halide_map = _load_mapping(
        data_dir / "aryl_amination" / "aryl_halide_dft.csv",
        smiles_col="aryl_halide_SMILES",
        name_col="aryl_halide_file_name",
    )
    additive_map = _load_mapping(
        data_dir / "aryl_amination" / "additive_dft.csv",
        smiles_col="additive_SMILES",
        name_col="additive_file_name",
    )
    base_map = _load_mapping(
        data_dir / "aryl_amination" / "base_dft.csv",
        smiles_col="base_SMILES",
        name_col="base_file_name",
    )
    ligand_map = _load_mapping(
        data_dir / "aryl_amination" / "ligand-Pd(0)_dft.csv",
        smiles_col="ligand_SMILES",
        name_col="Pd(0)-ligand_file_name",
    )

    mapped = frame.copy()
    mapped["Aryl_halide_SMILES"] = mapped["Aryl_halide_SMILES"].map(halide_map)
    mapped["Additive_SMILES"] = mapped["Additive_SMILES"].map(additive_map)
    mapped["Base_SMILES"] = mapped["Base_SMILES"].map(base_map)
    mapped["Ligand_SMILES"] = mapped["Ligand_SMILES"].map(ligand_map)

    missing_mask = mapped[
        ["Aryl_halide_SMILES", "Additive_SMILES", "Base_SMILES", "Ligand_SMILES"]
    ].isna()
    if missing_mask.any().any():
        missing_cols = [col for col in missing_mask.columns if missing_mask[col].any()]
        raise ValueError(f"Missing name mappings for columns: {', '.join(missing_cols)}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    mapped.to_csv(output_path, index=False)
    print(f"Wrote {output_path} ({len(mapped)} rows)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create aryl_amination_string.csv")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output CSV path (default: <data-dir>/aryl_amination_string.csv)",
    )
    args = parser.parse_args()

    output = args.output or (args.data_dir / "aryl_amination_string.csv")
    build_aryl_amination_string_csv(args.data_dir, output)


if __name__ == "__main__":
    main()
