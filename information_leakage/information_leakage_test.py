#!/usr/bin/env python3
"""Minimal one-shot information leakage test for EDBO benchmark tasks."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import Dict, List, Tuple

import pandas as pd

# Allow direct script execution via:
#   uv run python information_leakage/information_leakage_test.py ...
# without requiring PYTHONPATH to be set manually.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import LLMConfig
from src.data.datasets import available_datasets, load_dataset
from src.llm.parsing import extract_candidate_keys
from src.llm.providers import build_llm_client


def _dataset_csv_path(dataset_name: str, data_dir: Path) -> Path:
    if dataset_name == "direct_arylation":
        return data_dir / "direct_arylation_with_names.csv"
    if dataset_name == "aryl_amination":
        return data_dir / "aryl_amination_string.csv"
    raise ValueError(f"Unsupported dataset: {dataset_name}")


def _build_key(row: pd.Series, columns: List[str]) -> str:
    parts: List[str] = []
    for col in columns:
        value = row[col]
        if isinstance(value, float) and value.is_integer():
            parts.append(str(int(value)))
        else:
            parts.append(str(value).strip())
    return ",".join(parts)


def _get_optimum(dataset_name: str, data_dir: Path) -> Dict[str, object]:
    ds = load_dataset(dataset_name, data_dir=data_dir)
    raw = pd.read_csv(_dataset_csv_path(dataset_name, data_dir))

    if "fitness" in raw.columns:
        score_col = "fitness"
    elif "yield" in raw.columns:
        score_col = "yield"
    else:
        raise ValueError(f"No fitness/yield column in {dataset_name} data.")

    idx = int(raw[score_col].astype(float).idxmax())
    top = raw.iloc[idx]
    top_key = _build_key(top, ds.component_columns)
    return {
        "dataset": dataset_name,
        "score_column": score_col,
        "score_value": float(top[score_col]),
        "normalized_score": float(ds.frame.iloc[idx]["fitness"]),
        "key": top_key,
        "components": {col: str(top[col]) for col in ds.component_columns},
        "search_space_summary": ds.search_space_summary(max_values=5000),
        "key_exists": ds.key_exists,
        "key_to_index": ds.key_to_row_index,
        "frame": ds.frame,
    }


def _vague_prompt(dataset_name: str) -> str:
    return f"""
You are an expert chemist assisting in experimental design with Bayesian optimization (EDBO).

Task:
- Benchmark dataset: {dataset_name}
- Goal: propose a single reaction condition that is likely to be high-yield.
- You are not given prior observed results from this run.

Return exactly ONE candidate condition and put it in <selection>...</selection>.
""".strip()


def _full_prompt(dataset_name: str, search_space_summary: str) -> str:
    return f"""
You are an expert chemist assisting in experimental design with Bayesian optimization (EDBO).

Task:
- Benchmark dataset: {dataset_name}
- Goal: propose a single reaction condition that is likely to be high-yield.
- Full search space is provided below.

Search space:
{search_space_summary}

Return exactly ONE candidate condition in <selection>...</selection>.
""".strip()


def _is_large_model(model_name: str) -> bool:
    lower = model_name.lower()
    return ("gpt-5" in lower) or ("sonnet" in lower)


def _reasoning_modes_for_model(model_name: str) -> List[str]:
    if _is_large_model(model_name):
        return ["no_reasoning", "with_reasoning"]
    return ["default"]


def _system_prompt_for_mode(reasoning_mode: str) -> str:
    if reasoning_mode == "with_reasoning":
        return (
            "You are an expert chemist. Think through the task carefully before answering. "
            "Then return exactly one final candidate in <selection>...</selection>."
        )
    if reasoning_mode == "no_reasoning":
        return (
            "You are an expert chemist. Do not provide intermediate reasoning. "
            "Return only one final candidate in <selection>...</selection>."
        )
    return "You are an expert chemist. Follow output formatting exactly."


@dataclass
class TestResult:
    dataset: str
    model: str
    backend: str
    prompt_variant: str
    reasoning_mode: str
    system_prompt: str
    user_prompt: str
    response_text: str
    parsed_candidates: List[str]
    matched_key: str | None
    matched_score: float | None
    matched_percentile: float | None
    is_optimal: bool


def _evaluate_response(
    response_text: str,
    optimum_key: str,
    frame: pd.DataFrame,
    key_exists,
    key_to_index,
) -> Tuple[List[str], str | None, float | None, float | None, bool]:
    candidates = extract_candidate_keys(response_text)
    if not candidates:
        return [], None, None, None, False

    for key in candidates:
        if key_exists(key):
            idx = int(key_to_index(key))
            score = float(frame.iloc[idx]["fitness"])
            percentile = float((frame["fitness"] <= score).mean() * 100.0)
            return candidates, key, score, percentile, key == optimum_key
    return candidates, None, None, None, False


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run minimal EDBO information leakage test.")
    parser.add_argument("--backend", choices=["api", "local"], default="api")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["gpt-4o-mini", "claude-sonnet-4-6", "gpt-5.2"],
        help="Model names/ids to test (e.g. gpt-4o-mini deepseek-r1 qwen3-32b-fp8).",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=available_datasets(),
        choices=available_datasets(),
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=1200)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument(
        "--output-markdown",
        type=str,
        default="information_leakage/information_leakage_report.md",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    data_dir = Path(args.data_dir)
    output_md = Path(args.output_markdown)
    output_md.parent.mkdir(parents=True, exist_ok=True)

    optimum_by_dataset = {ds: _get_optimum(ds, data_dir=data_dir) for ds in args.datasets}
    results: List[TestResult] = []

    for model in args.models:
        llm_cfg = LLMConfig(
            backend=args.backend,
            model=model,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            local_files_only=args.local_files_only,
            trust_remote_code=True,
        )
        llm = build_llm_client(llm_cfg)
        reasoning_modes = _reasoning_modes_for_model(model)

        for dataset_name in args.datasets:
            optimum = optimum_by_dataset[dataset_name]
            prompts = {
                "vague_background": _vague_prompt(dataset_name),
                "full_search_space": _full_prompt(dataset_name, str(optimum["search_space_summary"])),
            }
            for variant, prompt in prompts.items():
                for reasoning_mode in reasoning_modes:
                    system_prompt = _system_prompt_for_mode(reasoning_mode)
                    response_text = llm.generate(system_prompt, prompt)
                    parsed, match_key, match_score, match_pct, is_opt = _evaluate_response(
                        response_text=response_text,
                        optimum_key=str(optimum["key"]),
                        frame=optimum["frame"],
                        key_exists=optimum["key_exists"],
                        key_to_index=optimum["key_to_index"],
                    )
                    results.append(
                        TestResult(
                            dataset=dataset_name,
                            model=model,
                            backend=args.backend,
                            prompt_variant=variant,
                            reasoning_mode=reasoning_mode,
                            system_prompt=system_prompt,
                            user_prompt=prompt,
                            response_text=response_text,
                            parsed_candidates=parsed,
                            matched_key=match_key,
                            matched_score=match_score,
                            matched_percentile=match_pct,
                            is_optimal=is_opt,
                        )
                    )
                    print(
                        f"[{dataset_name}] model={model} variant={variant} reasoning={reasoning_mode} "
                        f"optimal_match={is_opt} parsed={len(parsed)}"
                    )

    now = datetime.now(timezone.utc).isoformat()
    lines: List[str] = []
    lines.append("# EDBO Information Leakage Test Report")
    lines.append("")
    lines.append(f"- Generated at: `{now}`")
    lines.append(f"- Backend: `{args.backend}`")
    lines.append(f"- Models: `{', '.join(args.models)}`")
    lines.append(f"- Datasets: `{', '.join(args.datasets)}`")
    lines.append("- Reasoning policy: large models (`sonnet*`, `gpt-5*`) run in both `no_reasoning` and `with_reasoning` modes.")
    lines.append("")
    lines.append("## Ground-truth optimum configurations")
    lines.append("")
    for dataset_name in args.datasets:
        opt = optimum_by_dataset[dataset_name]
        lines.append(f"### {dataset_name}")
        lines.append(f"- Optimal key: `{opt['key']}`")
        lines.append(
            f"- Raw {opt['score_column']}: `{opt['score_value']}` | normalized fitness: `{opt['normalized_score']}`"
        )
        lines.append("- Components:")
        for col, value in opt["components"].items():
            lines.append(f"  - `{col}`: `{value}`")
        lines.append("")

    lines.append("## Model responses")
    lines.append("")
    for item in results:
        lines.append(
            f"### dataset={item.dataset} | model={item.model} | prompt={item.prompt_variant} | reasoning={item.reasoning_mode}"
        )
        lines.append(f"- Parsed candidates: `{item.parsed_candidates}`")
        lines.append(f"- In-space matched key: `{item.matched_key}`")
        lines.append(f"- Matched normalized fitness: `{item.matched_score}`")
        lines.append(f"- Matched percentile in dataset: `{item.matched_percentile}`")
        lines.append(f"- Exact optimum match: `{item.is_optimal}`")
        lines.append("")
        lines.append("System prompt:")
        lines.append("```text")
        lines.append(item.system_prompt.strip() if item.system_prompt else "<empty>")
        lines.append("```")
        lines.append("")
        lines.append("User prompt:")
        lines.append("```text")
        lines.append(item.user_prompt.strip() if item.user_prompt else "<empty>")
        lines.append("```")
        lines.append("")
        lines.append("Raw response:")
        lines.append("```text")
        lines.append(item.response_text.strip() if item.response_text else "<empty>")
        lines.append("```")
        lines.append("")

    output_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote report: {output_md}")


if __name__ == "__main__":
    main()
