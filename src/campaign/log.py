"""Verbose transcript and shared JSONL trace for agent LLM turns."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from src.config import RunConfig
from src.io.results import append_llm_trace_record, build_edbo_cycle_id


def verbose_transcript_path(run_dir: Path) -> Path:
    return run_dir / "llm_transcript.txt"


def init_verbose_transcript(*, run_dir: Path, cfg: RunConfig, dataset_name: str) -> None:
    if not cfg.verbose:
        return
    header = (
        "EDBO verbose LLM transcript (human-readable prompts and raw responses)\n"
        f"started_utc={datetime.now(timezone.utc).isoformat()}\n"
        f"dataset={dataset_name} seed={cfg.seed}\n"
    )
    verbose_transcript_path(run_dir).write_text(header + "\n", encoding="utf-8")


def log_llm_exchange(
    *,
    run_dir: Path,
    cfg: RunConfig,
    dataset_name: str,
    cycle: int,
    attempt: int,
    system_prompt: str,
    user_prompt: str,
    raw_response: str,
    reasoning_trace: str | None,
    parsed_keys: List[str],
    enough_valid: bool,
    best_fitness_so_far: float | None,
) -> None:
    status = "OK (enough valid)" if enough_valid else "retry"
    best_s = f"{best_fitness_so_far:.6f}" if best_fitness_so_far is not None else "n/a"

    if not cfg.verbose:
        print("", flush=True)
        print("=" * 80, flush=True)
        print(f"cycle={cycle}  llm_attempt={attempt}  {status}", flush=True)
        print("-" * 80, flush=True)
        print(f"seed={cfg.seed}  best_fitness={best_s}", flush=True)
        return

    lines = [
        "",
        "=" * 80,
        f"dataset={dataset_name}  seed={cfg.seed}  "
        f"benchmark_id={cfg.benchmark_id or '-'}  "
        f"cycle={cycle}  llm_attempt={attempt}  {status}  "
        f"best_fitness_so_far={best_s}",
        "-" * 80,
        "## SYSTEM PROMPT",
        system_prompt,
        "",
        "## USER PROMPT",
        user_prompt,
        "",
        "## MODEL RESPONSE (assistant content)",
        raw_response,
        "",
    ]
    if reasoning_trace:
        lines.extend(
            [
                "## REASONING TRACE (provider / thinking, when available)",
                str(reasoning_trace),
                "",
            ]
        )
    lines.append(f"## PARSED CANDIDATE KEYS ({len(parsed_keys)})")
    if parsed_keys:
        lines.extend(f"  - {k}" for k in parsed_keys)
    else:
        lines.append("  (none)")
    lines.append("")
    block = "\n".join(lines)
    print(block, flush=True)
    with verbose_transcript_path(run_dir).open("a", encoding="utf-8") as handle:
        handle.write(block)


def append_trace_record(
    *,
    trace_path: Path | None,
    benchmark_id: str,
    run_id: str,
    dataset_name: str,
    cfg: RunConfig,
    cycle: int,
    attempt: int,
    system_prompt: str,
    user_prompt: str,
    gen: Dict[str, Any],
    parsed_candidate_keys: List[str],
    valid_selected_count: int,
    batch_size_this_cycle: int,
    enough_valid: bool,
    run_dir: Path,
) -> None:
    if trace_path is None:
        return
    rt = gen.get("reasoning_trace")
    if rt is not None:
        rt = str(rt)
    record: Dict[str, Any] = {
        "benchmark_id": benchmark_id,
        "run_id": run_id,
        "cycle_id": build_edbo_cycle_id(run_id, cycle),
        "dataset": dataset_name,
        "model": cfg.llm.model,
        "backend": cfg.llm.backend,
        "random_seed": cfg.seed,
        "event_type": "campaign_llm_turn",
        "cycle": cycle,
        "attempt": attempt,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "response_text": str(gen.get("response_text") or ""),
        "reasoning_trace": rt,
        "raw_api_response": gen.get("raw_response"),
        "parsed_candidate_keys": list(parsed_candidate_keys),
        "valid_selected_count": int(valid_selected_count),
        "batch_size_this_cycle": int(batch_size_this_cycle),
        "enough_valid": bool(enough_valid),
        "run_dir": str(run_dir.resolve()),
    }
    append_llm_trace_record(trace_path, record)
