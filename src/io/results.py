from __future__ import annotations

import contextlib
import json
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List

try:
    import fcntl  # type: ignore[attr-defined]

    _HAS_FCNTL = True
except ImportError:
    _HAS_FCNTL = False

try:
    import numpy as np

    _HAS_NUMPY = True
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]
    _HAS_NUMPY = False

STATISTICAL_BUNDLE_FILE = "statistical_bundle.json"
LLM_TRACE_LOCK_FILE = ".llm_trace_bank.lock"

_trace_locks: Dict[str, threading.Lock] = {}
_trace_locks_guard = threading.Lock()


def _thread_lock_for_path(path: Path) -> threading.Lock:
    key = str(path.resolve())
    with _trace_locks_guard:
        if key not in _trace_locks:
            _trace_locks[key] = threading.Lock()
        return _trace_locks[key]


def json_safe(value: Any) -> Any:
    """Subset of ALDE hypothesis_utils.json_safe for trace records."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(v) for v in value]
    if _HAS_NUMPY and isinstance(value, np.integer):  # type: ignore[union-attr]
        return int(value)
    if _HAS_NUMPY and isinstance(value, np.floating):  # type: ignore[union-attr]
        return float(value)
    if _HAS_NUMPY and isinstance(value, np.bool_):  # type: ignore[union-attr]
        return bool(value)
    if hasattr(value, "item") and callable(value.item):
        try:
            return json_safe(value.item())
        except Exception:
            pass
    return value


def build_edbo_run_id(dataset: str, model: str, seed: int) -> str:
    return f"{dataset}__{slugify_model_name(model)}__seed-{int(seed)}"


def build_edbo_cycle_id(run_id: str, cycle: int) -> str:
    return f"{run_id}__cycle-{int(cycle):03d}"


def append_llm_trace_record(trace_path: Path, record: Dict[str, Any]) -> None:
    """
    Append one JSON object per line to a shared trace bank (all seeds / runs).
    Uses advisory flock on POSIX when available (HPC shared FS); else a process lock via threading.
    """
    ensure_dir(trace_path.parent)
    line = json.dumps(json_safe(record), ensure_ascii=True, default=str) + "\n"
    lock_path = trace_path.parent / LLM_TRACE_LOCK_FILE

    if _HAS_FCNTL:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with open(lock_path, "a", encoding="utf-8") as lock_fp:
            fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX)
            try:
                with trace_path.open("a", encoding="utf-8") as out:
                    out.write(line)
            finally:
                fcntl.flock(lock_fp.fileno(), fcntl.LOCK_UN)
    else:
        with _thread_lock_for_path(trace_path):
            with trace_path.open("a", encoding="utf-8") as out:
                out.write(line)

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
        json.dump(response_bank, handle, indent=2, default=str)


@contextlib.contextmanager
def _bundle_write_lock(bundle_dir: Path, *, timeout_s: float = 600.0) -> Iterator[None]:
    """Serialize updates to ``statistical_bundle.json``.

    Prefer POSIX ``flock`` on a lock file; on Lustre/GPFS/Cray, ``flock`` often fails
    (e.g. errno 524) — fall back to an atomic ``mkdir`` spin-lock in ``bundle_dir``.
    """
    lock_file = bundle_dir / ".statistical_bundle.lock"
    lock_dir = bundle_dir / ".statistical_bundle.lock.dir"
    fp = None
    flock_ok = False
    if _HAS_FCNTL:
        ensure_dir(bundle_dir)
        try:
            fp = open(lock_file, "a", encoding="utf-8")
            fcntl.flock(fp.fileno(), fcntl.LOCK_EX)  # type: ignore[attr-defined]
            flock_ok = True
        except OSError:
            if fp is not None:
                fp.close()
                fp = None
    if not flock_ok:
        deadline = time.time() + timeout_s
        while True:
            try:
                lock_dir.mkdir(exist_ok=False)
                break
            except FileExistsError:
                if time.time() > deadline:
                    raise TimeoutError(
                        f"Could not acquire statistical bundle lock after {timeout_s}s: {lock_dir}"
                    ) from None
                time.sleep(0.05)
    try:
        yield
    finally:
        if fp is not None:
            try:
                fcntl.flock(fp.fileno(), fcntl.LOCK_UN)  # type: ignore[attr-defined]
            finally:
                fp.close()
        else:
            try:
                lock_dir.rmdir()
            except OSError:
                pass


def save_indices_tensor(run_dir: Path, tensor_name: str, indices: List[int]) -> None:
    # Keep the function name for backwards compatibility, but store plain JSON
    # so API-mode runs do not depend on torch.
    out_name = tensor_name[:-3] + ".json" if tensor_name.endswith(".pt") else tensor_name
    out_path = run_dir / out_name
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump([int(i) for i in indices], handle, indent=2)


def append_statistical_run_to_bundle(
    bundle_dir: Path,
    *,
    seed: int,
    indices: List[int],
    meta: Dict[str, Any],
    bo_config: Dict[str, Any],
) -> Path:
    """Append one seed's trajectory to a single JSON per campaign (HPC-friendly).

    Writes ``bundle_dir / statistical_bundle.json`` with shared ``meta`` and
    ``bo_config``, and ``seeds``: ``{ "<seed>": [idx, ...], ... }``.

    Uses ``fcntl`` advisory locking when available so array jobs can append safely
    on a shared filesystem.
    """
    ensure_dir(bundle_dir)
    bundle_path = bundle_dir / STATISTICAL_BUNDLE_FILE
    meta_shared = {k: v for k, v in meta.items() if k != "seed"}

    def _write() -> None:
        if bundle_path.exists():
            data = json.loads(bundle_path.read_text(encoding="utf-8"))
            if data.get("meta") != meta_shared:
                raise ValueError(
                    f"Inconsistent meta for {bundle_path}: existing vs new differ. "
                    "Use a separate bundle directory per campaign configuration."
                )
            if data.get("bo_config") != bo_config:
                raise ValueError(
                    f"Inconsistent bo_config for {bundle_path}: existing vs new differ."
                )
            seeds = data.setdefault("seeds", {})
        else:
            data = {
                "format_version": 1,
                "meta": meta_shared,
                "bo_config": bo_config,
                "seeds": {},
            }
            seeds = data["seeds"]
        seeds[str(int(seed))] = [int(i) for i in indices]
        bundle_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    with _bundle_write_lock(bundle_dir):
        _write()
    return bundle_path
