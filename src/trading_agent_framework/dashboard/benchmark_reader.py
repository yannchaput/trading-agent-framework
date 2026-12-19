"""Read-only access to vLLM benchmark results (sibling repo benchmark-vllm-models).

Layout: <results>/<kind>/<YYYYMMDD-HHMMSS>/ (kind: trading, coding or media) with meta.json, summary.json and one <model key>.jsonl per model.
A run is complete once summary.json exists; until then it is not listed. Streamlit-free, like
reader.py: the Models page adds the caching. Nothing in this module writes into the results directory; the one
write is the Models page saving a run's ``description.json`` through ``reader.save_description``.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from trading_agent_framework.config.env import find_project_root
from trading_agent_framework.dashboard.models import (
    BenchmarkModel,
    BenchmarkRun,
    BenchmarkRunRef,
    Check,
    ScenarioRun,
    ScenarioRuns,
    ScenarioScore,
)

BENCHMARK_DIR_FLAG = "--benchmark-dir"
DEFAULT_RESULTS_DIR = Path("..") / "benchmark-vllm-models" / "results"


class BenchmarkReadError(Exception):
    """A benchmark run's files are missing or malformed."""


def split_benchmark_dir(argv: Sequence[str]) -> tuple[list[str], str | None]:
    """Remove ``--benchmark-dir PATH`` / ``--benchmark-dir=PATH`` from argv; return (the rest, PATH)."""
    rest: list[str] = []
    value: str | None = None
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == BENCHMARK_DIR_FLAG:
            if i + 1 >= len(argv):
                raise SystemExit(f"{BENCHMARK_DIR_FLAG} needs a path")
            value = argv[i + 1]
            i += 2
            continue
        if arg.startswith(BENCHMARK_DIR_FLAG + "="):
            value = arg.split("=", 1)[1]
        else:
            rest.append(arg)
        i += 1
    return rest, value


def resolve_results_dir(argv: Sequence[str], start: Path | None = None) -> Path:
    """``--benchmark-dir`` if given, else benchmark-vllm-models/results next to the project root."""
    _, value = split_benchmark_dir(argv)
    if value is not None:
        return Path(value).expanduser().resolve()
    return (find_project_root(start) / DEFAULT_RESULTS_DIR).resolve()


def scan_benchmark_runs(base: Path, kind: str) -> list[BenchmarkRunRef]:
    """Complete runs (meta.json and summary.json present) under `base/kind`, newest first."""
    base = base / kind
    if not base.is_dir():
        return []
    refs: list[BenchmarkRunRef] = []
    for child in base.iterdir():
        if not (child.is_dir() and (child / "meta.json").is_file() and (child / "summary.json").is_file()):
            continue
        try:
            refs.append(BenchmarkRunRef.from_path(child))
        except ValueError:
            continue
    refs.sort(key=lambda ref: ref.started_at, reverse=True)
    return refs


def load_benchmark_run(ref: BenchmarkRunRef) -> BenchmarkRun:
    """Join meta.json and summary.json on the model key."""
    meta = _read_json(ref.path / "meta.json")
    summary = _read_json(ref.path / "summary.json")
    try:
        return _build_run(ref, meta, summary)
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise BenchmarkReadError(f"Malformed benchmark run {ref.run_id}: {exc!r}") from exc


def load_scenario_runs(ref: BenchmarkRunRef, model_key: str, scenario_id: str) -> ScenarioRuns:
    """Every repeat of `scenario_id` in <model_key>.jsonl, sorted by repeat.

    Streams the file line by line; a line that is not a valid record is skipped and counted.
    """
    path = ref.path / f"{model_key}.jsonl"
    runs: list[ScenarioRun] = []
    skipped = 0
    try:
        with path.open(encoding="utf-8") as lines:
            for line in lines:
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                    if record["scenario_id"] != scenario_id:
                        continue
                    runs.append(_build_scenario_run(record))
                except json.JSONDecodeError, KeyError, TypeError, ValueError, AttributeError:
                    skipped += 1
    except OSError as exc:
        raise BenchmarkReadError(f"Cannot read {path.name}: {exc}") from exc
    runs.sort(key=lambda run: run.repeat)
    return ScenarioRuns(runs=tuple(runs), skipped_lines=skipped)


def _build_scenario_run(record: dict[str, Any]) -> ScenarioRun:
    metrics = record.get("metrics") or {}
    return ScenarioRun(
        repeat=int(record["repeat"]),
        status=str(record["status"]),
        passed=bool(record["passed"]),
        partial=float(record["partial"]),
        error=record.get("error"),
        checks=tuple(Check(type=str(check["type"]), passed=bool(check["passed"]), reason=str(check.get("reason", ""))) for check in record.get("checks") or []),
        total_s=_opt_float(metrics.get("total_s")),
        tool_calls=_opt_int(metrics.get("tool_calls")),
        model_calls=_opt_int(metrics.get("model_calls")),
        tokens_per_s=_opt_float(metrics.get("tokens_per_s")),
        completion_tokens=_opt_int(metrics.get("completion_tokens")),
    )


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BenchmarkReadError(f"Cannot read {path.name}: {exc}") from exc


def _build_run(ref: BenchmarkRunRef, meta: dict[str, Any], summary: Any) -> BenchmarkRun:
    if not isinstance(summary, list):
        raise TypeError("summary.json is not a list of models")
    meta_models = {entry["key"]: entry for entry in meta["models"]}
    versions = meta.get("vllm_versions") or {}
    return BenchmarkRun(
        ref=ref,
        started_at=_opt_datetime(meta.get("started_at")) or ref.started_at,
        finished_at=_opt_datetime(meta.get("finished_at")),
        repeats=int(meta["repeats"]),
        timeout_s=float(meta["timeout_s"]),
        scenarios=tuple(str(scenario) for scenario in meta["scenarios"]),
        models=tuple(_build_model(entry, meta_models.get(entry["key"], {}), versions.get(entry["key"])) for entry in summary),
    )


def _build_model(entry: dict[str, Any], meta_model: dict[str, Any], vllm_version: str | None) -> BenchmarkModel:
    return BenchmarkModel(
        key=str(entry["key"]),
        display_name=str(entry.get("display_name") or meta_model.get("display_name") or entry["key"]),
        served_name=meta_model.get("served_name"),
        vllm_version=vllm_version,
        ran=bool(entry.get("ran", True)),
        error=entry.get("error"),
        overall=_opt_float(entry.get("overall")),
        overall_all=_opt_float(entry.get("overall_all")),
        mean_partial=_opt_float(entry.get("mean_partial")),
        categories={str(name): float(score) for name, score in (entry.get("categories") or {}).items()},
        scenarios={
            str(scenario_id): ScenarioScore(passed=int(score["passed"]), runs=int(score["runs"]), mean_partial=float(score["mean_partial"]))
            for scenario_id, score in (entry.get("scenarios") or {}).items()
        },
        runs_passed=_opt_int(entry.get("runs_passed")),
        runs_total=_opt_int(entry.get("runs_total")),
        text_tool_calls=_opt_int(entry.get("text_tool_calls")),
        avg_tool_calls=_opt_float(entry.get("avg_tool_calls")),
        median_run_s=_opt_float(entry.get("median_run_s")),
        median_tokens_per_s=_opt_float(entry.get("median_tokens_per_s")),
        timeouts=_opt_int(entry.get("timeouts")),
        errors=_opt_int(entry.get("errors")),
    )


def _opt_float(value: Any) -> float | None:
    return None if value is None else float(value)


def _opt_int(value: Any) -> int | None:
    return None if value is None else int(value)


def _opt_datetime(value: Any) -> datetime | None:
    return datetime.fromisoformat(value) if value else None
