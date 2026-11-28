"""Replay: does bull_bear's judge pick better stocks when it sees bull and bear ratings averaged over three runs?

Not a repo command; kept for the record. Spec `docs/superpowers/specs/2026-11-28-bull-bear-averaged-ratings-design.md`.

Source: the 2Y run 2026-11-14_075902 (109 reviews, news on, before the Benzinga archive drop). The researcher is not
rerun. Per review, three arms: `single-1` and `single-2` (bull, bear, judge, as today; the second is the rerun-noise arm)
and `averaged` (a third bull and bear run; the judge gets each stock's labels averaged over runs 1-3: low=1, medium=2,
high=3, label low if the mean < 1.5, high if > 2.5, else medium, with the argument of the run nearest the mean, ties to
the earliest). The judge never sees a number.

The rule, frozen on 2026-11-28 before any result. Per review and arm, A = mean forward return of the judge's `in` stocks
from the open after the review to the open 20 sessions later. d = A(averaged) - mean(A(single-1), A(single-2)),
noise = A(single-1) - A(single-2). Only reviews all arms completed count; more than 5 failed reviews voids the replay.
KEEP if all three hold, else DROP:
1. mean(d) > 0;
2. Newey-West t of d >= 1 (3 lags);
3. mean(d) > |mean(noise)|.

Run from the repository root: `uv run python scripts/replays/bull_bear_averaged_ratings.py run [--limit N]` (resumable:
a review already in the results file is skipped), then `... score`.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import statistics
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any


def _load(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


v1 = _load("bull_bear_bear_balance")  # parse_log, _server_up, _load_env, ServerDown, MAIN
anon = _load("bull_bear_anonymized")  # _Debate: bull, bear and judge built as the strategy builds them

RUN_DIR = v1.MAIN / "logs/bull_bear/backtesting/2026-11-14_075902_backtesting"
REVIEWS_EXPECTED = 109
# `anon` loads its own copy of v1 and sets its review count; this copy is ours.
vars(v1)["REVIEWS_EXPECTED"] = REVIEWS_EXPECTED
RESULTS = v1.MAIN / "docs/superpowers/replays/data/averaged_ratings_results.jsonl"  # docs/ is local only: kept in the main checkout
REPORT = v1.MAIN / "docs/superpowers/replays/2026-11-28-bull-bear-averaged-ratings.md"
MAX_FAILED = 5
ARMS = ("single-1", "single-2", "averaged")
VALUE = {"low": 1, "medium": 2, "high": 3}


# --- averaging (pure) ---------------------------------------------------------------------------


def average_label(ratings: Sequence[str]) -> str:
    """The label of the ratings' mean as 1/2/3; with three runs the mean is never 1.5 or 2.5."""
    mean = statistics.mean(VALUE[rating] for rating in ratings)
    return "low" if mean < 1.5 else "high" if mean > 2.5 else "medium"


def representative(ratings: Sequence[str]) -> int:
    """The index of the rating nearest the mean, ties to the earliest."""
    mean = statistics.mean(VALUE[rating] for rating in ratings)
    return min(range(len(ratings)), key=lambda index: abs(VALUE[ratings[index]] - mean))


def averaged_cases(runs: Sequence[Mapping[str, Mapping[str, Any]]], field: str) -> dict[str, dict[str, Any]]:
    """{symbol: the representative run's case with `field` set to the averaged label and `split` if no run said it}."""
    out = {}
    for symbol in runs[0]:
        cases = [run[symbol] for run in runs]
        ratings = [case[field] for case in cases]
        label = average_label(ratings)
        out[symbol] = {**cases[representative(ratings)], field: label, "split": label not in ratings}
    return out


# --- run ----------------------------------------------------------------------------------------


def judge_context(
    logged: Mapping[str, Any],
    bull: Mapping[str, Mapping[str, Any]],
    bear: Mapping[str, Mapping[str, Any]],
    params: Any,
) -> dict[str, Any]:
    """The judge's context as the strategy builds it: only the labels and texts of each case reach the judge."""
    stocks = []
    for stock in logged["stocks"]:
        symbol = stock["fact_sheet"]["symbol"]
        entry = {
            "fact_sheet": stock["fact_sheet"],
            "note": stock["note"],
            "bull": {key: bull[symbol][key] for key in ("conviction", "argument")},
            "bear": {key: bear[symbol][key] for key in ("risk", "concern", "argument")},
        }
        if "previous_verdict" in stock:
            entry["previous_verdict"] = stock["previous_verdict"]
        stocks.append(entry)
    return {
        "current_datetime": logged["current_datetime"],
        "stocks": stocks,
        "constraints": {"max_in": params.max_book_size, "reason_max_chars": params.reason_max_chars},
    }


class _StageFailed(Exception):
    """A stage with no valid submission after the forced retry."""


def replay_review(day: str, logged: Mapping[str, Any]) -> dict[str, Any]:
    """One review: bull, bear and judge for `single-1` and `single-2`, a third bull and bear, then the averaged judge."""
    from trading_agent_framework.strategies.bull_bear.prompts import bear_task, bull_task, judge_task

    debate = anon._Debate()
    params, recorder = debate.params, debate.recorder
    shown = [stock["fact_sheet"]["symbol"] for stock in logged["stocks"]]
    evidence = [{"fact_sheet": stock["fact_sheet"], "note": stock["note"]} for stock in logged["stocks"]]
    base = {"current_datetime": logged["current_datetime"], "stocks": evidence, "constraints": {"argument_max_chars": params.argument_max_chars}}
    previous = {s["fact_sheet"]["symbol"]: s["previous_verdict"]["verdict"] for s in logged["stocks"] if "previous_verdict" in s}
    line: dict[str, Any] = {"date": day, "ok": False, "failed_stage": None, "bull": [], "bear": [], "verdicts": {}}

    def stage(label: str, name: str, tool: str, task: str, context: dict[str, Any]) -> Any:
        if not debate.stage(name, tool, task, context):
            line["failed_stage"] = label
            raise _StageFailed
        return recorder.submission

    def judge(arm: str, bull: Mapping[str, Any], bear: Mapping[str, Any]) -> None:
        recorder.expect_verdicts(shown, max_in=params.max_book_size, previous=previous)
        result = stage(f"judge-{arm}", "judge", "submit_verdicts", judge_task(params.reason_max_chars), judge_context(logged, bull, bear, params))
        line["verdicts"][arm] = [asdict(verdict) for verdict in result.verdicts]

    started = time.monotonic()
    try:
        for number in (1, 2, 3):
            recorder.expect_bull(shown)
            bull = {c.symbol: asdict(c) for c in stage(f"bull-{number}", "bull", "submit_bull_case", bull_task(params.argument_max_chars), base)}
            line["bull"].append(list(bull.values()))
            recorder.expect_bear(shown)
            bear = {c.symbol: asdict(c) for c in stage(f"bear-{number}", "bear", "submit_bear_case", bear_task(params.argument_max_chars), base)}
            line["bear"].append(list(bear.values()))
            if number < 3:
                judge(f"single-{number}", bull, bear)
        averaged = {side: averaged_cases([{case["symbol"]: case for case in run} for run in line[side]], field) for side, field in (("bull", "conviction"), ("bear", "risk"))}
        line["averaged"] = {side: list(cases.values()) for side, cases in averaged.items()}
        judge("averaged", averaged["bull"], averaged["bear"])
        line["ok"] = True
    except _StageFailed:
        pass
    finally:
        line["seconds"] = round(time.monotonic() - started, 1)
    return line


def _results() -> list[dict[str, Any]]:
    if not RESULTS.is_file():
        return []
    return [json.loads(row) for row in RESULTS.read_text(encoding="utf-8").splitlines() if row.strip()]


def _sample() -> list[dict[str, Any]]:
    return [record for record in v1.read_reviews(RUN_DIR / "reviews.jsonl") if not record.get("abandoned") and record.get("debate_set")]


def run(args: argparse.Namespace) -> None:
    """Every review not yet in the results file, in date order; `--limit` stops after that many new ones."""
    v1._load_env()
    from trading_agent_framework.agents.config import LLMCredentials

    base_url = LLMCredentials.from_env().base_url
    judge_log = v1.parse_log(RUN_DIR / "backtest.log")["judge"]
    done = {line["date"] for line in _results()}
    todo = [record["date"] for record in _sample() if record["date"] not in done]
    print(f"{len(todo)} reviews to do, {len(done)} done")
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    for day in todo[: args.limit]:
        if not v1._server_up(base_url):
            raise SystemExit(f"the LLM server at {base_url} does not answer: stopped before {day}")
        print(f"{datetime.now().strftime('%H:%M:%S')} {day} ...", flush=True)
        try:
            line = replay_review(day, judge_log[day]["context"])
        except anon.v1.ServerDown as exc:  # raised by anon's `_Debate`, whose copy of v1 is not ours
            raise SystemExit(f"the LLM server went down during {day}: nothing recorded ({exc})") from exc
        line["finished"] = datetime.now(UTC).isoformat(timespec="seconds")
        with RESULTS.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(line) + "\n")
        ins = {arm: [v["symbol"] for v in verdicts if v["verdict"] == "in"] for arm, verdicts in line["verdicts"].items()}
        print(f"  ok={line['ok']} failed={line['failed_stage']} {line['seconds']}s in={ins}", flush=True)


# --- score --------------------------------------------------------------------------------------


def gate(d: Sequence[float], noise: Sequence[float], t: float | None) -> list[bool]:
    """The frozen rule's three tests."""
    mean = statistics.mean(d)
    return [mean > 0, t is not None and t >= 1, mean > abs(statistics.mean(noise))]


def verdict(*, replayed: int, total: int, failed: int, tests: Sequence[bool]) -> str:
    """The gate's outcome; `tests` is empty with too few scorable reviews. No early verdict on a partial run."""
    if replayed < total:
        return f"NOT FINISHED ({replayed} of {total} reviews replayed)"
    if failed > MAX_FAILED:
        return "VOID (too many failed reviews)"
    if not tests:
        return "NO VERDICT (fewer than 3 scorable reviews)"
    return "KEEP" if all(tests) else "DROP"


def in_return(verdicts: Sequence[Mapping[str, Any]], rows: Mapping[str, Any]) -> float | None:
    """The mean raw forward return of the judge's `in` stocks that have one; None with none."""
    values = [rows[v["symbol"]].raw for v in verdicts if v["verdict"] == "in" and v["symbol"] in rows]
    return statistics.mean(values) if values else None


def paired(per: Sequence[Mapping[str, float | None]]) -> tuple[list[float], list[float], int]:
    """(d, noise, reviews left out) over each review's per-arm A; a review with any arm empty is left out."""
    full = [{arm: value for arm, value in p.items() if value is not None} for p in per]
    full = [p for p in full if len(p) == len(ARMS)]
    d = [p["averaged"] - (p["single-1"] + p["single-2"]) / 2 for p in full]
    noise = [p["single-1"] - p["single-2"] for p in full]
    return d, noise, len(per) - len(full)


def split_by_outcome(lines: Sequence[Mapping[str, Any]]) -> tuple[list[Mapping[str, Any]], int]:
    """(completed reviews, failed count)."""
    done = [line for line in lines if line["ok"]]
    return done, len(lines) - len(done)


def _spread(calls: Mapping[str, str], rows: Mapping[str, Any], good: str, bad: str) -> float | None:
    sides = [[rows[s].excess for s, call in calls.items() if call == label and s in rows] for label in (good, bad)]
    return statistics.mean(sides[0]) - statistics.mean(sides[1]) if all(sides) else None


def _fmt(values: Sequence[float | None]) -> str:
    present = [v for v in values if v is not None]
    return f"{statistics.mean(present):+.2%} (n={len(present)})" if present else "-"


def _cases(line: Mapping[str, Any], side: str, field: str, source: int | str) -> dict[str, str]:
    cases = line["averaged"][side] if source == "averaged" else line[side][source]
    return {case["symbol"]: case[field] for case in cases}


def _distribution(done: Sequence[Mapping[str, Any]], side: str, field: str, sources: Sequence[int | str]) -> str:
    counts = Counter(label for line in done for source in sources for label in _cases(line, side, field, source).values())
    total = sum(counts.values()) or 1
    return ", ".join(f"{label} {counts[label] / total:.0%}" for label in VALUE)


def score(_args: argparse.Namespace) -> None:
    """The keep/drop rule and the non-gating tables, printed and written to the report."""
    from trading_agent_framework.strategies.bull_bear.batch.agent_scores import forward_returns, newey_west_t
    from trading_agent_framework.strategies.bull_bear.batch.scores_cli import fetch_opens

    sample = {record["date"]: record for record in _sample()}
    lines = [line for line in _results() if line["date"] in sample]
    done, failed = split_by_outcome(lines)
    done.sort(key=lambda line: line["date"])
    out = [
        f"# bull_bear averaged ratings replay ({date.today()})",
        "",
        f"Source `{RUN_DIR.name}`: {len(sample)} reviews, {len(lines)} replayed, {len(done)} completed by all arms, {failed} failed.",
        "",
    ]
    if not done:
        raise SystemExit("no completed review: nothing to score")
    opens, calendar = fetch_opens([list(sample.values())], today=date.today())
    tests: list[bool] = []
    for horizon in (20, 5):
        returns = forward_returns([sample[line["date"]] for line in done], opens, calendar, horizons=(horizon,))
        rows: dict[str, dict[str, Any]] = {}
        for row in returns.rows:
            rows.setdefault(row.review.isoformat(), {})[row.symbol] = row
        per = [{arm: in_return(line["verdicts"][arm], rows.get(line["date"], {})) for arm in ARMS} for line in done]
        d, noise, left_out = paired(per)
        t = newey_west_t(d, lags=3 if horizon == 20 else 0) if len(d) > 2 else None
        out += [f"## Horizon {horizon} sessions", ""]
        out += [f"- {arm} judge `in` return: {_fmt([p[arm] for p in per])}" for arm in ARMS]
        if len(d) >= 3:
            out.append(f"- d {statistics.mean(d):+.2%} (t {t:+.2f}), rerun noise {statistics.mean(noise):+.2%}, n={len(d)}, left out {left_out}")
        for side, field, good, bad in (("bull", "conviction", "high", "low"), ("bear", "risk", "low", "high")):
            for source, name in ((0, "run 1"), (1, "run 2"), (2, "run 3"), ("averaged", "averaged")):
                spreads = [_spread(_cases(line, side, field, source), rows.get(line["date"], {}), good, bad) for line in done]
                out.append(f"- {side} {good} - {bad} excess, {name}: {_fmt(spreads)}")
        if horizon == 20 and len(d) >= 3:
            tests = gate(d, noise, t)
        if horizon == 5:
            for arm in ARMS:
                book = math.prod(1 + (p[arm] or 0.0) for p in per) - 1  # an empty week counts as flat
                out.append(f"- {arm} compounded weekly `in` book: {book:+.1%}")
        out.append("")
    out.append("## Books and ratings")
    out.append("")
    for arm in ARMS:
        ins = [sum(v["verdict"] == "in" for v in line["verdicts"][arm]) for line in done]
        out.append(f"- {arm}: mean `in` count {statistics.mean(ins):.1f}")
    for arm in ARMS[1:]:
        same = [base[v["symbol"]] == v["verdict"] for line in done for base in [{v["symbol"]: v["verdict"] for v in line["verdicts"]["single-1"]}] for v in line["verdicts"][arm]]
        out.append(f"- verdict agreement of {arm} with single-1: {sum(same) / len(same):.0%} of {len(same)}")
    for side, field in (("bull", "conviction"), ("bear", "risk")):
        out.append(f"- {side} labels, single runs: {_distribution(done, side, field, (0, 1, 2))}")
        out.append(f"- {side} labels, averaged: {_distribution(done, side, field, ('averaged',))}")
        splits = sum(case["split"] for line in done for case in line["averaged"][side])
        out.append(f"- {side} split cases (argument from a run rated a level away): {splits}")
    out += ["", f"Gate (20 sessions): tests {tests} -> **{verdict(replayed=len(lines), total=len(sample), failed=failed, tests=tests)}**"]
    text = "\n".join(out) + "\n"
    print(text)
    REPORT.write_text(text, encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> None:
    """Parse the subcommand and run it."""
    parser = argparse.ArgumentParser(description="bull_bear averaged ratings replay")
    sub = parser.add_subparsers(required=True)
    p_run = sub.add_parser("run")
    p_run.add_argument("--limit", type=int, default=None)
    p_run.set_defaults(func=run)
    sub.add_parser("score").set_defaults(func=score)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
