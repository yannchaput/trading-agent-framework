"""Replay: do five agents reading earnings releases pick better stocks than bull_bear?

Not a repo command; kept for the record. Spec `docs/superpowers/specs/2026-12-26-release-rank-replay-design.md`, which fixes
the decision rule before any result. Commands, from the repository root: `uv run python scripts/replays/release_rank.py
prepare`, then `run --pilot`, `run` and `score`.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import statistics
from bisect import bisect_left, bisect_right
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from datetime import date, datetime, timedelta
from functools import partial
from pathlib import Path
from typing import Any

from trading_agent_framework.fundamentals import sec
from trading_agent_framework.utils.clock import MARKET_TZ

LABELS = ("poor", "weak", "mixed", "good", "excellent")  # worst to best; only code turns them into 1-5
RATERS = ("demand", "cash", "edge")
MIN_QUOTE_CHARS = 20  # a shorter quote is found in any release and proves nothing
MAX_RELEASE_AGE = timedelta(days=120)
ROWS_KEPT = 60  # ranks written per week: past the top 30, what a holding may still be
RUNS = ("2026-12-23_004740_backtesting", "2026-12-25_173734_backtesting")
REVIEWS_EXPECTED = 118
PILOT_SIZE = 20
ONE_LABEL_LIMIT = 0.70  # a rater giving one label more often than this cannot rank
_PLAIN = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-"})


# --- the rules (pure) ----------------------------------------------------------------------------


def _plain(text: str) -> str:
    return " ".join(text.translate(_PLAIN).casefold().split())


def quote_found(quote: str, release: str) -> bool:
    """Whether the release says the quote, whatever its spacing, case, curly quotes and dashes."""
    plain = _plain(quote)
    return len(plain) >= MIN_QUOTE_CHARS and plain in _plain(release)


def after_skeptic(ratings: Mapping[str, str], cuts: Sequence[Mapping[str, str]], release: str) -> tuple[dict[str, str], int]:
    """The labels after the skeptic's cuts, and how many cuts were refused (not lower, or a quote the release lacks)."""
    labels, refused = dict(ratings), 0
    for cut in cuts:
        rater, label = cut["rater"], cut["label"]
        if LABELS.index(label) < LABELS.index(labels[rater]) and quote_found(cut["quote"], release):
            labels[rater] = label
        else:
            refused += 1
    return labels, refused


def total(labels: Mapping[str, str]) -> int:
    """The score of a release: the three labels as 1-5, added (3-15)."""
    return sum(LABELS.index(labels[rater]) + 1 for rater in RATERS)


def pick(scores: Mapping[str, float], order: Sequence[str], held: Collection[str], size: int = 10, keep: int = 15) -> list[str]:
    """The book: holdings still ranked `keep` or better by score stay, then the best of the others, `size` in all.

    `order` is the momentum order, best first, and breaks ties. A stock without a score is not eligible.
    """
    ranked = sorted((symbol for symbol in order if symbol in scores), key=lambda symbol: -scores[symbol])  # stable: ties keep `order`
    kept = [symbol for symbol in ranked[:keep] if symbol in held][:size]
    new = [symbol for symbol in ranked if symbol not in kept][: size - len(kept)]
    chosen = {*kept, *new}
    return [symbol for symbol in ranked if symbol in chosen]


def newest_release(payloads: Sequence[dict[str, Any]], cik: str, now: datetime) -> dict[str, Any] | None:
    """The newest 8-K with an earnings release (item 2.02) public at `now`, None when the newest is older than 120 days."""
    found = [row for payload in payloads for row in sec.parse_filings(payload, cik=cik, as_of=now, form="8-K", limit=1_000) if "2.02" in row["items"].split(",")]
    newest = max(found, key=lambda row: row["filing_date"], default=None)
    return newest if newest and now.date() - date.fromisoformat(newest["filing_date"]) <= MAX_RELEASE_AGE else None


def shortlist(rows: Sequence[Sequence[Any]], held: Collection[str], size: int = 30) -> list[str]:
    """The first `size` of the (key, too volatile to enter) rows, in momentum order; a volatile stock only if held."""
    return [key for key, volatile in rows if not volatile or key in held][:size]


def needed(weeks: Sequence[Mapping[str, Any]]) -> list[str]:
    """The releases to score: of every stock that could enter a book, and of a volatile one that could still be held."""
    listed: set[str] = set()
    accessions: set[str] = set()
    for week in weeks:
        entries = set(shortlist(week["rows"], set()))
        stays = {key for key, _ in week["rows"][:ROWS_KEPT] if key in listed}
        debated = {key for keys in week["debates"].values() for key in keys}
        accessions.update(week["releases"][key] for key in entries | stays | debated if key in week["releases"])
        listed |= entries
    return sorted(accessions)


# --- prepare (reads the built universe, the logged runs and the SEC; no agent) ---------------------


def _script(name: str) -> Any:
    """A sibling replay script as a module."""
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _main_checkout() -> Path:
    """The main checkout: the runs, the caches and `docs/` live there, not in a worktree."""
    return _script("bull_bear_bear_balance").MAIN


def _data(name: str) -> Path:
    return _main_checkout() / "docs/superpowers/replays/data" / name


def _universe() -> Any:
    """The built top-stocks universe, READ ONLY: `ensure_universe_history` may rebuild it under a running backtest."""
    from trading_agent_strategies.common.all_stocks import build

    main = _main_checkout()
    path = main / "data/universe" / build.TOP_STOCKS.history_file
    history = build._load_usable(path, build.TOP_STOCKS)
    if history is None or not history.covers(date(2024, 9, 1), date(2026, 12, 1)):
        raise SystemExit(f"{path} is missing or does not cover the replay: not rebuilding it from here")
    return build._load(history, path, main / "cache" / build.TOP_STOCKS.cache_name)


class _Prices:
    """Each listing's bars over its own life, indexed by session date."""

    def __init__(self, stocks: Any) -> None:
        self.cache_dir = stocks.cache_dir
        self.by_key = {listing.key: listing for listing in stocks.listings}
        self.by_ticker: dict[str, list[Any]] = {}
        for listing in stocks.listings:
            self.by_ticker.setdefault(listing.ticker, []).append(listing)
        self._frames: dict[str, Any] = {}

    def frame(self, key: str) -> Any:
        """The bars of a listing key; a fund (SPY, SHV) is read under its ticker."""
        from trading_agent_strategies.common.all_stocks.bars import read_bars

        if key not in self._frames:
            listing = self.by_key.get(key)
            frame = read_bars(self.cache_dir, listing.file if listing else key)
            frame.index = [stamp.date() for stamp in frame.index]
            self._frames[key] = frame.loc[listing.first_session : listing.last_session] if listing else frame
        return self._frames[key]

    def owner(self, ticker: str, day: date) -> Any:
        """The company that had the ticker that day."""
        from trading_agent_strategies.common.all_stocks.listings import owner_at

        return owner_at(self.by_ticker.get(ticker, []), day)


def _ranking(prices: _Prices, history: Any, day: date, previous: date) -> list[tuple[str, bool]]:
    """bull_bear's momentum ranking for a review on `day`: (listing key, too volatile to enter), best first."""
    from trading_agent_strategies.common.scoring import rank, score_stock
    from trading_agent_strategies.common.universe_history import month_universe
    from trading_agent_strategies.common.universe_params import BACKTEST_FUNDS
    from trading_agent_strategies.cross_momentum.parameters import CONFIG

    anything = {**CONFIG, "max_volatility": math.inf}
    rows = []
    for ticker in month_universe(history, day, exclude=BACKTEST_FUNDS):
        owner = prices.owner(ticker, day)
        if owner is None:
            continue
        frame = prices.frame(owner.key)
        end = bisect_left(frame.index, day)
        if end == 0 or frame.index[end - 1] != previous:
            continue
        past = frame.iloc[max(0, end - 300) : end]
        row = score_stock(
            owner.key,
            past["close"].tolist(),
            past["volume"].tolist(),
            anything,
            traded_closes=past["traded_close"].tolist(),
            traded_volumes=past["traded_volume"].tolist(),
        )
        if row is not None:
            rows.append(row)
    return [(ranked.row.symbol, ranked.row.volatility > CONFIG["max_volatility"]) for ranked in rank(rows)]


def _reviews() -> dict[str, dict[str, Any]]:
    """{run: {date: review}} of the two bull_bear runs, which must cover the same weeks."""
    from trading_agent_strategies.bull_bear.batch.agent_scores import scored_reviews
    from trading_agent_strategies.bull_bear.batch.scores_cli import read_reviews

    runs = {run: {r["date"]: r for r in scored_reviews(read_reviews(_main_checkout() / "logs/bull_bear/backtesting" / run / "reviews.jsonl")[0])} for run in RUNS}
    first, second = (list(reviews) for reviews in runs.values())
    if first != second or len(first) != REVIEWS_EXPECTED:
        raise SystemExit(f"the runs have {len(first)} and {len(second)} reviews, expected the same {REVIEWS_EXPECTED}")
    return runs


def _key(prices: _Prices, day: date, ticker: str) -> str:
    """The listing key of the company that had the ticker that day."""
    owner = prices.owner(ticker, day)
    if owner is not None:
        return owner.key
    # An older run can have debated a stock that a later rebuild of the universe dropped: its cached prices still serve.
    if (prices.cache_dir / "bars" / f"{ticker}.parquet").exists():
        print(f"  {day}: {ticker} is no longer listed in the universe, kept on its cached prices")
        return ticker
    raise SystemExit(f"{day}: no company had the ticker {ticker}")


def _weeks(prices: _Prices, history: Any, runs: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """One entry per review: the ranking and what each run debated, held and rated, all by listing key."""
    sessions = list(prices.frame("SPY").index)
    weeks = []
    for text in runs[RUNS[0]]:
        day = date.fromisoformat(text)

        key = partial(_key, prices, day)
        reviews = {run: runs[run][text] for run in RUNS}
        weeks.append(
            {
                "date": text,
                "trade_day": sessions[bisect_right(sessions, day)].isoformat(),
                "rows": _ranking(prices, history, day, sessions[bisect_left(sessions, day) - 1])[:ROWS_KEPT],
                "debates": {run: [key(entry["symbol"]) for entry in review["debate_set"]] for run, review in reviews.items()},
                "books": {run: [key(ticker) for ticker in review["book"]] for run, review in reviews.items()},
                "bull": {run: {key(case["symbol"]): case["conviction"] for case in review.get("bull") or []} for run, review in reviews.items()},
            }
        )
    return weeks


def _add_releases(weeks: list[dict[str, Any]], prices: _Prices, stocks: Any) -> list[dict[str, Any]]:
    """Set each week's {key: accession} and return one record per distinct release, with its text fetched and cached."""
    from trading_agent_framework.fundamentals.edgar_client import default_client
    from trading_agent_framework.utils.errors import FundamentalsError, FundamentalsNotFoundError
    from trading_agent_strategies.common.all_stocks.sec_records import past_records

    edgar = default_client(_main_checkout())
    records = past_records(edgar, date(2024, 9, 1), date(2026, 12, 4), stocks)
    pages: dict[str, list[dict[str, Any]]] = {}
    releases: dict[str, dict[str, Any]] = {}

    def company(key: str, day: date) -> str | None:
        if key in prices.by_key:
            return records.company_id(prices.by_key[key], day)
        try:
            return edgar.ticker_to_cik(key)  # dropped from the universe: today's id is the only one
        except FundamentalsError:
            return None

    def payloads(cik: str) -> list[dict[str, Any]]:
        if cik not in pages:
            try:
                recent = edgar.get_submissions_payload(cik, as_of=datetime(2026, 12, 24, tzinfo=MARKET_TZ))
                older = [{"filings": {"recent": edgar.get_submissions_page(name)}} for name in sec.older_pages(recent, date(2024, 5, 1))]
                pages[cik] = [recent, *older]
            except FundamentalsNotFoundError:
                pages[cik] = []
        return pages[cik]

    for number, week in enumerate(weeks, start=1):
        day = date.fromisoformat(week["date"])
        noon = datetime(day.year, day.month, day.day, 12, tzinfo=MARKET_TZ)
        keys = [key for key, _ in week["rows"]] + [key for debated in week["debates"].values() for key in debated]
        week["releases"] = {}
        for key in dict.fromkeys(keys):
            cik = company(key, day)
            filing = newest_release(payloads(cik), cik, noon) if cik else None
            if filing is None:
                continue
            accession = filing["accession_number"]
            week["releases"][key] = accession
            if accession not in releases:
                text = edgar.get_press_release(cik, accession) or ""  # a failed download raises: rerun, the cache keeps the rest
                releases[accession] = {"accession": accession, "cik": cik, "accepted_date": filing["filing_date"], "chars": len(text), "text_ok": bool(text)}
        print(f"  week {number}/{len(weeks)} {week['date']}: {len(releases)} releases so far", flush=True)
    return [releases[accession] for accession in sorted(releases)]


def _summary(weeks: Sequence[Mapping[str, Any]], releases: Sequence[Mapping[str, Any]]) -> None:
    info = {release["accession"]: release for release in releases}
    slots = [week["releases"].get(key) for week in weeks for key in shortlist(week["rows"], set())]
    top = {accession for accession in slots if accession}
    debated = {week["releases"][key] for week in weeks for keys in week["debates"].values() for key in keys if key in week["releases"]}
    wanted = needed(weeks)
    lengths = [info[a]["chars"] for a in wanted if info[a]["text_ok"]]
    print(f"{len(weeks)} weeks; distinct releases: top 30 {len(top)}, debated {len(debated)}, to score {sum(info[a]['text_ok'] for a in wanted)}")
    print(f"top-30 slots without a release {slots.count(None) / len(slots):.1%}, releases to score without text {sum(not info[a]['text_ok'] for a in wanted)}")
    print(f"text length quartiles (chars): {[round(q) for q in statistics.quantiles(lengths, n=4)]}")
    for run in RUNS:
        overlap = [len(set(shortlist(week["rows"], set(), 10)) & set(week["debates"][run])) / 10 for week in weeks]
        print(f"plain top 10 inside what {run} debated: {statistics.mean(overlap):.0%}")


def prepare(_args: argparse.Namespace) -> None:
    """Write the weeks and the releases; safe to run again, the SEC texts are cached."""
    _script("bull_bear_bear_balance")._load_env()
    stocks = _universe()
    prices = _Prices(stocks)
    weeks = _weeks(prices, stocks.history, _reviews())
    releases = _add_releases(weeks, prices, stocks)
    _data("").mkdir(parents=True, exist_ok=True)
    _data("release_rank_releases.jsonl").write_text("".join(json.dumps(release) + "\n" for release in releases))
    _data("release_rank_weeks.json").write_text(json.dumps({"sessions_end": prices.frame("SPY").index[-1].isoformat(), "weeks": weeks}))
    _summary(weeks, releases)


# --- run (the agents, GPU) -------------------------------------------------------------------------


def todo(wanted: Sequence[str], done: Sequence[Mapping[str, Any]], version: str) -> list[str]:
    """The releases without a result under this prompt version; a failed one is not tried again."""
    scored = {line["accession"] for line in done if line["prompt_version"] == version}
    return [accession for accession in wanted if accession not in scored]


def pilot_sample(wanted: Sequence[str], size: int = PILOT_SIZE) -> list[str]:
    """`size` of `wanted`, evenly spaced from the first to the last; `wanted` is in date order."""
    if len(wanted) <= size:
        return list(wanted)
    return [wanted[round(n * (len(wanted) - 1) / (size - 1))] for n in range(size)]


def label_shares(lines: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, float]]:
    """Per rater, the share of each label over the scored releases, before the skeptic."""
    ratings = [line["ratings"] for line in lines if line["ok"]]
    return {rater: {label: n / len(ratings) for label, n in Counter(r[rater] for r in ratings).items()} for rater in RATERS} if ratings else {}


def _lines(name: str) -> list[dict[str, Any]]:
    """The lines of a data file, none when it does not exist yet."""
    path = _data(name)
    return [json.loads(row) for row in path.read_text().splitlines() if row.strip()] if path.is_file() else []


def _saved() -> tuple[dict[str, Any], dict[str, dict[str, Any]], list[str]]:
    """What `prepare` wrote, and the releases to score (those with a text), oldest first."""
    path = _data("release_rank_weeks.json")
    if not path.is_file():
        raise SystemExit(f"{path} is missing: run `prepare` first")
    data = json.loads(path.read_text())
    releases = {release["accession"]: release for release in _lines("release_rank_releases.jsonl")}
    wanted = [accession for accession in needed(data["weeks"]) if releases[accession]["text_ok"]]
    return data, releases, sorted(wanted, key=lambda accession: (releases[accession]["accepted_date"], accession))


def run(args: argparse.Namespace) -> None:
    """Score every release not yet in the results file; `--pilot` scores a sample and prints its labels and timing."""
    server = _script("bull_bear_bear_balance")
    server._load_env()
    from trading_agent_framework.fundamentals.edgar_client import default_client

    agents = _script("release_rank_agents")
    _, releases, wanted = _saved()
    sample = pilot_sample(wanted) if args.pilot else wanted
    done = _lines("release_rank_results.jsonl")
    pending = todo(sample, done, agents.PROMPT_VERSION)[: args.limit]
    print(f"prompts {agents.PROMPT_VERSION}: {len(pending)} releases to score, {len(sample) - len(pending)} of {len(sample)} done or left out")
    edgar = default_client(_main_checkout())
    panel = agents.Panel()
    for number, accession in enumerate(pending, start=1):
        release = releases[accession]
        if not server._server_up(panel.base_url):
            raise SystemExit(f"the LLM server at {panel.base_url} does not answer: stopped before {accession}")
        text = edgar.get_press_release(release["cik"], accession) or ""
        try:
            line = panel.rate(text, release["accepted_date"])
        except agents.server.ServerDown as exc:
            raise SystemExit(f"the LLM server went down during {accession}: nothing recorded ({exc})") from exc
        labels, refused = after_skeptic(line["ratings"], line["cuts"], text[: agents.MAX_RELEASE_CHARS]) if line["ok"] else ({}, 0)
        line |= {"accession": accession, "prompt_version": agents.PROMPT_VERSION, "labels": labels, "refused_cuts": refused}
        line["finished"] = datetime.now(MARKET_TZ).isoformat(timespec="seconds")
        with _data("release_rank_results.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(line) + "\n")
        print(f"  {number}/{len(pending)} {accession} ok={line['ok']} failed={line['failed_stage']} {line['seconds']}s {labels}", flush=True)
    if args.pilot:
        _pilot_report(agents.PROMPT_VERSION, sample, len(wanted))


def _pilot_report(version: str, sample: Sequence[str], wanted: int) -> None:
    lines = [line for line in _lines("release_rank_results.jsonl") if line["prompt_version"] == version and line["accession"] in set(sample)]
    for rater, shares in label_shares(lines).items():
        print(f"{rater}: " + ", ".join(f"{label} {shares[label]:.0%}" for label in LABELS if label in shares))
        if max(shares.values()) > ONE_LABEL_LIMIT:
            print(f"  WARNING: {rater} gives one label more than {ONE_LABEL_LIMIT:.0%} of the time: fix the prompt before the full run")
    if lines:
        mean = statistics.mean(line["seconds"] for line in lines)
        print(f"{sum(not line['ok'] for line in lines)} of {len(lines)} failed; {mean:.0f}s a release, about {mean * wanted / 3600:.1f} hours for all {wanted}")


def main(argv: Sequence[str] | None = None) -> None:
    """Run one command."""
    parser = argparse.ArgumentParser(description="release_rank ratings replay")
    commands = parser.add_subparsers(required=True)
    commands.add_parser("prepare", help="shortlists and releases, no agent").set_defaults(func=prepare)
    scoring = commands.add_parser("run", help="score the releases with the agents (GPU)")
    scoring.add_argument("--pilot", action="store_true", help=f"only {PILOT_SIZE} releases, spread over the window")
    scoring.add_argument("--limit", type=int, help="stop after this many new releases")
    scoring.set_defaults(func=run)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
