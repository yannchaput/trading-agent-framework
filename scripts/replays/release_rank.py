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
import os
import random
import re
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
MAX_FAULTS = 3  # faults in a row that stop a run: the server, not the releases
MIN_QUOTE_CHARS = 20  # a shorter quote is found in any release and proves nothing
MAX_RELEASE_AGE = timedelta(days=120)
ROWS_KEPT = 60  # ranks written per week at least; more while fewer than 30 of them may enter a book
RUNS = ("2026-12-23_004740_backtesting", "2026-12-25_173734_backtesting")
REVIEWS_EXPECTED = 118
PILOT_SIZE = 20
WEIGHT, COST = 0.098, 0.001  # per stock of the portfolio; per dollar traded
REPLAYS = Path(__file__).resolve().parents[2] / "docs/superpowers/replays"  # of this checkout: committed with the script
REPORT = REPLAYS / "2026-12-26-release-rank.md"
MIN_LUCK_BEATEN = 2 / 3  # share of the random books that book 1 must beat
RULE_HORIZON = 20  # sessions over which the scores must go with higher returns
MAX_UNSCORED = 0.05
DRAWS = 1_000
HORIZONS = (5, 20)
MIN_STOCKS = 5  # fewer stocks in a week say nothing about a ranking
FRESH_DAYS = 45
LOGGED_RETURNS = dict(zip(RUNS, (0.816, 1.302), strict=True))  # the real backtests, to 2026-12-04
ONE_LABEL_LIMIT = 0.70  # a rater giving one label more often than this cannot rank
_PLAIN = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', **dict.fromkeys("\u2010\u2011\u2012\u2013\u2014\u2015\u2212", "-")})
_UNSEEN = str.maketrans(dict.fromkeys("\u00ad\u200b\u200c\u200d\u2060\ufeff"))  # soft hyphen and zero-width characters


# --- the rules (pure) ----------------------------------------------------------------------------


def clean(text: str) -> str:
    """The text without invisible characters, and every odd space a plain one; line breaks stay."""
    return re.sub(r"[^\S\n]+", " ", text.translate(_UNSEEN))


def _plain(text: str) -> str:
    return "".join(clean(text).translate(_PLAIN).casefold().split())  # no spaces at all: stripped HTML leaves "Inc ." and "$ 3.1"


def quote_found(quote: str, release: str) -> bool:
    """Whether the release says the quote, whatever its spacing, case, curly quotes and dashes."""
    return len(" ".join(clean(quote).split())) >= MIN_QUOTE_CHARS and _plain(quote) in _plain(release)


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


def kept_rows(rows: Sequence[tuple[str, bool]], size: int = 30) -> list[tuple[str, bool]]:
    """The head of the ranking written for a week: at least `ROWS_KEPT` rows, and `size` stocks that may enter."""
    enter = 0
    for index, (_, volatile) in enumerate(rows):
        enter += not volatile
        if enter >= size and index + 1 >= ROWS_KEPT:
            return list(rows[: index + 1])
    return list(rows)


def shortlist(rows: Sequence[Sequence[Any]], held: Collection[str], size: int = 30) -> list[str]:
    """The first `size` of the (key, too volatile to enter) rows, in momentum order; a volatile stock only if held."""
    return [key for key, volatile in rows if not volatile or key in held][:size]


def needed(weeks: Sequence[Mapping[str, Any]]) -> list[str]:
    """The releases to score: of every stock that could enter a book, and of a volatile one that could still be held."""
    listed: set[str] = set()
    accessions: set[str] = set()
    for week in weeks:
        entries = set(shortlist(week["rows"], set()))
        stays = {key for key, _ in week["rows"] if key in listed}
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
    """The main checkout: the runs and the caches live there, not in a worktree."""
    return _script("bull_bear_bear_balance").MAIN


def _data(name: str) -> Path:
    return REPLAYS / "data" / name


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
                "rows": kept_rows(_ranking(prices, history, day, sessions[bisect_left(sessions, day) - 1])),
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
    """The releases without a result under this prompt version; a failed one is not tried again, unless it was a fault."""
    last = {line["accession"]: line for line in done if line["prompt_version"] == version}
    scored = {accession for accession, line in last.items() if not line.get("fault")}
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
    faults = 0
    for number, accession in enumerate(pending, start=1):
        release = releases[accession]
        if not server._server_up(panel.base_url):
            raise SystemExit(f"the LLM server at {panel.base_url} does not answer: stopped before {accession}")
        text = edgar.get_press_release(release["cik"], accession) or ""
        try:
            line = panel.rate(text, release["accepted_date"])
        except agents.server.ServerDown as exc:
            raise SystemExit(f"the LLM server went down during {accession}: nothing recorded ({exc})") from exc
        labels, refused = after_skeptic(line["ratings"], line["cuts"], clean(text)[: agents.MAX_RELEASE_CHARS]) if line["ok"] else ({}, 0)
        line |= {"accession": accession, "prompt_version": agents.PROMPT_VERSION, "model": os.environ.get("LLM_MODEL"), "labels": labels, "refused_cuts": refused}
        line["finished"] = datetime.now(MARKET_TZ).isoformat(timespec="seconds")
        with _data("release_rank_results.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(line) + "\n")
        print(f"  {number}/{len(pending)} {accession} ok={line['ok']} failed={line['failed_stage']} {line['seconds']}s {labels}", flush=True)
        faults = faults + 1 if line["fault"] else 0
        if faults >= MAX_FAULTS:
            raise SystemExit(f"{faults} faults in a row, last: {line['error']}: stopped; fix the server and run again, they are tried again")
    if args.pilot:
        _pilot_report(agents.PROMPT_VERSION, sample, len(wanted))


def _pilot_report(version: str, sample: Sequence[str], wanted: int) -> None:
    latest = {line["accession"]: line for line in _lines("release_rank_results.jsonl") if line["prompt_version"] == version}
    lines = [latest[accession] for accession in sample if accession in latest]
    for rater, shares in label_shares(lines).items():
        print(f"{rater}: " + ", ".join(f"{label} {shares[label]:.0%}" for label in LABELS if label in shares))
        if max(shares.values()) > ONE_LABEL_LIMIT:
            print(f"  WARNING: {rater} gives one label more than {ONE_LABEL_LIMIT:.0%} of the time: fix the prompt before the full run")
    if lines:
        mean = statistics.mean(line["seconds"] for line in lines)
        print(f"{sum(not line['ok'] for line in lines)} of {len(lines)} failed; {mean:.0f}s a release, about {mean * wanted / 3600:.1f} hours for all {wanted}")


# --- score (books, verdict, report; no agent) ------------------------------------------------------


def average_curve(curves: Sequence[Any]) -> Any:
    """One equity curve compounding the mean of the daily returns of several that start at 1.0."""
    returns = sum((curve / curve.shift(1, fill_value=1.0) - 1 for curve in curves[1:]), curves[0] / curves[0].shift(1, fill_value=1.0) - 1)
    return (1 + returns / len(curves)).cumprod()


def verdict(book: Any, bull_bear: Any, random_returns: Sequence[float], skill: float | None) -> dict[str, Any]:
    """The decision rule fixed in the spec, for book 1; a tie with bull_bear is a stop.

    `random_returns` are the total returns of random books from the same shortlist, `skill` the mean weekly rank
    correlation of the scores with the next returns, None when no week could be measured.
    """
    sim = _simulator()
    result = {
        "beats_bull_bear": bool(book.iloc[-1] > bull_bear.iloc[-1]),
        "drop_ok": bool(sim.max_drawdown(book)[0] >= sim.max_drawdown(bull_bear)[0]),
        "luck_beaten": sum(value < book.iloc[-1] - 1 for value in random_returns) / len(random_returns),
        "skill": skill,
    }
    result["go"] = result["beats_bull_bear"] and result["drop_ok"] and result["luck_beaten"] >= MIN_LUCK_BEATEN and skill is not None and skill > 0
    return result


def _simulator() -> Any:
    """`scripts/bull_bear/book_sim.py`."""
    path = Path(__file__).resolve().parents[1] / "bull_bear/book_sim.py"
    spec = importlib.util.spec_from_file_location("book_sim", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Market:
    """The prices and sessions the books trade on, and the weeks by trade day."""

    def __init__(self, data: Mapping[str, Any]) -> None:
        prices = _Prices(_universe())
        end = date.fromisoformat(data["sessions_end"])
        self.weeks = {date.fromisoformat(week["trade_day"]): week for week in data["weeks"]}
        keys = {key for week in data["weeks"] for key, _ in week["rows"]}
        keys |= {key for week in data["weeks"] for part in ("debates", "books") for held in week[part].values() for key in held}
        self.frames = {key: prices.frame(key).loc[:end] for key in sorted(keys | {"SHV"})}
        self.sessions = [day for day in prices.frame("SPY").index if min(self.weeks) <= day <= end]
        self.sim = _simulator()

    def book(self, picks: Any) -> Any:
        """The equity of the book `picks(week, held)` chooses at each trade day."""
        return self.sim.simulate(self.frames, self.sessions, lambda day, held: picks(self.weeks[day], held), WEIGHT, COST, trade_days=list(self.weeks))


def _scores_of(week: Mapping[str, Any], totals: Mapping[str, float]) -> dict[str, float]:
    """{key: score} of the week's stocks whose release was scored."""
    return {key: totals[accession] for key, accession in week["releases"].items() if accession in totals}


def _top30_book(market: _Market, totals: Mapping[str, float]) -> Any:
    return market.book(lambda week, held: pick(_scores_of(week, totals), shortlist(week["rows"], held), held))


def _debated_books(market: _Market, totals: Mapping[str, float]) -> Any:
    return average_curve([market.book(lambda week, held, run=run: pick(_scores_of(week, totals), week["debates"][run], held)) for run in RUNS])


def _logged_books(market: _Market) -> dict[str, Any]:
    return {run: market.book(lambda week, held, run=run: week["books"][run]) for run in RUNS}


def _momentum_book(market: _Market) -> Any:
    def picks(week: Mapping[str, Any], held: set[str]) -> list[str]:
        order = shortlist(week["rows"], held)
        return pick(dict.fromkeys(order, 0.0), order, held)

    return market.book(picks)


def check(_args: argparse.Namespace) -> None:
    """Does the simplified book reproduce the two real bull_bear runs? Needs `prepare`, no agent."""
    market = _Market(_saved()[0])
    for run, equity in _logged_books(market).items():
        simulated = float(equity.loc[: date(2026, 12, 4)].iloc[-1]) - 1
        gap = 100 * math.log((1 + simulated) / (1 + LOGGED_RETURNS[run]))
        print(f"{run}: simulated {simulated:+.1%}, real {LOGGED_RETURNS[run]:+.1%}, gap {gap:+.1f} log points to 2026-12-04")


def _row(name: str, equity: Any, sim: Any) -> str:
    years = (equity.index[-1] - equity.index[0]).days / 365.25
    return f"| {name} | {equity.iloc[-1] - 1:+.1%} | {equity.iloc[-1] ** (1 / years) - 1:+.1%} | {sim.max_drawdown(equity)[0]:.1%} |"


def weekly_ranks(market: Any, keys_of: Any, score_of: Any, horizon: int) -> list[float]:
    """Per week, the rank correlation of `score_of(week, key)` with the return over `horizon` sessions, on `keys_of(week)`."""
    import pandas as pd

    weekly = []
    for day, week in market.weeks.items():
        start = bisect_left(market.sessions, day)
        if start + horizon >= len(market.sessions):
            continue
        exit_day = market.sessions[start + horizon]
        pairs = []
        for key in keys_of(week):
            value, opens = score_of(week, key), market.frames[key]["open"]
            if value is not None and day in opens.index and exit_day in opens.index:
                pairs.append((value, opens[exit_day] / opens[day] - 1))
        if len(pairs) >= MIN_STOCKS:
            correlation = pd.Series([s for s, _ in pairs]).corr(pd.Series([r for _, r in pairs]), method="spearman")
            if not math.isnan(correlation):
                weekly.append(correlation)
    return weekly


def _top30_skill(market: _Market, scores: Mapping[str, float]) -> list[float]:
    """`weekly_ranks` of {release: score} on every scored stock of the top 30, at the rule's horizon."""
    return weekly_ranks(market, lambda week: shortlist(week["rows"], set()), lambda week, key: scores.get(week["releases"].get(key)), RULE_HORIZON)


def _correlations(market: _Market, groups: Mapping[str, Any]) -> list[str]:
    """Mean weekly rank correlation, on each run's debated stocks, of each `score_of(week, run, key)` with the forward return."""
    from trading_agent_strategies.bull_bear.batch.agent_scores import newey_west_t

    out = ["| Ranking | Run | " + " | ".join(f"{h} sessions (t)" for h in HORIZONS) + " |", "|---|---|" + "---|" * len(HORIZONS)]
    for name, score_of in groups.items():
        for run in RUNS:
            cells = []
            for horizon in HORIZONS:
                weekly = weekly_ranks(market, lambda week, run=run: week["debates"][run], lambda week, key, run=run, of=score_of: of(week, run, key), horizon)
                t = newey_west_t(weekly, lags=0 if horizon == 5 else 3) if len(weekly) > 2 else None
                cells.append("-" if not weekly else f"{statistics.mean(weekly):+.3f} ({'-' if t is None else f'{t:+.2f}'}, {len(weekly)} weeks)")
            out.append(f"| {name} | {run[:17]} | " + " | ".join(cells) + " |")
    return out


def _report(market: _Market, releases: Mapping[str, Mapping[str, Any]], results: Mapping[str, Mapping[str, Any]], wanted: Sequence[str]) -> list[str]:
    ok = {accession: results[accession] for accession in wanted if results[accession]["ok"]}
    totals = {accession: total(line["labels"]) for accession, line in ok.items()}
    unskeptical = {accession: total(line["ratings"]) for accession, line in ok.items()}
    logged = _logged_books(market)
    bull_bear, momentum = average_curve(list(logged.values())), _momentum_book(market)
    books = {"1. release_rank, top 30": _top30_book(market, totals), "2. release_rank, bull_bear's shortlist": _debated_books(market, totals)}
    book_1 = books["1. release_rank, top 30"]

    random_returns = []
    generator = random.Random(0)
    for _ in range(DRAWS):
        draw = {accession: generator.random() for accession in totals}
        random_returns.append(float(_top30_book(market, draw).iloc[-1]) - 1)
    weekly = _top30_skill(market, totals)
    result = verdict(book_1, bull_bear, random_returns, statistics.mean(weekly) if weekly else None)

    unscored = 1 - len(ok) / len(wanted)
    if unscored > MAX_UNSCORED:
        first = f"VOID: {unscored:.1%} of the releases are unscored, more than {MAX_UNSCORED:.0%}"
    else:
        first = "GO: book 1 earns the 2020-21 replay" if result["go"] else "STOP: bull_bear stays"

    out = [first, "", f"# release_rank replay ({date.today()}), prompts {next(iter(ok.values()))['prompt_version']}", ""]
    skill = "-" if result["skill"] is None else f"{result['skill']:+.3f} over {len(weekly)} weeks"
    out += [
        "## The rule (book 1)",
        "",
        "| Condition | Result | Met |",
        "|---|---|---|",
        f"| 1. Returns more than bull_bear | {book_1.iloc[-1] - 1:+.1%} against {bull_bear.iloc[-1] - 1:+.1%} | {result['beats_bull_bear']} |",
        f"| 1. Largest fall not deeper | {market.sim.max_drawdown(book_1)[0]:.1%} against {market.sim.max_drawdown(bull_bear)[0]:.1%} | {result['drop_ok']} |",
        f"| 2. Beats 2 random books in 3 | beats {result['luck_beaten']:.1%} | {result['luck_beaten'] >= MIN_LUCK_BEATEN} |",
        f"| 3. Higher scores earn more over {RULE_HORIZON} sessions | {skill} | {result['skill'] is not None and result['skill'] > 0} |",
    ]
    everything = {**books, "3. bull_bear (mean of the runs)": bull_bear, "4. momentum top 10": momentum, "1 without the skeptic": _top30_book(market, unskeptical)}
    out += ["", "## Books", "", "| Book | Return | CAGR | Largest fall |", "|---|---|---|---|"]
    out += [_row(name, equity, market.sim) for name, equity in everything.items()]
    out += ["", f"Random scores, {DRAWS} draws: median {statistics.median(random_returns):+.1%}."]

    half = list(market.weeks)[len(market.weeks) // 2]
    out += ["", f"## By half (split at {half})", "", "| Book | First half | Second half |", "|---|---|---|"]
    for name, equity in everything.items():
        early = float(equity.loc[:half].iloc[-1])
        out.append(f"| {name} | {early - 1:+.1%} | {float(equity.iloc[-1]) / early - 1:+.1%} |")

    def score(values: Mapping[str, float], max_age: int = 10_000, min_age: int = 0) -> Any:
        def of(week: Mapping[str, Any], run: str, key: str) -> float | None:
            accession = week["releases"].get(key)
            if accession not in values:
                return None
            age = (date.fromisoformat(week["date"]) - date.fromisoformat(releases[accession]["accepted_date"])).days
            return values[accession] if min_age <= age <= max_age else None

        return of

    levels = {"low": 1, "medium": 2, "high": 3}

    def bull(week: Mapping[str, Any], run: str, key: str) -> float | None:
        # On the stocks the panel scored only, so that both rank the same ones.
        return levels.get(week["bull"][run].get(key)) if week["releases"].get(key) in totals else None

    out += ["", "## Ranking skill (reported, not decisive)", ""]
    out += _correlations(
        market,
        {
            "panel": score(totals),
            "panel without skeptic": score(unskeptical),
            f"panel, release up to {FRESH_DAYS} days": score(totals, max_age=FRESH_DAYS),
            "panel, older release": score(totals, min_age=FRESH_DAYS + 1),
            "bull_bear's bull": bull,
        },
    )
    slots = [week["releases"].get(key) for week in market.weeks.values() for key in shortlist(week["rows"], set())]
    out += [
        "",
        "## Data",
        "",
        f"- {len(wanted)} releases to score, {len(wanted) - len(ok)} unscored.",
        f"- {sum(line['refused_cuts'] for line in ok.values())} skeptic cuts refused (not lower, or a quote the release lacks), {sum(len(line['cuts']) for line in ok.values())} made.",
        f"- {slots.count(None) / len(slots):.1%} of the top-30 slots had no release; {sum(not release['text_ok'] for release in releases.values())} releases had no text.",
    ]
    return out


def score(_args: argparse.Namespace) -> None:
    """Print the verdict and write the report."""
    agents = _script("release_rank_agents")
    data, releases, wanted = _saved()
    results = {line["accession"]: line for line in _lines("release_rank_results.jsonl") if line["prompt_version"] == agents.PROMPT_VERSION}
    if len(models := {line["model"] for line in results.values()}) > 1:
        raise SystemExit(f"the results mix the models {sorted(map(str, models))}: one replay is one model")
    if missing := [accession for accession in wanted if accession not in results]:
        raise SystemExit(f"{len(missing)} releases have no result under prompts {agents.PROMPT_VERSION}: run `run` first")
    out = _report(_Market(data), releases, results, wanted)
    REPORT.write_text("\n".join(out) + "\n")
    print("\n".join(out))
    print(f"\nwritten to {REPORT}")


def main(argv: Sequence[str] | None = None) -> None:
    """Run one command."""
    parser = argparse.ArgumentParser(description="release_rank ratings replay")
    commands = parser.add_subparsers(required=True)
    commands.add_parser("prepare", help="shortlists and releases, no agent").set_defaults(func=prepare)
    scoring = commands.add_parser("run", help="score the releases with the agents (GPU)")
    scoring.add_argument("--pilot", action="store_true", help=f"only {PILOT_SIZE} releases, spread over the window")
    scoring.add_argument("--limit", type=int, help="stop after this many new releases")
    scoring.set_defaults(func=run)
    commands.add_parser("check", help="compare the simulated bull_bear books with the real runs").set_defaults(func=check)
    commands.add_parser("score", help="books, verdict and report").set_defaults(func=score)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
