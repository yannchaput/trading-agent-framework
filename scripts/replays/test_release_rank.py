"""Tests of the release_rank replay (run by hand: `uv run pytest scripts/replays/test_release_rank.py`)."""

from __future__ import annotations

import importlib.util
from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from trading_agent_framework.utils.errors import AgentError

_SCRIPTS = Path(__file__).resolve().parents[1]


def _load(path: str) -> Any:
    spec = importlib.util.spec_from_file_location(Path(path).stem, _SCRIPTS / path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sim = _load("bull_bear/book_sim.py")
rr = _load("replays/release_rank.py")
agents = _load("replays/release_rank_agents.py")


def test_simulate_trades_only_on_the_given_days() -> None:
    """Given trade days replace the weekly rule."""
    days = [date(2024, 1, d) for d in (2, 3, 4)]
    a = pd.DataFrame({"open": [10.0, 10.0, 20.0], "close": [10.0, 10.0, 20.0]}, index=days)
    asked = []

    def picks(day: date, held: set[str]) -> list[str]:
        asked.append(day)
        return ["A"]

    equity = sim.simulate({"A": a}, days, picks, weight=0.5, cost=0.0, trade_days=[days[1]])
    assert asked == [days[1]]
    assert list(equity) == [1.0, 1.0, 1.5]


# --- the rules -----------------------------------------------------------------------------------

RELEASE = "Revenue fell 12%\n to $3.1 billion.  We lowered our full\u2013year outlook, the company\u2019s second cut."
RATINGS = {"demand": "good", "cash": "mixed", "edge": "excellent"}


def cut(rater: str, label: str, quote: str = "We lowered our full-year outlook") -> dict[str, str]:
    """One skeptic cut."""
    return {"rater": rater, "label": label, "quote": quote}


@pytest.mark.parametrize(
    ("quote", "found"),
    [
        ("Revenue fell 12% to $3.1 billion", True),
        ("we lowered our full-year outlook, the company's second cut", True),
        ("Revenue fell 21% to $3.1 billion", False),
        ("We lowered our full\u2011year outlook", True),  # other dashes
        ("We lowered our full\u2212year outlook", True),
        ("We low\u200bered our full-year outlook", True),  # zero width
        ("Revenue fell 12% to $ 3.1 billion .", True),  # spacing the HTML stripper leaves
        ("Revenue", False),  # under 20 characters proves nothing
        ("", False),
    ],
)
def test_quote_found(quote: str, found: bool) -> None:
    """A quote counts only when the release says it."""
    assert rr.quote_found(quote, RELEASE) is found


def test_a_quoted_cut_lowers_the_label() -> None:
    """The skeptic lowers a label with a true quote."""
    assert rr.after_skeptic(RATINGS, [cut("demand", "poor")], RELEASE) == ({**RATINGS, "demand": "poor"}, 0)


@pytest.mark.parametrize("bad", [cut("demand", "weak", "an invented sentence, not there"), cut("cash", "good"), cut("edge", "excellent")])
def test_an_invented_quote_or_a_raise_changes_nothing(bad: dict[str, str]) -> None:
    """Invented quotes, raises and no-ops are refused and counted."""
    assert rr.after_skeptic(RATINGS, [bad], RELEASE) == (RATINGS, 1)


def test_total() -> None:
    """Labels count 1 to 5, worst to best."""
    assert rr.total(RATINGS) == 4 + 3 + 5


def test_pick_ranks_by_score_then_momentum() -> None:
    """Ties go to the better momentum rank."""
    assert rr.pick({"A": 9, "B": 12, "C": 9}, ["C", "A", "B"], set(), size=2) == ["B", "C"]


def test_pick_keeps_a_holding_through_rank_15_only() -> None:
    """A holding stays through score rank 15."""
    order = [f"S{n:02d}" for n in range(1, 21)]
    scores = {symbol: 20 - n for n, symbol in enumerate(order)}
    assert "S15" in rr.pick(scores, order, {"S15"})
    assert "S16" not in rr.pick(scores, order, {"S16"})
    assert len(rr.pick(scores, order, {"S15"})) == 10


def test_pick_with_few_scored_stocks() -> None:
    """An unscored stock is never picked, and the book may be short."""
    assert rr.pick({"A": 5}, ["B", "A"], {"B"}) == ["A"]


# --- releases and shortlists ---------------------------------------------------------------------

NOON = datetime(2025, 5, 6, 12, 0, tzinfo=ZoneInfo("America/New_York"))  # a Tuesday


def payload(*rows: tuple[str, str, str, str]) -> dict[str, Any]:
    """A submissions payload from (form, items, accession, acceptance time)."""
    columns = {
        "form": [r[0] for r in rows],
        "items": [r[1] for r in rows],
        "accessionNumber": [r[2] for r in rows],
        "acceptanceDateTime": [r[3] for r in rows],
        "filingDate": [r[3][:10] for r in rows],
        "primaryDocument": ["d.htm" for _ in rows],
    }
    return {"filings": {"recent": columns}}


def test_a_release_accepted_after_noon_waits_a_week() -> None:
    """12:30 ET on the review's Tuesday is not visible at 12:00."""
    filed = payload(("8-K", "2.02,9.01", "new", "2025-05-06T16:30:00.000Z"), ("8-K", "2.02", "old", "2025-02-04T21:05:00.000Z"))
    assert rr.newest_release([filed], "1", NOON)["accession_number"] == "old"
    assert rr.newest_release([filed], "1", NOON + timedelta(days=7))["accession_number"] == "new"


def test_only_results_filings_count() -> None:
    """Another 8-K item, or a 10-Q, is not an earnings release."""
    filed = payload(("8-K", "5.02", "a", "2025-05-01T12:00:00.000Z"), ("10-Q", "", "b", "2025-05-01T12:00:00.000Z"))
    assert rr.newest_release([filed], "1", NOON) is None


def test_an_old_release_does_not_count() -> None:
    """124 days is too old."""
    assert rr.newest_release([payload(("8-K", "2.02", "a", "2025-01-02T12:00:00.000Z"))], "1", NOON) is None


def test_older_pages_are_read() -> None:
    """The release can sit on an older submissions page."""
    older = payload(("8-K", "2.02", "a", "2025-05-01T12:00:00.000Z"))
    assert rr.newest_release([payload(), older], "1", NOON)["accession_number"] == "a"


def test_shortlist_lets_a_volatile_stock_stay_but_not_enter() -> None:
    """The volatility filter gates new entries only."""
    rows = [("A", True), ("B", False), ("C", True), ("D", False)]
    assert rr.shortlist(rows, {"C"}, size=2) == ["B", "C"]


def test_needed_releases_cover_new_entries_and_past_ones() -> None:
    """A volatile stock is scored only if it could be held."""
    rows = [[f"K{n:02d}", False] for n in range(30)]
    first = {"rows": rows, "debates": {}, "releases": {"K00": "a0", "V": "av"}}
    second = {"rows": [["V", True], *rows], "debates": {"run": ["D"]}, "releases": {"V": "av2", "K00": "a0", "D": "ad"}}
    never = {"rows": [["V", True], *rows], "debates": {}, "releases": {"V": "av"}}
    assert rr.needed([never]) == []
    assert rr.needed([first, second]) == ["a0", "ad"]
    listed = {"rows": [["V", False]], "debates": {}, "releases": {"V": "av"}}
    assert rr.needed([listed, second]) == ["a0", "ad", "av", "av2"]


# --- the agents' tools ---------------------------------------------------------------------------


def test_a_rating_must_be_one_of_the_five_labels() -> None:
    """Any other word goes back to the model."""
    recorder = agents.ReleaseRecorder()
    tools = agents.submit_tools(recorder)
    recorder.expect_rating()
    assert "poor, weak, mixed, good, excellent" in tools["submit_rating"]("strong buy", "x")["error"]
    assert tools["submit_rating"]("Good", "Revenue up 20%.") == {"status": "recorded"}
    assert recorder.submission == {"label": "good", "reason": "Revenue up 20%."}


def test_no_cut_is_a_valid_answer() -> None:
    """The skeptic may find nothing."""
    recorder = agents.ReleaseRecorder()
    recorder.expect_cuts()
    assert agents.submit_tools(recorder)["submit_cuts"]([]) == {"status": "recorded"}


def test_two_cuts_of_one_rater_are_refused() -> None:
    """One cut per rater."""
    recorder = agents.ReleaseRecorder()
    recorder.expect_cuts()
    one = {"rater": "cash", "label": "weak", "quote": "q"}
    assert "error" in agents.submit_tools(recorder)["submit_cuts"]([one, one])


@pytest.mark.parametrize("facts", [[], ["  "]])
def test_facts_need_at_least_one(facts: list[str]) -> None:
    """An empty reading is not a reading."""
    recorder = agents.ReleaseRecorder()
    recorder.expect_facts()
    assert "error" in agents.submit_tools(recorder)["submit_facts"](facts)


def test_no_prompt_shows_numbers_for_labels_or_what_is_held() -> None:
    """Agents see words only, and nothing about the book."""
    text = " ".join(agents.ALL_PROMPTS).lower()
    assert not any(word in text for word in ("held", "holding", "weight", "1 to 5", "score"))


class FakePanelAgents:
    """Five fake agents: each calls its submit tool once, or says nothing when it is in `silent`."""

    def __init__(self, silent: tuple[str, ...] = (), broken: tuple[str, ...] = ()) -> None:
        """Agents named in `silent` never submit, those in `broken` raise."""
        self.broken = broken
        self.silent, self.seen, self.forced = silent, {}, []
        self.tools: dict[str, Any] = {}
        self.prompts: dict[str, str] = {}

    def create(self, *, name: str, tools: list[Any], **_: Any) -> None:
        """Remember the agent's submit tool."""
        self.tools[name] = tools[0]

    def __getitem__(self, name: str) -> Any:
        """The agent of that name."""

        def run(prompt: str, *, context: dict[str, Any], force_tool: str | None, **_: Any) -> None:
            self.seen[name] = context
            self.prompts[name] = prompt
            if force_tool:
                self.forced.append(name)
            if name in self.broken:
                raise AgentError("boom")
            if name in self.silent:
                return
            tool = self.tools[name]
            if name == "reader":
                tool(["Revenue fell 12%."])
            elif name == "skeptic":
                tool([])
            else:
                tool("mixed", "Balanced.")

        return SimpleNamespace(run=run)


def test_raters_see_the_facts_and_never_the_release() -> None:
    """The panel runs the five agents on their own evidence."""
    fake = FakePanelAgents()
    line = agents.Panel(manager=fake, base_url="http://unused").rate("The full release.", "2025-05-01")
    assert line["ok"] and line["failed_stage"] is None
    assert line["ratings"] == {"demand": "mixed", "cash": "mixed", "edge": "mixed"}
    assert "The full release." not in fake.prompts["demand"] + str(fake.seen["demand"])
    assert "The full release." in fake.prompts["skeptic"]


def test_a_silent_agent_gets_one_forced_retry_then_fails_the_release() -> None:
    """No third try, and no later agent runs."""
    fake = FakePanelAgents(silent=("cash",))
    line = agents.Panel(manager=fake, base_url="http://unused").rate("The full release.", "2025-05-01")
    assert (line["ok"], line["failed_stage"]) == (False, "cash")
    assert fake.forced == ["cash"]
    assert "edge" not in fake.seen


def test_a_ticker_the_rebuilt_list_dropped_is_kept_when_its_bars_are_cached(tmp_path: Path) -> None:
    """An older run can have debated a stock the current universe no longer lists."""
    (tmp_path / "bars").mkdir()
    (tmp_path / "bars" / "INDV.parquet").touch()
    prices = rr._Prices(SimpleNamespace(cache_dir=tmp_path, listings=[]))
    assert rr._key(prices, date(2026, 1, 6), "INDV") == "INDV"
    with pytest.raises(SystemExit, match="NONE"):
        rr._key(prices, date(2026, 1, 6), "NONE")


# --- the run -------------------------------------------------------------------------------------


def test_todo_skips_what_this_prompt_version_already_scored() -> None:
    """Failed releases count as done; another version does not."""
    done = [
        {"accession": "a", "prompt_version": "v1", "ok": True},
        {"accession": "b", "prompt_version": "v1", "ok": False},
        {"accession": "c", "prompt_version": "v0", "ok": True},
    ]
    assert rr.todo(["a", "b", "c", "d"], done, "v1") == ["c", "d"]


def test_pilot_sample_spreads_over_the_dates() -> None:
    """Twenty distinct releases from first to last, or all of them when there are fewer."""
    many = [f"r{n:03d}" for n in range(100)]
    chosen = rr.pilot_sample(many)
    assert len(set(chosen)) == 20
    assert (chosen[0], chosen[-1]) == ("r000", "r099")
    assert rr.pilot_sample(many[:5]) == many[:5]


def test_label_shares_ignore_failed_releases() -> None:
    """Shares per rater, before the skeptic."""
    lines = [{"ok": True, "ratings": dict.fromkeys(rr.RATERS, label)} for label in ("good", "good", "mixed", "poor")]
    lines.append({"ok": False, "ratings": {"demand": "weak"}})
    assert rr.label_shares(lines)["demand"] == {"good": 0.5, "mixed": 0.25, "poor": 0.25}


# --- the verdict ---------------------------------------------------------------------------------

DAYS = [date(2024, 1, 1) + timedelta(days=n) for n in range(30)]
WEEKS = DAYS[::5]


def curve(*weekly: float) -> pd.Series:
    """An equity curve that moves once after each trade day, by the given weekly returns."""
    value, values = 1.0, []
    for n, _ in enumerate(DAYS):
        if n % 5 == 1:
            value *= 1 + weekly[(n // 5) % len(weekly)]
        values.append(value)
    return pd.Series(values, index=DAYS)


LUCK = [0.0, 0.1, 0.2]  # what random books returned


def test_a_tie_is_a_stop() -> None:
    """Identical curves never go on."""
    same = curve(0.01, -0.01)
    assert rr.verdict(same, same, LUCK, 0.05)["go"] is False


def test_a_book_that_meets_all_three_goes_on() -> None:
    """Ahead of bull_bear without a deeper fall, ahead of two random books in three, labels pointing the right way."""
    book = curve(0.03, 0.015)  # +14%
    result = rr.verdict(book, curve(0.01, 0.0), LUCK, 0.01)
    assert result["go"] is True and result["luck_beaten"] == pytest.approx(2 / 3)


def test_a_deeper_fall_stops() -> None:
    """A larger return does not excuse a deeper drawdown."""
    result = rr.verdict(curve(0.20, -0.05, 0.20), curve(0.01, -0.01), LUCK, 0.05)
    assert result["beats_bull_bear"] and not result["drop_ok"] and not result["go"]


def test_a_book_that_luck_matches_stops() -> None:
    """Beating bull_bear is not enough when random picks do as well."""
    result = rr.verdict(curve(0.03, 0.015), curve(0.01, 0.0), [0.0, 0.2, 0.3], 0.05)
    assert result["beats_bull_bear"] and result["drop_ok"] and not result["go"]


@pytest.mark.parametrize("skill", [None, 0.0, -0.02])
def test_labels_that_do_not_rank_the_stocks_stop(skill: float | None) -> None:
    """The scores must go with higher returns over all the scored stocks."""
    assert rr.verdict(curve(0.03, 0.015), curve(0.01, 0.0), LUCK, skill)["go"] is False


def test_weekly_ranks_compare_scores_with_the_next_returns() -> None:
    """+1 when the higher score earns more every week; a week without a full horizon is left out."""
    names = ["A", "B", "C", "D", "E"]
    frames = {name: pd.DataFrame({"open": [100 * (1 + n / 1000) ** day for day in range(len(DAYS))]}, index=DAYS) for n, name in enumerate(names)}
    market = SimpleNamespace(sessions=DAYS, frames=frames, weeks={day: {} for day in WEEKS})
    assert rr.weekly_ranks(market, lambda week: names, lambda week, key: names.index(key), 20) == pytest.approx([1.0, 1.0])
    assert rr.weekly_ranks(market, lambda week: names, lambda week, key: -names.index(key), 20) == pytest.approx([-1.0, -1.0])
    assert rr.weekly_ranks(market, lambda week: names, lambda week, key: None, 20) == []


def test_average_curve() -> None:
    """The mean of the daily returns, compounded."""
    one = curve(0.03, -0.02)
    assert list(rr.average_curve([one])) == pytest.approx(list(one))
    assert list(rr.average_curve([curve(0.1), curve(-0.1)])) == pytest.approx([1.0] * len(DAYS))


# --- what the review found -----------------------------------------------------------------------


def test_rows_reach_thirty_stocks_that_can_enter() -> None:
    """A hot market does not leave the shortlist short."""
    rows = [(f"V{n:02d}", True) for n in range(70)] + [(f"K{n:02d}", False) for n in range(40)]
    kept = rr.kept_rows(rows)
    assert len(rr.shortlist(kept, set())) == 30
    assert len(kept) == 100
    calm = [(f"K{n:02d}", False) for n in range(90)]
    assert len(rr.kept_rows(calm)) == 60


def test_the_agents_read_the_release_as_plain_text() -> None:
    """Line breaks and odd spaces reach the model as characters it can copy."""
    fake = FakePanelAgents()
    agents.Panel(manager=fake, base_url="http://unused").rate("Sales decline by\xa010% in\nthe second\u200b quarter.", "2025-05-01")
    assert "Sales decline by 10% in\nthe second quarter." in fake.prompts["reader"]


def test_an_agent_that_errors_is_a_fault_to_retry() -> None:
    """A server that answers but cannot generate does not mark the release as read."""
    fake = FakePanelAgents(broken=("reader",))
    agents.server._server_up, up = (lambda _: True), agents.server._server_up
    try:
        line = agents.Panel(manager=fake, base_url="http://unused").rate("The full release.", "2025-05-01")
    finally:
        agents.server._server_up = up
    assert line["fault"] is True and "boom" in line["error"]
    silent = agents.Panel(manager=FakePanelAgents(silent=("reader",)), base_url="http://unused").rate("The full release.", "2025-05-01")
    assert silent["fault"] is False


def test_todo_tries_a_fault_again() -> None:
    """The last line of a release decides."""
    faulty = {"accession": "a", "prompt_version": "v1", "ok": False, "fault": True}
    assert rr.todo(["a"], [faulty], "v1") == ["a"]
    assert rr.todo(["a"], [faulty, {**faulty, "ok": True, "fault": False}], "v1") == []


def test_the_version_covers_what_the_model_sees() -> None:
    """A changed limit or tool description is a new version."""
    assert str(agents.MAX_RELEASE_CHARS) in agents.VERSIONED
    assert "An empty list lowers none." in agents.VERSIONED
    assert "<release>" in agents.VERSIONED


def test_data_and_report_live_beside_the_script() -> None:
    """They are committed on the script's own branch; only the runs and caches stay in the main checkout."""
    root = Path(__file__).resolve().parents[2]
    assert rr._data("weeks.json") == root / "docs/superpowers/replays/data/weeks.json"
    assert root / "docs/superpowers/replays/2026-12-26-release-rank.md" == rr.REPORT
