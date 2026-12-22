from __future__ import annotations

import pandas as pd
import pytest
from tests.fakes import FakeBroker, FakeClock, et

from trading_agent_framework.agents.tools.macro import FRED_SERIES, macro_tools
from trading_agent_framework.config.env import TradingMode
from trading_agent_framework.core.strategy import Strategy
from trading_agent_framework.utils.errors import ConfigurationError


class _FakeFred:
    def __init__(self, series: pd.Series, calls: list[dict[str, object]]) -> None:
        self._series = series
        self._calls = calls

    def get_series(
        self,
        series_id: str,
        observation_start: object = None,
        observation_end: object = None,
        realtime_start: object = None,
        realtime_end: object = None,
    ) -> object:
        self._calls.append(
            {
                "series_id": series_id,
                "observation_start": observation_start,
                "observation_end": observation_end,
                "realtime_start": realtime_start,
                "realtime_end": realtime_end,
            }
        )
        return self._series


def _strategy() -> Strategy:
    return Strategy(FakeBroker(FakeClock(et(2026, 9, 14, 10))))


def _tool(series: pd.Series, calls: list[dict[str, object]]):
    strategy = _strategy()
    tool = {t.__name__: t for t in macro_tools(strategy, fred_client_factory=lambda: _FakeFred(series, calls))}["get_fred_series"]
    return tool, strategy


def test_get_fred_series_returns_observations() -> None:
    series = pd.Series(
        [21000.0, 21050.0],
        index=pd.to_datetime(["2026-08-01", "2026-09-01"]),
    )
    calls: list[dict[str, object]] = []
    tool, _ = _tool(series, calls)

    result = tool("M2SL")

    assert result["series_id"] == "M2SL"
    assert result["observations"] == [
        {"date": "2026-08-01", "value": 21000.0},
        {"date": "2026-09-01", "value": 21050.0},
    ]


def test_get_fred_series_pins_realtime_and_observation_end_to_the_clock() -> None:
    calls: list[dict[str, object]] = []
    tool, strategy = _tool(pd.Series(dtype=float), calls)

    tool("FEDFUNDS", start_date="2020-01-01")

    [call] = calls
    cutoff = strategy.clock.now().date()
    assert call["observation_start"] == "2020-01-01"
    assert call["observation_end"] == cutoff
    assert call["realtime_end"] == cutoff


def test_get_fred_series_pins_realtime_start_to_the_cutoff_not_none() -> None:
    """Regression test for the FRED 400 bug: `fredapi.Fred.get_series` only declares
    `observation_start`/`observation_end`; `realtime_start`/`realtime_end` fall into its
    `**kwargs` and get URL-encoded with no `None` filtering, so `realtime_start=None`
    becomes a literal "&realtime_start=None" query param that FRED rejects. The tool must
    always pass a concrete date for `realtime_start`, never `None`.
    """
    calls: list[dict[str, object]] = []
    tool, strategy = _tool(pd.Series(dtype=float), calls)

    tool("FEDFUNDS")

    [call] = calls
    cutoff = strategy.clock.now().date()
    assert call["realtime_start"] == cutoff
    assert call["realtime_start"] is not None


def test_get_fred_series_clamps_limit_to_the_last_n_observations() -> None:
    series = pd.Series([float(i) for i in range(10)], index=pd.date_range("2026-01-01", periods=10, freq="D"))
    calls: list[dict[str, object]] = []
    tool, _ = _tool(series, calls)

    result = tool("CPIAUCSL", limit=3)

    assert len(result["observations"]) == 3
    assert result["observations"][-1]["value"] == 9.0


def test_macro_tools_raises_configuration_error_eagerly_without_fred_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression test: `macro_tools` must fail fast at wiring time (like `fundamentals_tools`
    does for SEC_EDGAR_USER_AGENT) rather than deferring a missing FRED_API_KEY to the first
    `get_fred_series(...)` call, where a raised `ConfigurationError` would otherwise crash
    `on_trading_iteration()` mid-run instead of surfacing at strategy setup.
    """
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    strategy = _strategy()

    with pytest.raises(ConfigurationError, match="FRED_API_KEY"):
        macro_tools(strategy)


def test_get_fred_series_returns_an_error_dict_on_failure() -> None:
    class _Boom:
        def get_series(
            self,
            series_id: str,
            observation_start: object = None,
            observation_end: object = None,
            realtime_start: object = None,
            realtime_end: object = None,
        ) -> object:
            raise RuntimeError("network down")

    strategy = _strategy()
    tool = {t.__name__: t for t in macro_tools(strategy, fred_client_factory=lambda: _Boom())}["get_fred_series"]

    result = tool("M2SL")

    assert "error" in result
    assert "M2SL" in result["error"]


class _PerSeriesFred:
    """Fake FRED client: `bad` ids raise, every other id returns `series`; records the calls."""

    def __init__(self, series: pd.Series, calls: list[dict[str, object]], bad: str = "") -> None:
        self._series = series
        self._calls = calls
        self._bad = bad

    def get_series(
        self,
        series_id: str,
        observation_start: object = None,
        observation_end: object = None,
        realtime_start: object = None,
        realtime_end: object = None,
    ) -> object:
        self._calls.append(
            {
                "series_id": series_id,
                "observation_start": observation_start,
                "observation_end": observation_end,
                "realtime_start": realtime_start,
                "realtime_end": realtime_end,
            }
        )
        if series_id == self._bad:
            raise RuntimeError("network down")
        return self._series


def _named(series: pd.Series, calls: list[dict[str, object]], bad: str = ""):
    tools = macro_tools(_strategy(), fred_client_factory=lambda: _PerSeriesFred(series, calls, bad))
    return {t.__name__: t for t in tools}


_LATEST = pd.Series([4.1, 4.2, float("nan")], index=pd.to_datetime(["2026-09-10", "2026-09-11", "2026-09-12"]))


def test_get_fred_latest_returns_the_last_non_nan_observation() -> None:
    calls: list[dict[str, object]] = []

    result = _named(_LATEST, calls)["get_fred_latest"]("DGS10")

    assert result == {"series_id": "DGS10", "as_of": "2026-09-14", "date": "2026-09-11", "value": 4.2}
    [call] = calls
    cutoff = pd.Timestamp("2026-09-14").date()
    assert call["realtime_start"] == call["realtime_end"] == call["observation_end"] == cutoff


def test_get_fred_latest_reports_an_empty_series() -> None:
    result = _named(pd.Series(dtype=float), [])["get_fred_latest"]("DGS10")

    assert result == {"series_id": "DGS10", "error": "no observation on or before 2026-09-14"}


def test_get_fred_latest_reports_a_fetch_failure() -> None:
    result = _named(_LATEST, [], bad="DGS10")["get_fred_latest"]("DGS10")

    assert result["series_id"] == "DGS10" and "Failed to fetch FRED series 'DGS10'" in result["error"]


def test_get_fred_snapshot_accepts_a_comma_string_with_blanks() -> None:
    result = _named(_LATEST, [])["get_fred_snapshot"]("DGS10, ,UNRATE ")

    assert result["as_of"] == "2026-09-14"
    assert [row["series_id"] for row in result["series"]] == ["DGS10", "UNRATE"]


def test_get_fred_snapshot_accepts_a_list_and_keeps_a_failed_row() -> None:
    result = _named(_LATEST, [], bad="BAD")["get_fred_snapshot"](["DGS10", "BAD"])

    assert [("error" in row) for row in result["series"]] == [False, True]


def test_get_fred_snapshot_refuses_more_than_ten_or_no_ids() -> None:
    snapshot = _named(_LATEST, [])["get_fred_snapshot"]

    assert "error" in snapshot([f"S{i}" for i in range(11)]) and "error" in snapshot(" , ")


def test_a_backtest_asks_only_for_what_fred_had_published_the_day_before() -> None:
    """Regression: a 09:30 decision was served that evening's VIX and credit spreads.

    FRED's vintage is a whole day, so "as known on the decision day" includes everything
    published after the decision. All three tools share the cutoff.
    """
    calls: list[dict[str, object]] = []
    strategy = Strategy(FakeBroker(FakeClock(et(2026, 9, 14, 9, 30))), mode=TradingMode.BACKTESTING)
    tools = {t.__name__: t for t in macro_tools(strategy, fred_client_factory=lambda: _FakeFred(_LATEST, calls))}

    results = [tools["get_fred_series"]("VIXCLS"), tools["get_fred_latest"]("VIXCLS"), tools["get_fred_snapshot"]("VIXCLS")]

    day_before = pd.Timestamp("2026-09-13").date()
    assert len(calls) == 3
    assert all(call[key] == day_before for call in calls for key in ("observation_end", "realtime_start", "realtime_end"))
    assert [result["as_of"] for result in results] == ["2026-09-13"] * 3


def test_the_agent_reads_the_fred_names_that_exist_in_the_tools_description() -> None:
    tools = _named(_LATEST, [])

    assert all(series in str(tools["get_fred_series"].__doc__) for series in FRED_SERIES)
    assert {"BAMLH0A0HYM2", "DTWEXBGS", "DFEDTARU", "MORTGAGE30US"} <= set(FRED_SERIES)
    assert not {"HYOAS", "DXY", "SP500", "T10Y", "MORTGAGE"} & set(FRED_SERIES)  # invented by the agents, or refused by FRED at a past date
    assert all(len(str(tool.__doc__).splitlines()) == 1 for tool in tools.values())


def test_a_failed_invented_name_is_answered_with_the_names_that_exist() -> None:
    for tool in ("get_fred_series", "get_fred_latest"):
        error = _named(_LATEST, [], bad="HYOAS")[tool]("HYOAS")["error"]
        assert "HYOAS" in error and "BAMLH0A0HYM2" in error


def test_a_network_error_on_a_known_name_does_not_suggest_other_names() -> None:
    assert "BAMLH0A0HYM2" not in _named(_LATEST, [], bad="DGS10")["get_fred_latest"]("DGS10")["error"]


def test_a_working_series_outside_the_list_is_still_served() -> None:
    assert _named(_LATEST, [])["get_fred_latest"]("IPMAN")["value"] == 4.2
