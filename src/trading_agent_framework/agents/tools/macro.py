"""Plain typed macro tool for a LangChain agent: FRED time series, gated on the strategy clock."""

from collections.abc import Callable
from datetime import date, timedelta
from typing import TYPE_CHECKING, Any, Protocol, cast

from trading_agent_framework.config.env import FredCredentials
from trading_agent_framework.utils.errors import MacroDataError

if TYPE_CHECKING:
    from trading_agent_framework.core.strategy import Strategy

MIN_LIMIT = 1
MAX_LIMIT = 250
MAX_SNAPSHOT_SERIES = 10

# The series the agents are told to use, each checked against the API: without a list they guess names that do not exist
# ("HYOAS"). Each is also served at a past date, as a backtest asks for it (SP500 is not). WTREGEN is left out: its unit changed.
FRED_SERIES = {
    "DFEDTARU": "Fed funds target, upper limit, % (daily: the policy rate today)",
    "FEDFUNDS": "Fed funds rate, monthly average, %",
    "DGS2": "2-year Treasury yield, %",
    "DGS10": "10-year Treasury yield, %",
    "DGS30": "30-year Treasury yield, %",
    "DFII10": "10-year real yield, %",
    "T10Y2Y": "10-year minus 2-year yield, points",
    "T10Y3M": "10-year minus 3-month yield, points",
    "CPIAUCSL": "CPI, index level",
    "CPILFESL": "core CPI, index level",
    "PCEPILFE": "core PCE prices, index level",
    "T10YIE": "10-year breakeven inflation, %",
    "T5YIE": "5-year breakeven inflation, %",
    "UNRATE": "unemployment rate, %",
    "PAYEMS": "nonfarm payrolls, thousands",
    "ICSA": "weekly jobless claims",
    "INDPRO": "industrial production, index level",
    "GDPC1": "real GDP, billions of dollars",
    "M2SL": "M2 money supply, billions of dollars",
    "WALCL": "Fed balance sheet, millions of dollars",
    "RRPONTSYD": "Fed overnight reverse repo, billions of dollars",
    "BAMLH0A0HYM2": "high-yield credit spread, %",
    "BAMLC0A0CM": "investment-grade credit spread, %",
    "NFCI": "Chicago Fed financial conditions, above 0 is tight",
    "DRTSCILM": "banks tightening business loans, net %",
    "DTWEXBGS": "broad dollar index",
    "VIXCLS": "VIX",
    "MORTGAGE30US": "30-year mortgage rate, %",
    "BAA10Y": "Baa corporate yield minus 10-year Treasury, points",
    "HOUST": "housing starts, thousands a year",
    "UMCSENT": "consumer sentiment, index level",
    "DCOILWTICO": "WTI oil, dollars a barrel",
}


class FredSeriesClient(Protocol):
    """Documented interface for what this module needs from a FRED client.

    Not a literal match to `fredapi.Fred.get_series`'s real signature (`get_series(self,
    series_id, observation_start=None, observation_end=None, **kwargs)`) -- the real method
    accepts `realtime_start`/`realtime_end` only via `**kwargs`, with no `None` filtering, so
    passing `None` for either gets URL-encoded literally and FRED rejects it. See
    `_fetch_series` below, which always pins both to a concrete date.
    """

    def get_series(
        self,
        series_id: str,
        observation_start: object = None,
        observation_end: object = None,
        realtime_start: object = None,
        realtime_end: object = None,
    ) -> Any:
        """Fetch one FRED series.

        Args:
            series_id: FRED series identifier.
            observation_start: First observation date.
            observation_end: Last observation date.
            realtime_start: Start of the real-time (vintage) period.
            realtime_end: End of the real-time (vintage) period.

        Returns:
            The series, as a pandas Series indexed by observation date.
        """
        ...


def _default_fred_client() -> FredSeriesClient:
    import fredapi  # deferred: a strategy that never wires in the macro tool doesn't pay for it

    return cast(FredSeriesClient, fredapi.Fred(api_key=FredCredentials.from_env().api_key))


def _fetch_series(client: FredSeriesClient, series_id: str, start_date: str | None, cutoff: date) -> Any:
    try:
        # Pin the vintage to a closed [cutoff, cutoff] interval. `fredapi.Fred.get_series`
        # takes `realtime_start`/`realtime_end` only via **kwargs with no None-filtering, so
        # passing `realtime_start=None` gets URL-encoded literally as "None" and FRED 400s.
        # Omitting it entirely isn't safe either: FRED then defaults realtime_start to today,
        # and rejects realtime_start > realtime_end -- which a backtest's past `cutoff` would
        # trigger. Pinning both to `cutoff` avoids both failure modes and returns the series
        # as it was known on that date (no future revisions leaking into a backtest).
        return client.get_series(
            series_id,
            observation_start=start_date,
            observation_end=cutoff,
            realtime_start=cutoff,
            realtime_end=cutoff,
        )
    except Exception as exc:
        hint = "" if series_id in FRED_SERIES else f" Use one of: {', '.join(FRED_SERIES)}."
        raise MacroDataError(f"Failed to fetch FRED series {series_id!r}: {exc}{hint}") from exc


def _cutoff(strategy: Strategy) -> date:
    """Last day whose FRED data the strategy may see: today, or the day before in a backtest.

    A FRED vintage covers a whole day, so today's already holds what was published after the
    decision (that evening's VIX close at 09:30). Live cannot see it; a backtest would.
    """
    today = strategy.clock.now().date()
    return today - timedelta(days=1) if strategy.is_backtesting else today


def macro_tools(
    strategy: Strategy,
    *,
    fred_client_factory: Callable[[], FredSeriesClient] | None = None,  # noqa: UP037
) -> list[Callable[..., dict[str, Any]]]:
    """FRED macro tool bound to `strategy`."""
    if fred_client_factory is None:
        # Fail fast at wiring time -- consistent with `fundamentals_tools`, which validates
        # its own credentials (SEC_EDGAR_USER_AGENT) at construction time rather than
        # deferring to the first tool call. A caller who supplies their own factory (e.g. a
        # test double) doesn't need FRED_API_KEY, so this check only applies to the default.
        FredCredentials.from_env()
        fred_client_factory = _default_fred_client

    def get_fred_series(series_id: str, start_date: str | None = None, limit: int = 60) -> dict[str, Any]:
        """Fetch a FRED macro time series up to the current date (the agent reads the description set below, with the series names)."""
        clamped_limit = min(max(int(limit), MIN_LIMIT), MAX_LIMIT)
        cutoff = _cutoff(strategy)
        try:
            series = _fetch_series(fred_client_factory(), series_id, start_date, cutoff)
        except MacroDataError as exc:
            return {"error": str(exc)}
        observations = [{"date": index.date().isoformat() if hasattr(index, "date") else str(index), "value": float(value)} for index, value in series.items()]
        return {
            "series_id": series_id,
            "as_of": cutoff.isoformat(),
            "observations": observations[-clamped_limit:],
        }

    def get_fred_latest(series_id: str) -> dict[str, Any]:
        """Get the latest FRED macro observation available as of the current date. Use the series names listed in get_fred_series."""
        cutoff = _cutoff(strategy)
        try:
            series = _fetch_series(fred_client_factory(), series_id, None, cutoff).dropna()
        except MacroDataError as exc:
            return {"series_id": series_id, "error": str(exc)}
        if series.empty:
            return {"series_id": series_id, "error": f"no observation on or before {cutoff.isoformat()}"}
        index, value = series.index[-1], series.iloc[-1]
        return {
            "series_id": series_id,
            "as_of": cutoff.isoformat(),
            "date": index.date().isoformat() if hasattr(index, "date") else str(index),
            "value": float(value),
        }

    def get_fred_snapshot(series_ids: list[str] | str) -> dict[str, Any]:
        """Get the latest values of several FRED series at once, e.g. FEDFUNDS,DGS10,CPIAUCSL,UNRATE (list or comma-separated string, at most 10). Use the series names listed in get_fred_series."""
        raw = series_ids.split(",") if isinstance(series_ids, str) else series_ids
        ids = [item.strip() for item in raw if item.strip()]
        if not ids or len(ids) > MAX_SNAPSHOT_SERIES:
            return {"error": f"give between 1 and {MAX_SNAPSHOT_SERIES} FRED series ids"}
        return {
            "as_of": _cutoff(strategy).isoformat(),
            "series": [get_fred_latest(series_id) for series_id in ids],
        }

    names = "; ".join(f"{series} ({meaning})" for series, meaning in FRED_SERIES.items())
    get_fred_series.__doc__ = f"Fetch a FRED macro time series up to the current date. Use only these series: {names}."
    return [get_fred_series, get_fred_latest, get_fred_snapshot]
