"""EarningsOpenStrategy: the opening move of stocks that just reported earnings, long and short, in code only (no LLM).

At 09:35 it keeps the stocks with a strong opening, asks the SEC which of them released their results since the last
close, and enters those at market, or at a limit for a short that Rule 201 forbids to sell at the bid. Everything else is
`OpeningStrategy`'s.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date, datetime
from decimal import Decimal
from typing import TYPE_CHECKING, Any

from trading_agent_framework.brokers.base import Broker
from trading_agent_framework.config.env import TradingMode
from trading_agent_framework.fundamentals.edgar_client import default_client
from trading_agent_framework.utils.errors import BrokerError, ConfigurationError, FundamentalsError, FundamentalsNotFoundError
from trading_agent_strategies.common.opening.bars import Candidate, Pick
from trading_agent_strategies.common.opening.live_data import Morning, alpaca_data_feed
from trading_agent_strategies.common.opening.strategy import OpeningStrategy
from trading_agent_strategies.common.universe_history import market_day
from trading_agent_strategies.earnings_open.earnings import reported
from trading_agent_strategies.earnings_open.parameters import EarningsOpenParameters
from trading_agent_strategies.earnings_open.signals import cent_above, is_blocked_short, make_pick, setups, side_of, sizes

if TYPE_CHECKING:
    from trading_agent_framework.fundamentals.edgar_client import SecEdgarClient

NEEDS_SIP = "with real money earnings_open needs ALPACA_DATA_FEED=sip: on iex it cannot check the spread"


class EarningsOpenStrategy(OpeningStrategy):
    """The rules of the design (docs/superpowers/specs/2027-01-01-earnings-open-design.md)."""

    backtesting_slippage = Decimal("0.0010")  # a market order at 09:35 pays a wider spread than the framework's default

    def __init__(self, broker: Broker, *, mode: TradingMode = TradingMode.PAPER, settings: EarningsOpenParameters | None = None, **kwargs: Any) -> None:
        """Create the strategy.

        Args:
            broker: Broker the strategy trades through; it must allow shorts.
            mode: Trading mode.
            settings: Strategy values; the design's when omitted.
            **kwargs: Passed on to `Strategy`.
        """
        self._params = settings or EarningsOpenParameters()
        super().__init__(broker, mode=mode, settings=self._params, **kwargs)
        self._sec: SecEdgarClient | None = None  # set at the start of the run
        self._tickers_read_on: date | None = None  # the last day the SEC's list of tickers was asked for
        self._warned_on: date | None = None  # the last day the limits of the IEX feed were told

    def initialize(self) -> None:
        """Start as every opening strategy; a backtest also gets its SEC client here."""
        if self.is_backtesting:
            self._sec = default_client(self.project_root)  # its default timeout: one slow answer would end the run
        super().initialize()

    def _start_paper_or_live(self) -> None:
        """Create the SEC client, then start; here, so that a failure names the trades still open.

        Raises:
            ConfigurationError: Real money on the IEX feed, and no trade or order of an earlier process to close.
        """
        if self._real_money_on_iex() and not (self._state.trades or self._state.sent):
            raise ConfigurationError(NEEDS_SIP)
        self._sec = default_client(self.project_root, timeout=self._params.sec_timeout_seconds)
        super()._start_paper_or_live()

    def _prepare(self) -> Morning:
        """Paper and live: also read the SEC's list of tickers again, once a day: an old one can give a ticker its former company."""
        now = self.clock.now()
        if self._tickers_read_on != market_day(now):
            self._tickers_read_on = market_day(now)  # first, so that a failure never costs the day more than one try
            self._refresh_tickers(now)
        return super()._prepare()

    def _refresh_tickers(self, now: datetime) -> None:
        """Renew the copy that `ticker_to_cik` reads; the client keeps the old one, with a warning, when the SEC does not answer."""
        assert self._sec is not None
        try:
            if not self._sec.tickers_by_cik(as_of=now, max_age_days=0):  # 0: yesterday's copy can be a few seconds less than a day old
                self.log_error("the SEC's list of tickers is empty: no stock has a known company, so nothing can be traded")
        except FundamentalsError as exc:
            self.log_error(f"the SEC's list of tickers could not be read, and there is no old copy; to be asked for again when stocks are chosen: {exc}")

    def choose(self, candidates: Mapping[str, Candidate], previous_day: date) -> list[Pick]:
        """The trades of these candidates, highest relative volume first, each logged; none with real money on the IEX feed.

        Raises:
            FundamentalsError: The SEC answered for no stock; in a backtest, it did not answer for one of them.
        """
        if self._real_money_on_iex():  # started only to close the trades of an earlier process
            self.log_error(f"no entry today: {NEEDS_SIP}")
            return []
        on_iex = self._on_iex()
        if on_iex:
            self._warn_about_iex()
        found = setups(candidates, self._params, check_cost=not on_iex)
        released = self._released(list(found), previous_day)
        chosen = {symbol: c for symbol, c in found.items() if symbol in released}
        blocked = {symbol: c for symbol, c in chosen.items() if is_blocked_short(c, self._params)}
        limits = self._limits(blocked)
        chosen = {symbol: c for symbol, c in chosen.items() if symbol not in blocked or symbol in limits}
        portfolio = self.get_portfolio_value()
        shares = sizes(chosen, self._params)
        # A stock too expensive for one share takes no money, so the others are sized without it.
        affordable = {symbol: c for symbol, c in chosen.items() if make_pick(symbol, c, shares[symbol], portfolio, limits.get(symbol), self._params) is not None}
        shares |= sizes(affordable, self._params)
        picks = []
        for symbol, share in shares.items():
            pick = make_pick(symbol, chosen[symbol], share, portfolio, limits.get(symbol), self._params)
            self._log_chosen(symbol, chosen[symbol], share, pick, at_limit=symbol in limits)
            if pick is not None:
                picks.append(pick)
        return picks

    def _log_chosen(self, symbol: str, c: Candidate, share: Decimal, pick: Pick | None, *, at_limit: bool) -> None:
        """One line per chosen trade, always in this format, so that a run can be compared with the study's trades."""
        entry, quantity = "limit" if at_limit else "market", pick.quantity if pick is not None else 0
        self.log_info(f"chosen {market_day(self.clock.now())} {symbol}: {side_of(c)}, {entry}, relative volume {c.relative_volume:.2f}, share {share:.6f}, quantity {quantity}")

    # --- earnings ------------------------------------------------------------------------

    def _released(self, symbols: Sequence[str], previous_day: date) -> set[str]:
        """Those of these stocks that released their results since the last close."""
        assert self._sec is not None
        companies = self._companies(symbols)
        released, errors = reported(self._sec, companies, previous_day=previous_day, now=self.clock.now())
        if errors and self.is_backtesting:
            raise FundamentalsError(f"the SEC could not be read: {errors}")
        for symbol, error in errors.items():
            self.log_error(f"{symbol}: the SEC could not be read, so nobody knows whether it reported: {error}")
        if errors and len(errors) == len(companies):
            raise FundamentalsError(f"the SEC could be read for none of {len(companies)} stocks")
        return released

    def _companies(self, symbols: Sequence[str]) -> dict[str, str]:
        """The SEC company (CIK) of each stock; one without is logged and left out."""
        companies = {}
        for symbol in symbols:
            cik = self.broker.company_id(symbol) or self._company_today(symbol)
            if cik is None:
                self.log_info(f"{symbol}: no known SEC company, not traded")
            else:
                companies[symbol] = cik
        return companies

    def _company_today(self, symbol: str) -> str | None:
        """The company in the SEC's list of today, None when unknown, and in a backtest: that list is not the one of the day."""
        assert self._sec is not None
        if self.is_backtesting:
            return None
        try:
            return self._sec.ticker_to_cik(symbol)
        except FundamentalsNotFoundError:
            return None

    # --- shorts that Rule 201 blocks at the bid --------------------------------------------

    def _limits(self, blocked: Mapping[str, Candidate]) -> dict[str, Decimal]:
        """The limit of each blocked short, one cent above its bid (a backtest: the opening bar's close); one without a usable bid is absent."""
        if not blocked:
            return {}
        if self.is_backtesting:
            return {symbol: cent_above(Decimal(str(c.close))) for symbol, c in blocked.items()}
        names = ", ".join(blocked)
        if self._on_iex():
            self.log_info(f"no national bid on IEX, blocked shorts not traded: {names}")
            return {}
        assert self._live is not None
        try:
            bids = self._live.bids(list(blocked))
        except BrokerError as exc:
            self.log_error(f"the bids could not be read, blocked shorts not traded: {names}: {exc}")
            return {}
        limits = {}
        for symbol, c in blocked.items():
            bid, close = bids.get(symbol), Decimal(str(c.close))
            if bid is None or abs(bid - close) > close * Decimal(str(self._params.max_bid_distance)):
                self.log_info(f"{symbol}: blocked short without a usable bid, not traded: bid {bid}, opening bar's close {close}")
            else:
                limits[symbol] = cent_above(bid)
        return limits

    def _on_iex(self) -> bool:
        """Whether the opening bars and bids come from IEX, one small exchange."""
        return self._live is not None and self._live.feed == "iex"

    def _real_money_on_iex(self) -> bool:
        """Whether this run must not enter anything."""
        return self.trading_mode is TradingMode.LIVE and alpaca_data_feed() == "iex"

    def _warn_about_iex(self) -> None:
        """Say once a day what the IEX feed changes."""
        today = market_day(self.clock.now())
        if self._warned_on != today:
            self._warned_on = today
            self.log_warning("on the IEX feed the spread is not checked, as it needs the volume of the whole market, and blocked shorts are skipped, as they need the national bid")
