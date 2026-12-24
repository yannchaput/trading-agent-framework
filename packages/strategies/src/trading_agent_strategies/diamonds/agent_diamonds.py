"""DiamondsStrategy: a researcher looks for fallen US stocks that are turning around, a trader buys them; code enforces the rules.

Adapted from LumiBot's "Diamonds in the Rough" (see `prompts.py`). Each session runs the steps of `on_trading_iteration`.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, fields, replace
from datetime import date, timedelta
from decimal import Decimal
from itertools import batched
from typing import TYPE_CHECKING, Any

from trading_agent_framework.agents.tools import fundamentals_tools, news_tools, only
from trading_agent_framework.backtesting.time_window import PredefinedWindow, backtest_window
from trading_agent_framework.entities.enums import OrderSide, PositionSide
from trading_agent_framework.entities.position import Position
from trading_agent_framework.fundamentals.edgar_client import default_client
from trading_agent_framework.memory.tools import memory_tools
from trading_agent_framework.utils.errors import AgentError, AgentLoopError, FatalStrategyError, FundamentalsError, FundamentalsNotFoundError
from trading_agent_strategies.common.all_stocks.build import LIVE_FILE, all_stocks_parameters, ensure_all_stocks
from trading_agent_strategies.common.batch_us_stock_universe import default_output_dir
from trading_agent_strategies.common.news import require_news_provider
from trading_agent_strategies.common.order_logging import OrderLoggingStrategy
from trading_agent_strategies.common.rebalancer import in_flight_quantities
from trading_agent_strategies.common.run_log import RunLog
from trading_agent_strategies.common.sector_provider import SectorProvider
from trading_agent_strategies.common.sessions import completed_bars, parse_rebalance_time
from trading_agent_strategies.common.universe_history import market_day
from trading_agent_strategies.diamonds.companies import Companies, ListedCompanies, PastCompanies, Sectors
from trading_agent_strategies.diamonds.desk import OrderDesk
from trading_agent_strategies.diamonds.handoff import SUBMIT_RESEARCH, Research, ResearchRecorder, research_tool
from trading_agent_strategies.diamonds.milestones import Holding, book_store, in_cooldown, overdue, sessions_between
from trading_agent_strategies.diamonds.parameters import DiamondsParams
from trading_agent_strategies.diamonds.pool import YEAR, PoolRow, pool_row
from trading_agent_strategies.diamonds.prompts import RESEARCH_TASK, TRADER_TASK, researcher_prompt, trader_prompt
from trading_agent_strategies.diamonds.sheet import SheetLine, build_sheet
from trading_agent_strategies.diamonds.tools import Sources, diamond_tools, recent_forms, results_day, tracked

if TYPE_CHECKING:
    from trading_agent_framework.backtesting.runner import BacktestResult
    from trading_agent_framework.entities.order import Order

RESEARCHER, TRADER = "researcher", "trader"
_TRADER_MEMORY = {"search_memory", "open_thesis", "update_thesis", "close_thesis", "remember_decision"}
_MAX_OUTPUT_TOKENS = 36_864  # per model call, reasoning included: a turn that thinks without end is cut
_MAX_STEPS = 250  # about 80 tool calls: a model repeating itself is stopped
_BARS_PER_REQUEST = 200
_LEAST_SHARES = Decimal("0.000001")
_FILL_SESSIONS = 3  # a purchase that is not in the account by then was refused; a real holding cannot disappear that fast
_MAX_BROKEN = 3  # sessions in a row without research or news before a backtest stops
_UNKNOWN_MILESTONE = "unknown: this holding was found in the account without a record of why it was bought"


@dataclass(frozen=True, slots=True)
class _Held:
    """A position with its value."""

    quantity: Decimal
    price: Decimal
    cost: Decimal | None


class DiamondsStrategy(OrderLoggingStrategy):
    """Once a session: sell what broke the deadline rule, research, check, trade, and keep the theses in step with the book."""

    sleeptime = "1D"

    parameters = {
        "backtesting_start": backtest_window(PredefinedWindow.BI_YEAR_LATEST)[0],
        "backtesting_end": backtest_window(PredefinedWindow.BI_YEAR_LATEST)[1],
        "benchmark_symbol": "SPY",
        "budget": 10000,
        **asdict(DiamondsParams()),
    }

    _companies: Companies | None = None  # set by run_backtesting; paper and live read their list in initialize

    _yahoo_sector: Callable[[str], str] | None = None  # injected in tests; yfinance otherwise

    # --- lifecycle ----------------------------------------------------------------------------------

    def initialize(self) -> None:
        """Create the two agents, the order desk and the state (once per run)."""
        self.iteration_start_time = parse_rebalance_time("11:00")
        require_news_provider(self.broker, "the researcher needs")
        self._params = params = DiamondsParams(**{field.name: self.parameters[field.name] for field in fields(DiamondsParams)})
        self._edgar = default_client(self.project_root)
        self._store = book_store(self.state_file("diamonds"), log=self._log, fresh=self.is_backtesting)
        self._state = self._store.load()
        if self._companies is None:
            self._companies = ListedCompanies(default_output_dir() / LIVE_FILE, self._edgar, max_age_days=params.max_list_age_days, warn=self._warn)
        self._sectors = Sectors(self._edgar, self._yahoo_sector or SectorProvider(self.project_root / "cache" / "yahoo_sectors.json").get_sector)
        self._pool: list[PoolRow] = []
        self._sources, self._recorder, self._desk = Sources(), ResearchRecorder(params), OrderDesk(self)
        self._decisions = RunLog(lambda: self.run_file("decisions.jsonl"), what="decision log")
        self._broken = 0  # sessions in a row without research or news
        self._session: dict[str, Any] = {}  # what `decisions.jsonl` gets for this session
        self._last_sale: dict[str, Decimal] = {}  # price of the last sale filled per stock, for the thesis of a delisted one
        shared = [*fundamentals_tools(self, client=self._edgar, cik_of=self._cik_of), *news_tools(self)]
        own = diamond_tools(self, pool=lambda: self._pool, cik_of=self._cik_of, sector_of=self._sector_of, sources=self._sources, edgar=self._edgar, params=params)
        self.agents.create(
            name=RESEARCHER,
            system_prompt=researcher_prompt(params),
            tools=[*own, *tracked(shared, self._sources), *only(memory_tools(self.memory), {"search_memory"}), research_tool(self._recorder)],
            final_tools=[SUBMIT_RESEARCH],
            compact_history=True,
            max_output_tokens=_MAX_OUTPUT_TOKENS,
        )
        self.agents.create(
            name=TRADER,
            system_prompt=trader_prompt(params),
            tools=[*self._desk.tools(), *only(memory_tools(self.memory), _TRADER_MEMORY)],
            max_output_tokens=_MAX_OUTPUT_TOKENS,
        )

    def on_trading_iteration(self) -> None:
        """One session. A failure of the researcher leaves here: nothing more is traded and the next session starts again."""
        if self.is_backtesting and self._broken >= _MAX_BROKEN:
            raise FatalStrategyError(f"{self._broken} sessions in a row without research or news, stopping the backtest (the log has the errors)")
        self._broken += 1  # until this session proves healthy, whatever breaks it
        today = self._today()
        self._session = {"date": today, "ended": [], "healthy": False}
        try:
            held = self._held()
            self._match_book(held, today)
            self._sell_required(held, today)
            self._pool = self._find_pool(today)
            self._session["pool"] = len(self._pool)
            research = self._research(held, today)
            if research is None:
                self.log_warning("no valid research today: nothing else is bought or sold")
                return
            if self._sources.news_down:
                self.log_error("every news search failed today")
            else:
                self._broken, self._session["healthy"] = 0, True
            self._session |= {"reviews": list(research.reviews.values()), "picks": self._new_picks(research)}
            self._trade(research, held, today)
        finally:
            self._decisions.append(self._session)

    def on_filled_order(self, position: Position | None, order: Order, price: Decimal, quantity: Decimal, multiplier: int) -> None:
        """Log the fill, and keep the price of a sale."""
        super().on_filled_order(position, order, price, quantity, multiplier)
        if order.side is OrderSide.SELL:
            self._last_sale[order.asset.symbol] = price

    # --- the steps ----------------------------------------------------------------------------------

    def _match_book(self, held: Mapping[str, _Held], today: date) -> None:
        """Close the record of a holding that is gone, and open one for a position without a record."""
        for symbol in self._state.holdings.keys() - held.keys():
            holding = self._state.holdings[symbol]
            if sessions_between(holding.bought_on, today) <= _FILL_SESSIONS:
                self._forget(symbol, "The purchase was refused or never filled: nothing was bought.", how="never bought")
            else:
                price = f" for ${self._last_sale[symbol]:.2f} a share" if symbol in self._last_sale else ""
                self._forget(symbol, f"The position was closed{price} without an order of ours: the stock stopped trading (merger, bankruptcy or delisting).", how="delisted", sold=today)
        for symbol in held.keys() - self._state.holdings.keys():
            if in_cooldown(self._state, symbol, today, self._params):
                continue  # its sale did not fill: `_sell_required` sends it again
            self.log_warning(f"{symbol} is held without a record: it gets the usual days of grace")
            self._state.holdings[symbol] = Holding(symbol, today, _UNKNOWN_MILESTONE, today, today - timedelta(days=1), "none", "none recorded")
        self._store.save(self._state)

    def _sell_required(self, held: dict[str, _Held], today: date) -> None:
        """Sell the holdings whose milestone passed without a verdict, and again those whose sale did not fill. Both leave `held`."""
        overdue_ones = [symbol for symbol, holding in self._state.holdings.items() if self._overdue(holding, today)]
        unsold = [symbol for symbol in held if symbol not in self._state.holdings]
        self._desk.set_sheet(SheetLine(symbol, "sell", held[symbol].quantity, held[symbol].price, 0.0) for symbol in overdue_ones + unsold)
        self._desk.place_required()
        for symbol in unsold:
            self.log_warning(f"{symbol}: its sale did not fill, sent again")
            del held[symbol]  # when the order failed too, the next session tries once more
        for symbol in overdue_ones:
            if symbol not in self._desk.sent:
                continue
            text = f"Sold by the deadline rule: no verdict on its milestone ({self._state.holdings[symbol].milestone}), due {self._state.holdings[symbol].due}."
            self.log_info(f"{symbol}: {text}")
            self.memory.remember_decision(text, symbol=symbol, action="sell")
            self._forget(symbol, text, how="forced", sold=today)
            del held[symbol]
        self._store.save(self._state)

    def _overdue(self, holding: Holding, today: date) -> bool:
        """The deadline rule. The SEC is asked only about a holding past its days of grace; when it cannot answer, the holding stays."""
        if sessions_between(holding.due, today) <= self._params.grace_sessions:
            return False
        if holding.milestone == _UNKNOWN_MILESTONE:
            return True  # there are no results to wait for
        try:
            results = results_day(self._edgar, self._cik_of(holding.symbol), holding.set_on, self.clock.now())
        except FundamentalsNotFoundError:
            results = None  # a company the SEC does not know publishes nothing there
        except FundamentalsError as exc:
            self.log_warning(f"{holding.symbol}: cannot tell whether its results are published, not sold today: {exc}")
            return False
        return overdue(holding, today, self._params, results)

    def _find_pool(self, today: date) -> list[PoolRow]:
        """Today's fallen stocks that are rising again, with their company and recent SEC forms."""
        now, companies = self.clock.now(), self._known_companies()
        rows: list[tuple[date, PoolRow]] = []
        newest = date.min
        for symbols in batched(companies.symbols(today), _BARS_PER_REQUEST, strict=False):
            for asset, bars in self.get_historical_prices_for_assets(symbols, YEAR + 1).items():
                frame = completed_bars(bars.df, today)
                if frame.empty:
                    continue
                last = market_day(frame.index[-1])
                newest = max(newest, last)
                if (row := pool_row(asset.symbol, frame, self._params)) is not None:
                    rows.append((last, row))
        forms = recent_forms(self._edgar, today, self._params.filing_sessions, self._warn) if rows else {}
        named: list[PoolRow] = []
        for last, row in rows:
            if last < newest:
                continue  # halted, or no longer trades
            cik = companies.cik(row.symbol, now)
            company = companies.name(row.symbol, now) or row.symbol
            named.append(replace(row, company=company, forms=forms.get(cik or "", ())))
        self.log_info(f"{len(named)} stocks fell at least {self._params.min_fall:.0%} and are rising again")
        return named

    def _research(self, held: Mapping[str, _Held], today: date) -> Research | None:
        """Run the researcher, once more with the submit tool forced when it gave no valid answer; None without one."""
        state = self._state
        self._sources.clear()
        self._recorder.arm(state=state, pool={row.symbol for row in self._pool}, sources=self._sources.seen, today=today)
        context = {
            "date": today.isoformat(),
            "holdings": [self._holding_context(holding, held[symbol], today) for symbol, holding in state.holdings.items()],
            "recently_sold": [symbol for symbol in state.sold_on if in_cooldown(state, symbol, today, self._params)],
        }
        run_id = uuid.uuid4().hex
        output = ""
        try:
            output = self.agents[RESEARCHER].run(RESEARCH_TASK, context=context, run_id=run_id, max_steps=_MAX_STEPS).output
        except AgentLoopError as exc:
            self.log_error(f"[{RESEARCHER}] stopped as a loop: {exc}")
        if not self._recorder.submitted:
            problem = self._recorder.last_error or f"{SUBMIT_RESEARCH} was never called"
            self.log_warning(f"[{RESEARCHER}] no valid answer ({problem}): asking once more")
            retry = f"{RESEARCH_TASK}\n\nYour research was not recorded: {problem}. Call {SUBMIT_RESEARCH} now. Your notes were:\n{output}"
            self.agents[RESEARCHER].run(retry, context=context, run_id=run_id, force_tool=SUBMIT_RESEARCH, max_steps=_MAX_STEPS)
        research = self._recorder.submission
        if research is not None:
            self.log_info(f"[{RESEARCHER}] holdings: {list(research.holdings)}; reviews: {research.reviews}; picks: {research.picks}")
        return research

    def _trade(self, research: Research, held: Mapping[str, _Held], today: date) -> None:
        """Have the trader work through the order sheet, then finish by code what it must not leave out."""
        prices = {symbol: item.price for symbol, item in held.items()}
        prices |= {asset.symbol: price for asset, price in self.get_last_prices(research.picks).items() if price is not None}
        lines = build_sheet(research.holdings, {symbol: item.quantity for symbol, item in held.items()}, prices, self.portfolio_value, self.spendable_cash(), self._params)
        self._desk.set_sheet(lines)
        for line in lines:
            self.log_info(f"order sheet: {line.action} {line.shares:f} {line.symbol} (now {line.current_weight:.1%})")
        changed = [symbol for symbol, holding in research.holdings.items() if symbol in held and holding != self._state.holdings[symbol]]
        if changed or any(line.action != "leave alone" for line in lines):
            self._run_trader(TRADER_TASK, self._trader_context(research, lines, changed, today))
        self._desk.place_required()
        self._session["sheet"] = [{"symbol": line.symbol, "action": line.action, "shares": float(line.shares), "sent": float(self._desk.sent.get(line.symbol, 0))} for line in lines]
        self._record(research, held, today)

    def _record(self, research: Research, held: Mapping[str, _Held], today: date) -> None:
        """Bring the state and the theses in line with the orders that were placed."""
        placed = self._desk.sent
        sold = [symbol for symbol in held if symbol not in research.holdings and symbol in placed]
        bought = [symbol for symbol in research.picks if symbol in placed]
        self._state.holdings |= {symbol: holding for symbol, holding in research.holdings.items() if symbol in held or symbol in bought}
        self._store.save(self._state)  # before the agent is asked again: the orders exist whatever happens next
        to_close = [symbol for symbol in sold if self._open_thesis(symbol)]
        to_open = [symbol for symbol in self._state.holdings if symbol not in sold and not self._open_thesis(symbol)]
        if to_close or to_open:
            self.log_warning(f"[{TRADER}] theses to open: {to_open}, to close: {to_close}: asking once more")
            context = {"open_a_thesis_for": [self._thesis_text(research, symbol) for symbol in to_open], "close_the_thesis_of": [self._closing(research, symbol) for symbol in to_close]}
            task = "The orders are placed. Record the missing theses: open_thesis for each stock bought, close_thesis for each stock sold. Place no order."
            self._run_trader(task, context, force_tool="open_thesis" if to_open else "close_thesis")
        for symbol in sold:
            self._forget(symbol, f"Sold: {research.reviews[symbol]['reason']}", how=str(research.reviews[symbol]["state"]), sold=today)
        for symbol, holding in list(self._state.holdings.items()):
            thesis = self._open_thesis(symbol)
            if thesis is None:
                self.log_warning(f"{symbol}: thesis opened by code")
                thesis = self.memory.open_thesis(self._thesis_text(research, symbol), symbol=symbol)["id"]
            self._state.holdings[symbol] = replace(holding, thesis_id=thesis)
        for symbol in research.picks.keys() - self._state.holdings.keys():
            if thesis := self._open_thesis(symbol):
                self.memory.close_thesis(thesis, "Not bought: no order was placed.")
        self._store.save(self._state)

    # --- helpers -----------------------------------------------------------------------------------

    def _today(self) -> date:
        return market_day(self.clock.now())

    def _warn(self, message: str) -> None:
        self.log_warning(message)

    def _known_companies(self) -> Companies:
        assert self._companies is not None  # set by initialize
        return self._companies

    def _sector_of(self, symbol: str) -> str:
        companies, now = self._known_companies(), self.clock.now()
        return self._sectors.get(symbol, companies.cik(symbol, now), listed=companies.still_listed(symbol, now), at=now)

    def _cik_of(self, symbol: str) -> str:
        cik = self._known_companies().cik(symbol.strip().upper(), self.clock.now())
        if cik is None:
            raise FundamentalsNotFoundError(f"no SEC company known for {symbol}")
        return cik

    def _held(self) -> dict[str, _Held]:
        """The long positions with their last price, as if every open order had filled: a backtest books a day's orders at the next close."""
        positions = {position.asset.symbol: position for position in self.get_positions() if position.side is PositionSide.LONG}
        buys, sells = in_flight_quantities(self.broker.tracker.get_active_orders())
        prices = {asset.symbol: price for asset, price in self.get_last_prices([*positions.keys() | buys.keys()]).items()}
        held: dict[str, _Held] = {}
        for symbol in sorted(positions.keys() | buys.keys()):
            position = positions.get(symbol)
            quantity = (position.quantity if position else Decimal(0)) + Decimal(str(buys.get(symbol, 0.0))) - Decimal(str(sells.get(symbol, 0.0)))
            if quantity >= _LEAST_SHARES:
                held[symbol] = _Held(quantity, prices.get(symbol) or Decimal(0), position.avg_fill_price if position else None)
        return held

    def _run_trader(self, task: str, context: Mapping[str, Any], *, force_tool: str | None = None) -> None:
        """Run the trader. Its failure does not stop the session: code finishes what must be done."""
        try:
            result = self.agents[TRADER].run(task, context=context, force_tool=force_tool, max_steps=_MAX_STEPS)
            self.log_info(f"[{TRADER}] {result.output}")
        except AgentError as exc:
            self.log_error(f"[{TRADER}] failed, code finishes the session: {exc}")

    def _open_thesis(self, symbol: str) -> str | None:
        """Id of the stock's open thesis."""
        found = self.memory.search(symbol, kind="thesis", symbol=symbol, status="open", limit=1)["results"]
        return found[0]["id"] if found else None

    def _forget(self, symbol: str, text: str, *, how: str, sold: date | None = None) -> None:
        """Drop a holding from the state and close its thesis; `how` goes to the log, `sold` starts the wait before it can be bought again."""
        self._session["ended"].append({"symbol": symbol, "how": how})
        self._state.holdings.pop(symbol, None)
        if sold is not None:
            self._state.sold_on[symbol] = sold
        if thesis := self._open_thesis(symbol):
            self.memory.close_thesis(thesis, text)

    def _holding_context(self, holding: Holding, held: _Held, today: date) -> dict[str, Any]:
        """What the researcher reads about a holding: every figure is computed here."""
        thesis = self.memory.get(holding.thesis_id) if holding.thesis_id else None
        return {
            "symbol": holding.symbol,
            "sector": self._sector_of(holding.symbol),
            "sessions_held": sessions_between(holding.bought_on, today),
            "gain_pct": round(float(held.price / held.cost - 1) * 100, 1) if held.cost and held.price else None,
            "weight": round(float(held.quantity * held.price / self.portfolio_value), 3),
            "milestone": holding.milestone,
            "milestone_due": holding.due.isoformat(),
            "sessions_until_due": sessions_between(today, holding.due),
            "milestone_set_on": holding.set_on.isoformat(),
            "milestone_already_moved": holding.extended,
            "exit_trigger": holding.exit_trigger,
            "thesis_id": holding.thesis_id,
            "thesis": thesis["text"] if thesis else None,
        }

    def _trader_context(self, research: Research, lines: list[SheetLine], changed: list[str], today: date) -> dict[str, Any]:
        """The order sheet, the research behind it and the theses to keep up to date."""
        theses = {symbol: holding.thesis_id for symbol, holding in self._state.holdings.items()}
        return {
            "date": today.isoformat(),
            "order_sheet": [
                {
                    "symbol": line.symbol,
                    "action": line.action,
                    "shares": float(line.shares),
                    "current_weight": round(line.current_weight, 3),
                    "reason": research.reviews.get(line.symbol, {}).get("reason"),
                    "thesis_id": theses.get(line.symbol),
                }
                for line in lines
            ],
            "new_picks": self._new_picks(research),
            "changed_milestones": [
                {"symbol": symbol, "thesis_id": theses[symbol], "milestone": research.holdings[symbol].milestone, "due": research.holdings[symbol].due.isoformat()} for symbol in changed
            ],
        }

    def _new_picks(self, research: Research) -> list[dict[str, Any]]:
        return [{**pick, "sector": self._sector_of(symbol)} for symbol, pick in research.picks.items()]

    def _closing(self, research: Research, symbol: str) -> dict[str, Any]:
        return {"symbol": symbol, "thesis_id": self._open_thesis(symbol), "reason": research.reviews[symbol]["reason"]}

    def _thesis_text(self, research: Research, symbol: str) -> str:
        """A thesis in the researcher's own words."""
        holding, pick = self._state.holdings[symbol], research.picks.get(symbol, {})
        story = f"Why it fell: {pick['why_fell']} Catalyst: {pick['catalyst']} " if pick else ""
        return f"{symbol}. {story}Milestone: {holding.milestone}, due {holding.due}. Source: {holding.source}. Exit trigger: {holding.exit_trigger}."

    # --- backtest ----------------------------------------------------------------------------------

    def run_backtesting(self, **overrides: Any) -> BacktestResult:
        """Backtest on the point-in-time universe of all stocks, dead companies included.

        The universe is ensured over the window first, so a failure (`UniverseHistoryError`) stops the run before it starts.
        """
        from trading_agent_framework.backtesting.news import CutoffNewsProvider, GdeltNewsProvider
        from trading_agent_framework.brokers.alpaca.news import lazy_news_provider
        from trading_agent_framework.config import AlpacaCredentials
        from trading_agent_strategies.common.all_stocks.data import AllStocksBacktestData

        start, end = self.resolved_window(overrides.get("start"), overrides.get("end"))
        stocks = ensure_all_stocks(market_day(start), market_day(end))
        self.parameters["universe"] = all_stocks_parameters(stocks)
        data = AllStocksBacktestData(start, end, stocks=stocks)
        self._companies = companies = PastCompanies(stocks.history, data, default_client(self.project_root), market_day(start), market_day(end))
        defaults: dict[str, Any] = {
            "data_source": data,
            "news_source": CutoffNewsProvider(GdeltNewsProvider(company_name=companies.name), lazy_news_provider(AlpacaCredentials.for_news)),
        }
        return super().run_backtesting(**{**defaults, **overrides})
