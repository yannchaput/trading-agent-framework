"""RayDalioStrategy: three macro analysts and a disagreement agent choose a basket of macro ETFs every session; once a week code trades the average of the last ones.

Adapted from LumiBot's idea-meritocracy example (see `prompts.py`). The flow is the LangGraph graph of
`_build_graph`, built once in `initialize`; agents are created once there and the nodes only run them.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date
from typing import TYPE_CHECKING, Any, TypedDict, cast

from trading_agent_framework.agents.tools.fundamentals import fundamentals_tools
from trading_agent_framework.agents.tools.indicators import indicator_tools
from trading_agent_framework.agents.tools.macro import macro_tools
from trading_agent_framework.agents.tools.market_data import market_data_tools
from trading_agent_framework.agents.tools.news import news_tools
from trading_agent_framework.backtesting.time_window import PredefinedWindow, backtest_window
from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.utils.clock import MARKET_TZ
from trading_agent_framework.utils.helpers import BUY_BUFFER
from trading_agent_strategies.common.daily_bars import GateBars
from trading_agent_strategies.common.news import require_news_provider
from trading_agent_strategies.common.order_logging import OrderLoggingStrategy
from trading_agent_strategies.common.portfolio import target_portfolio
from trading_agent_strategies.common.rebalancer import Rebalancer
from trading_agent_strategies.common.sessions import parse_rebalance_time
from trading_agent_strategies.ray_dalio.basket import MIN_STOCK_WEIGHT, average_basket, basket_tool, trade_due
from trading_agent_strategies.ray_dalio.prompts import ANALYSTS, CONTEXT, DISAGREEMENT, SYSTEM_PROMPTS, TASK_PROMPTS, UNIVERSE
from trading_agent_strategies.ray_dalio.store import basket_store
from trading_agent_strategies.ray_dalio.trends import NO_HISTORY, trend_label

if TYPE_CHECKING:
    from trading_agent_framework.backtesting.runner import BacktestResult

REBALANCE = "rebalance"  # the plain-code node that trades the basket
_DEBATE = tuple(ANALYSTS.values())  # the state slots the analysts write


@dataclass(frozen=True)
class _RebalanceSettings:
    """The three settings `Rebalancer` reads (pyright refuses a plain namespace for them): sector_pods' band and minimum trade."""

    parking_symbol: str = "SHV"
    rebalance_band: float = MIN_STOCK_WEIGHT
    min_trade_pct: float = 0.005


class DalioState(TypedDict, total=False):
    """The shared state of one session (one writer per slot).

    The date, each ETF's trend label and the last session's basket are set before the graph starts; then come
    each analyst's view, the disagreement round and its basket.
    """

    date: str
    trends: dict[str, str]
    last_basket: dict[str, float]
    growth: str
    inflation: str
    liquidity: str
    disagreement: str
    basket: dict[str, float]


class RayDalioStrategy(OrderLoggingStrategy):
    """Once a session: growth, inflation and debt/liquidity analysts in parallel, a disagreement round that submits a basket; code trades their average on Tuesday."""

    sleeptime = "1D"

    parameters = {
        "backtesting_start": backtest_window(PredefinedWindow.BI_YEAR_LATEST)[0],
        "backtesting_end": backtest_window(PredefinedWindow.BI_YEAR_LATEST)[1],
        "benchmark_symbol": "SPY",
        "warmup_trading_days": 10,
        "budget": 10000,
    }

    _graph: Any = None

    def initialize(self) -> None:
        """Create the four agents (once per run: names are unique), the rebalancer, and compile the graph."""
        self.sleeptime = "1D"
        self.iteration_start_time = parse_rebalance_time("11:00")
        require_news_provider(self.broker, "ray_dalio's agents need")
        self._basket: dict[str, float] = {}  # filled by the disagreement agent's submit_basket tool
        for name in ANALYSTS:
            self.agents.create(name=name, system_prompt=SYSTEM_PROMPTS[name], tools=self._research_tools())
        self.agents.create(name=DISAGREEMENT, system_prompt=SYSTEM_PROMPTS[DISAGREEMENT], tools=[*self._research_tools(), basket_tool(self._basket, self.log_info)])
        self._rebalancer = Rebalancer(self, _RebalanceSettings())
        self._store = basket_store(self.state_file("ray_dalio"), log=self._log, fresh=self.is_backtesting)
        self._saved = self._store.load()
        self._graph = self._build_graph()

    def _research_tools(self) -> list[Callable[..., dict[str, Any]]]:
        """Read-only tools, new instances on every call (the news tool keeps a per-instance run memo); no account tools: no agent sees what is held."""
        return [*macro_tools(self), *news_tools(self), *fundamentals_tools(self), *market_data_tools(self), *indicator_tools(self)]

    def _node(self, name: str, slot: str, upstream: tuple[str, ...]):
        """A graph node that runs agent `name` on the date, the fixed context and the `upstream` slots and writes `slot`."""

        def run(state: DalioState) -> dict[str, Any]:
            values = cast(Mapping[str, Any], state)
            context = {"date": values["date"], **CONTEXT, **{key: values[key] for key in upstream}}
            result = self.agents[name].run(TASK_PROMPTS[name], context=context)
            self.log_info(f"[{name}] {result.output}")
            return {slot: result.output}

        return run

    def _disagreement_node(self, state: DalioState) -> dict[str, Any]:
        """Run the disagreement agent; its accepted basket (empty if it never submitted one) goes to the state."""
        self._basket.clear()  # a basket never carries over from an earlier session
        update = self._node(DISAGREEMENT, "disagreement", ("trends", "last_basket", *_DEBATE))(state)
        return {**update, "basket": dict(self._basket)}

    def _rebalance_node(self, state: DalioState) -> dict[str, Any]:
        """Keep the session's basket and, once a week, trade the account to the average of the last ones. Plain code, no agent."""
        today, saved = self._today(), self._saved
        basket = state.get("basket", {})
        if basket:
            saved.add(today, basket)
            self._store.save(saved)
        else:
            self.log_warning("no basket submitted: keeping the earlier ones")
        if not saved.baskets or not trade_due(today, saved.traded_on):
            return {}
        target = average_basket(list(saved.baskets.values()))
        weights = ", ".join(f"{symbol} {weight:.1%}" for symbol, weight in target.items())
        self.log_info(f"weekly rebalance to the average of {len(saved.baskets)} basket(s): {weights}")
        self._rebalancer.rebalance(target_portfolio(target, cash_buffer=float(BUY_BUFFER)))
        saved.traded_on = today  # only once the rebalance went through: a failed one is tried again next session
        self._store.save(saved)
        return {}

    def _today(self) -> date:
        return self.clock.now().astimezone(MARKET_TZ).date()

    def _build_graph(self) -> Any:
        """Compile START -> three analysts in parallel -> disagreement -> rebalance -> END."""
        from langgraph.graph import END, START, StateGraph

        graph = StateGraph(DalioState)
        for name, slot in ANALYSTS.items():  # node names are the agent names: a node may not share a name with a state slot
            graph.add_node(name, self._node(name, slot, ("trends",)))
            graph.add_edge(START, name)
        graph.add_node(DISAGREEMENT, self._disagreement_node)
        graph.add_node(REBALANCE, self._rebalance_node)
        graph.add_edge(list(ANALYSTS), DISAGREEMENT)
        graph.add_edge(DISAGREEMENT, REBALANCE)
        graph.add_edge(REBALANCE, END)
        return graph.compile()

    def on_trading_iteration(self) -> None:
        """Run the graph; an agent error goes to the executor, which logs it and runs again next session."""
        today = self._today()
        self._saved.drop_old(today)
        self._graph.invoke(
            {
                "date": today.isoformat(),
                "trends": self._trends(),
                "last_basket": self._saved.last_basket(),
            }
        )

    def _warn(self, message: str) -> None:
        self.log_warning(message)

    def _trends(self) -> dict[str, str]:
        """Each ETF's trend label from its completed sessions; an ETF whose bars are missing or fail to load says so."""
        symbols = [symbol for symbol in UNIVERSE if symbol != "SHV"]
        bars = GateBars(
            lambda symbol, length: self.get_historical_prices(symbol, length, "day"),
            today=self._today,
            warn=self._warn,
        ).load(symbols, ())
        return {symbol: trend_label(bars[symbol].closes) if symbol in bars else NO_HISTORY for symbol in symbols}

    def run_backtesting(self, **overrides: Any) -> BacktestResult:
        """Backtest on Yahoo daily bars, the universe (SPY, the benchmark, is in it) preloaded."""
        defaults: dict[str, Any] = dict(preload_assets=[Asset(symbol=symbol) for symbol in UNIVERSE], timestep="day", agent_telemetry=True)
        return super().run_backtesting(**{**defaults, **overrides})
