"""Average-cost P&L, pure: the backtest's per-session realized P&L and the Live/Paper tabs' daily P&L."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

from trading_agent_framework.utils.clock import MARKET_TZ

# Earning Per Share threshold for floating-point comparisons: a share's cost or proceeds below this is treated as zero.
_EPS = 1e-9


@dataclass(frozen=True, slots=True)
class Fill:
    """One execution. `side` "buy" is a buy, anything else a sell; `fee` is paid on top, in dollars."""

    time: datetime
    symbol: str
    side: str
    qty: float
    price: float
    fee: float = 0.0


@dataclass(frozen=True, slots=True)
class Sale:
    """The part of a fill that closed a position, against its average cost: a sell of held shares, or a cover of a short.

    `basis` is what entered the position: the cost of a long's shares, the proceeds of a short's (entry fee already in
    both). `gross` is the other leg: the proceeds of a long's sale, the cost of a short's cover.
    """

    symbol: str
    qty: float
    gross: float  # qty * exit price
    fees: float  # the exit fee's share for these shares
    basis: float  # the closed shares' average entry value, entry fees included
    side: str = "long"  # "long" or "short": the position closed

    @property
    def pnl(self) -> float:
        """Return the realised profit of the sale.

        Returns:
            What was received minus what was paid minus fees, in dollars.
        """
        move = self.basis - self.gross if self.side == "short" else self.gross - self.basis
        return move - self.fees


class AverageCostBook:
    """Replays time-ordered fills: each symbol's shares and remaining cost (every entry fee in it).

    A closing fill leaves at the average cost and pays its own fee. With `allow_short`, a short is held as negative
    shares and negative cost (the entry proceeds, fee taken off); without it, the shares sold beyond what is held
    are missing history, counted in `unmatched`.
    """

    def __init__(self, allow_short: bool = False) -> None:
        """Create an empty book.

        Args:
            allow_short: Whether a sale beyond the held shares opens a short.
        """
        self._allow_short = allow_short
        self._holdings: dict[str, tuple[float, float]] = {}
        self.unmatched: dict[str, float] = {}

    def apply(self, fill: Fill) -> Sale | None:
        """Apply one fill to the book.

        A fill first closes what is held on the other side, at the average cost. The rest opens or adds to a
        position: a buy a long, a sell a short (with `allow_short`), else it is recorded as unmatched.

        Args:
            fill: The fill; any side but "buy" is a sell.

        Returns:
            The sale for the part that closed a position, or None when nothing was closed.
        """
        shares, cost = self._holdings.get(fill.symbol, (0.0, 0.0))
        sign = 1 if fill.side.lower() == "buy" else -1
        sale = None
        closed = min(fill.qty, abs(shares)) if shares * sign < 0 else 0.0
        if closed > 0:
            basis = cost * closed / abs(shares)  # negative for a short
            side = "long" if shares > 0 else "short"
            sale = Sale(fill.symbol, closed, closed * fill.price, fill.fee * closed / fill.qty, abs(basis), side)
            shares, cost = shares + sign * closed, cost - basis
        rest = fill.qty - closed
        if rest > _EPS:
            if sign > 0 or self._allow_short:
                shares, cost = shares + sign * rest, cost + sign * rest * fill.price + fill.fee * (rest / fill.qty)
            else:
                self.unmatched[fill.symbol] = self.unmatched.get(fill.symbol, 0.0) + rest
        if abs(shares) > _EPS:
            self._holdings[fill.symbol] = (shares, cost)
        else:
            self._holdings.pop(fill.symbol, None)
        return sale

    def holdings(self) -> dict[str, tuple[float, float]]:
        """Return the open positions.

        Returns:
            A copy of `{symbol: (shares, total cost)}`, both negative for a short.
        """
        return dict(self._holdings)


@dataclass(frozen=True, slots=True)
class Fee:
    """A fee activity, signed like Alpaca's `net_amount` (a fee is negative)."""

    day: date
    amount: float


@dataclass(frozen=True, slots=True)
class Dividend:
    """A dividend credit or its tax withholding, signed like Alpaca's `net_amount` (a withholding is negative)."""

    day: date
    amount: float


@dataclass(frozen=True, slots=True)
class BrokerPosition:
    """An open position as the broker reports it now."""

    symbol: str
    qty: float
    avg_entry_price: float
    current_price: float | None
    market_value: float | None
    unrealized_pl: float | None
    unrealized_plpc: float | None


@dataclass(frozen=True, slots=True)
class AccountPnl:
    """`days`: `{date, realized, unrealized, change}` per trading day from the first fill to today, oldest first.

    `unrealized` is a level (the open positions' P&L at the close) and `realized` that day's flow, so neither is the
    day's P&L: `change` is `realized` plus the move of `unrealized` since the previous day (from 0 before the first fill).
    `unrealized_now` is on the replay's average cost, the basis of the realized P&L; `broker_unrealized` is on
    the broker's cost basis: Alpaca's own figure (it re-bases overnight positions to compressed FIFO, so the two differ
    after a partial sale) or, for Tastytrade, which sends none, the move from its average open price (no fees in it).
    `mismatches`: `(symbol, replayed shares, broker shares)` where the fills do not explain the positions;
    `unmatched_sales`: shares sold with no held shares to cost them against; `unpriced`: held symbols with no close;
    `ignored`: the broker's cash entries that are in none of these figures, as text.
    """

    days: list[dict[str, Any]]
    realized_total: float
    unrealized_now: float
    broker_unrealized: float
    positions: list[BrokerPosition]
    mismatches: list[tuple[str, float, float]]
    unmatched_sales: dict[str, float]
    unpriced: list[str]
    ignored: list[str] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class ReturnBases:
    """What a day's move is measured against, each keyed by the day of the close: `equity` is the account's equity at that close, `benchmark` the benchmark's close (today's is its latest price)."""

    equity: Mapping[date, float]
    benchmark: Mapping[date, float]


def market_day(moment: datetime) -> date:
    """Convert a moment to its US market date.

    Args:
        moment: A timezone-aware datetime.

    Returns:
        The calendar date in the market timezone.
    """
    return moment.astimezone(MARKET_TZ).date()


def days_between(days: list[dict[str, Any]], start: date, end: date) -> list[dict[str, Any]]:
    """The `AccountPnl.days` rows dated from `start` to `end`, both included (empty when `start` is after `end`)."""
    return [day for day in days if start <= date.fromisoformat(day["date"]) <= end]


def _close_on_or_before(closes: Mapping[date, float], day: date) -> float | None:
    earlier = [d for d in closes if d <= day]
    return closes[max(earlier)] if earlier else None


def _close_before(closes: Mapping[date, float], day: date) -> float | None:
    earlier = [d for d in closes if d < day]
    return closes[max(earlier)] if earlier else None


def _previous_session_close(closes: Mapping[date, float], day: date, sessions: Collection[date]) -> float | None:
    """The close before `day`, or None when one of `sessions` lies between the two: the move would span several sessions."""
    earlier = max((d for d in closes if d < day), default=None)
    if earlier is None or any(earlier < session < day for session in sessions):
        return None
    return closes[earlier]


def daily_returns_pct(days: Sequence[Mapping[str, Any]], bases: ReturnBases) -> list[dict[str, Any]]:
    """`{date, strategy, benchmark}` per `AccountPnl.days` row, both in percent against the day before.

    The strategy's `change` over the account's equity at the previous close, the benchmark's close over its previous close.
    A value is None when its base is missing (no history yet, an account not funded yet, no benchmark close for the
    previous session), so the plot leaves a gap, not a zero.
    """
    sessions = {day for day in (date.fromisoformat(row["date"]) for row in days) if day.weekday() < 5}  # a fee can be dated on a weekend
    rows: list[dict[str, Any]] = []
    for day in days:
        moment = date.fromisoformat(day["date"])
        equity = _close_before(bases.equity, moment)
        previous, close = _previous_session_close(bases.benchmark, moment, sessions), bases.benchmark.get(moment)
        rows.append(
            {
                "date": day["date"],
                "strategy": round(day["change"] / equity * 100, 4) if equity else None,
                "benchmark": round((close / previous - 1) * 100, 4) if previous and close is not None else None,
            }
        )
    return rows


def _unrealized_today(positions: Sequence[BrokerPosition], held: Mapping[str, tuple[float, float]]) -> float:
    """Today's unrealized P&L on the replay's cost basis: the replayed shares at the position's current price, against their replayed cost.

    A position the fills do not explain (other quantity, not replayed, no price) keeps the
    broker's own `unrealized_pl`.
    """
    total = 0.0
    for position in positions:
        replayed = held.get(position.symbol)
        if replayed is not None and position.current_price is not None and abs(replayed[0] - position.qty) <= 1e-6:
            total += replayed[0] * position.current_price - replayed[1]
        else:
            total += position.unrealized_pl or 0.0
    return total


def daily_account_pnl(
    fills: Sequence[Fill],
    fees: Sequence[Fee],
    closes: Mapping[str, Mapping[date, float]],
    positions: Sequence[BrokerPosition],
    today: date,
    dividends: Sequence[Dividend] = (),
    allow_short: bool = False,
) -> AccountPnl:
    """Realized and unrealized P&L per day.

    Realized is each day's sales (net of fees, at average cost, plus that day's fee and dividend activities); unrealized is
    the P&L of the shares held at each day's close; today's unrealized is the broker's, not a close's. A day is any day with
    a close, a fill, a fee or a dividend between the first fill and today, and today. `allow_short` is the book's.
    """
    broker_unrealized = sum(p.unrealized_pl or 0.0 for p in positions)
    unrealized_now = broker_unrealized  # replaced below by the replay's figure once today's fills are in
    ordered = sorted(fills, key=lambda f: f.time)
    book = AverageCostBook(allow_short)
    days: list[dict[str, Any]] = []
    unpriced: set[str] = set()
    previous_unrealized = 0.0
    if ordered:
        fills_by_day: dict[date, list[Fill]] = {}
        for fill in ordered:
            fills_by_day.setdefault(market_day(fill.time), []).append(fill)
        cash_by_day: dict[date, float] = {}  # fee activities and dividends, both signed like Alpaca's net_amount
        for activity in (*fees, *dividends):
            cash_by_day[activity.day] = cash_by_day.get(activity.day, 0.0) + activity.amount
        first = market_day(ordered[0].time)
        calendar = {d for series in closes.values() for d in series} | set(fills_by_day) | set(cash_by_day) | {today}
        for day in sorted(d for d in calendar if first <= d <= today):
            realized = cash_by_day.get(day, 0.0)
            for fill in fills_by_day.get(day, []):
                sale = book.apply(fill)
                if sale is not None:
                    realized += sale.pnl
            if day == today:
                unrealized_now = _unrealized_today(positions, book.holdings())
                unrealized = unrealized_now
            else:
                unrealized = 0.0
                for symbol, (shares, cost) in book.holdings().items():
                    close = _close_on_or_before(closes.get(symbol, {}), day)
                    if close is None:
                        unpriced.add(symbol)
                    else:
                        unrealized += shares * close - cost
            days.append(
                {
                    "date": day.isoformat(),
                    "realized": round(realized, 2),
                    "unrealized": round(unrealized, 2),
                    "change": round(realized + unrealized - previous_unrealized, 2),
                }
            )
            previous_unrealized = unrealized

    held = {symbol: shares for symbol, (shares, _) in book.holdings().items()}
    broker = {p.symbol: p.qty for p in positions}
    mismatches = [(symbol, held.get(symbol, 0.0), broker.get(symbol, 0.0)) for symbol in sorted(held.keys() | broker.keys()) if abs(held.get(symbol, 0.0) - broker.get(symbol, 0.0)) > 1e-6]
    return AccountPnl(
        days=days,
        realized_total=round(sum(d["realized"] for d in days), 2),
        unrealized_now=round(unrealized_now, 2),
        broker_unrealized=round(broker_unrealized, 2),
        positions=list(positions),
        mismatches=mismatches,
        unmatched_sales=dict(book.unmatched),
        unpriced=sorted(unpriced),
    )
