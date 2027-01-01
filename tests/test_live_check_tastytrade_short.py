"""The live check of short selling on Tastytrade, on the simulated account of the ORB tests: the script itself is never run."""

from __future__ import annotations

import os
import signal
from collections.abc import Callable
from decimal import Decimal as D
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from scripts.tests import live_check_tastytrade_short as live
from tests.fakes import FakeStockHistoricalDataClient, FakeTradingClient, et, make_alpaca_trade, make_session, make_tt_order
from tests.strategies.orb.test_orb_live import ScriptedClock
from tests.strategies.orb.test_orb_tastytrade import ACCOUNT, OPEN_STATUSES, ORDERS, PRICES, TastytradeVenue

from trading_agent_framework.brokers.alpaca.data import AlpacaMarketData
from trading_agent_framework.brokers.tastytrade.account import check_account
from trading_agent_framework.brokers.tastytrade.broker import TastytradeBroker
from trading_agent_framework.brokers.tastytrade.client import TastytradeHTTPError

ENV = {
    "BROKER": "tastytrade",
    "BROKER_API_IS_PAPER": "false",
    "BROKER_ALLOW_SHORT": "true",
    "TASTYTRADE_CLIENT_SECRET": "s",
    "TASTYTRADE_REFRESH_TOKEN": "r",
    "TASTYTRADE_ACCOUNT_NUMBER": ACCOUNT,
}
Body = dict[str, Any]


class _Account(TastytradeVenue):
    """`TastytradeVenue` with dry runs, and an interrupt at a chosen request."""

    def __init__(self) -> None:
        super().__init__()
        self.strict_works = self.guards_the_stop = True
        self.warnings: list[Body] = []
        self.requests = 0
        self.interrupt_at: dict[int, str] = {}  # number of a request -> "before" or "after" Tastytrade received it
        self.checking = 0.0  # seconds until a fill counts in the check of a closing order
        self.checked: dict[str, D] = {}  # the positions as that check sees them

    def _answer(self, method: str, path: str, json: Any = None, params: Any = None) -> Any:
        self.requests += 1
        when = self.interrupt_at.get(self.requests)
        if when == "before":
            raise KeyboardInterrupt
        answer = super()._answer(method, path, json, params)
        if when == "after":
            raise KeyboardInterrupt
        return self._dry_run(json) if path == f"{ORDERS}/dry-run" else answer

    def fill(self, order: Body, quantity: D | None = None, *, shows: D | None = None) -> None:
        super().fill(order, quantity, shows=shows)
        now = dict(self.positions)
        self.later(self.checking, lambda: self.checked.update(now))

    def _free(self, leg: Body, but: Body | None = None) -> D:
        real, self.positions = self.positions, self.checked
        try:
            return super()._free(leg, but)
        finally:
            self.positions = real

    def _place(self, body: Body) -> Body:
        real = self.positions
        if body["legs"][0]["action"].endswith("Close"):
            self.positions = self.checked
        try:
            return super()._place(body)
        finally:
            self.positions = real

    def _dry_run(self, body: Body) -> Body:
        leg = body["legs"][0]
        if leg["action"].endswith("Close"):
            held = self.checked.get(leg["symbol"], D(0)) * (-1 if leg["action"].startswith("Buy") else 1)
            if held <= 0 and self.strict_works:
                raise TastytradeHTTPError(422, "422 closing_with_no_position_error: You cannot route a closing order")
            if held > 0 and self._free(leg) < 1 and self.guards_the_stop:
                raise TastytradeHTTPError(422, "422 cannot_close_against_more_than_existing_position: You already have a closing order")
        return {"warnings": self.warnings}

    def is_flat(self) -> bool:
        return not any(self.positions.values()) and not [order for order in self.orders.values() if order["status"] in OPEN_STATUSES] and self.reversed == []

    def order_kinds(self) -> list[tuple[str, str]]:
        return [(body["order-type"], body["legs"][0]["action"]) for _, body in self.sent]


ROUND_TRIPS = [
    ("Stop", "Sell to Open"),
    ("Limit", "Sell to Open"),
    ("Market", "Sell to Open"),
    ("Stop", "Buy to Close"),
    ("Market", "Buy to Close"),
    ("Market", "Buy to Open"),
    ("Stop", "Sell to Close"),
    ("Market", "Sell to Close"),
]


@pytest.fixture
def run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> SimpleNamespace:
    """The script on a simulated account: `run.main()` answers `yes`; what a test changes is on `account`, `env`, `answer` and `at`."""
    state = SimpleNamespace(account=_Account(), env=dict(ENV), answer="yes", at=(10, 0), terminal=True, build=None)

    def main() -> int:
        clock = ScriptedClock(et(2026, 9, 1, *state.at), [make_session(et(2026, 9, 1).date())])
        state.account.connect(clock)
        started = clock.now()

        def sleep(seconds: float) -> None:
            clock.advance(seconds)
            state.account.run_due()

        def build_broker(name: str, *, env: dict[str, str]) -> TastytradeBroker:
            prices = FakeStockHistoricalDataClient()
            prices.trades = {symbol: make_alpaca_trade(symbol, price) for symbol, price in PRICES.items()}
            data = AlpacaMarketData(prices, FakeTradingClient())
            broker = TastytradeBroker(name, state.account, account_number=ACCOUNT, streamer_url="wss://none", market_data=data, clock=clock, is_paper=False, sleep=sleep)
            broker.allow_short = True
            monkeypatch.setattr(broker, "start_stream", lambda: setattr(state.account, "stream", broker._events.apply))
            monkeypatch.setattr(broker, "wait_for_stream", lambda timeout: True)
            return broker

        file = tmp_path / ".env.orb.live"
        file.write_text("".join(f"{name}={value}\n" for name, value in state.env.items()))
        monkeypatch.setattr(live, "ENV_FILE", file)
        monkeypatch.setattr(live, "build_broker", state.build or build_broker)
        monkeypatch.setattr(live, "time", SimpleNamespace(monotonic=lambda: (clock.now() - started).total_seconds(), sleep=sleep))
        monkeypatch.setattr("sys.stdin", SimpleNamespace(isatty=lambda: state.terminal, readline=lambda: f"{state.answer}\n"))
        return live.main()

    monkeypatch.setitem(PRICES, "F", 10.0)
    state.main = main
    return state


def test_a_good_account_passes_every_check_and_ends_flat(run: SimpleNamespace, capsys: pytest.CaptureFixture[str]) -> None:
    run.account.warnings = [{"code": "some_warning", "message": f"look at {ACCOUNT}"}]
    assert run.main() == 0
    out = capsys.readouterr().out
    assert run.account.order_kinds() == ROUND_TRIPS
    assert all(body["legs"][0]["quantity"] == "1" for _, body in run.account.sent)
    assert [body["stop-trigger"] for _, body in run.account.sent if body["order-type"] == "Stop"] == ["5.00", "10.50", "9.50"]
    assert run.account.is_flat()
    assert out.count("PASS:") == 12 and not any(word in out for word in ("FAIL", "NOT SEEN", "LATE"))
    assert "REAL MONEY" in out and "some_warning" in out and "Nothing is left" in out
    assert ACCOUNT not in out and ACCOUNT[-4:] in out


def test_its_name_keeps_it_out_of_the_smoke_tests() -> None:
    assert live.__file__ is not None
    assert not Path(live.__file__).name.startswith("smoke_")


# --- what stops it before any order -------------------------------------------------------


def _with(**changes: Any) -> Callable[[SimpleNamespace], None]:
    return lambda run: run.__dict__.update(changes)


def _held(run: SimpleNamespace) -> None:
    run.account.positions["F"] = run.account._shown["F"] = D(3)


def _on_order(run: SimpleNamespace) -> None:
    run.account.orders[1] = make_tt_order(order_id=1, symbol="F", external=None)
    run.account._listed_at[1] = et(2026, 9, 1)


@pytest.mark.parametrize(
    ("change", "says"),
    [
        (_with(terminal=False), "terminal"),
        (_with(answer="y"), "not started"),
        (_with(env=ENV | {"BROKER": "alpaca"}), "BROKER=tastytrade"),
        (_with(env=ENV | {"BROKER_API_IS_PAPER": "true"}), "BROKER_API_IS_PAPER=false"),
        (_with(env=ENV | {"BROKER_ALLOW_SHORT": "false"}), "BROKER_ALLOW_SHORT=true"),
        (_with(at=(9, 0)), "market is closed"),
        (_with(at=(15, 51)), "last 10 minutes"),
        (_held, "already"),
        (_on_order, "already"),
        (lambda run: run.account.not_borrowable.add("F"), "easy to borrow"),
        (lambda run: setattr(run.account, "strict_works", False), "No real order was sent"),
    ],
    ids=["no terminal", "not yes", "alpaca", "paper", "shorts off", "closed", "closing soon", "held", "on order", "not borrowable", "no strict check"],
)
def test_no_order_leaves_when_something_is_wrong(run: SimpleNamespace, capsys: pytest.CaptureFixture[str], change: Callable[[SimpleNamespace], None], says: str) -> None:
    change(run)
    assert run.main() == 1
    assert says in capsys.readouterr().out
    assert run.account.sent == []
    assert not [path for method, path, _, _ in run.account.calls if method == "DELETE"]


def test_an_account_that_may_not_short_is_named(run: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(TastytradeBroker, "shorting_problem", lambda self: "equity below $2,000")
    assert run.main() == 1
    assert "equity below $2,000" in capsys.readouterr().out
    assert run.account.sent == []


# --- the answers ---------------------------------------------------------------------------


@pytest.mark.parametrize("refused", [True, False], ids=["stop refused", "stop accepted"])
def test_a_position_that_shows_late_is_no_pass(run: SimpleNamespace, capsys: pytest.CaptureFixture[str], refused: bool) -> None:
    run.account.settling = 3.0
    run.account.checking = 3.0 if refused else 0.0
    assert run.main() == 3
    out = capsys.readouterr().out
    assert out.count("LATE: the ") == 2 and "FAIL" not in out
    assert out.count("The position showed 3.") == 2
    assert out.count("because Tastytrade does not see the position yet") == (2 if refused else 0)
    assert "tell the developer before running ORB live" in out
    assert run.account.order_kinds().count(("Stop", "Buy to Close")) == (2 if refused else 1)
    assert run.account.is_flat()


def test_a_stop_rejected_after_it_was_taken_is_sent_again_once_the_position_shows(run: SimpleNamespace, capsys: pytest.CaptureFixture[str]) -> None:
    arrive = run.account._arrive
    left = [1]

    def rejected_once(order: Body) -> None:
        if order["order-type"] == "Stop" and order["legs"][0]["action"].endswith("Close") and left:
            left.pop()
            order["status"], order["reject-reason"] = "Rejected", "closing_with_no_position_error"
            run.account.tell(order)
            return
        arrive(order)

    run.account._arrive = rejected_once
    assert run.main() == 3
    out = capsys.readouterr().out
    assert out.count("A second stop was accepted") == 1 and out.count("LATE: the ") == 1
    assert run.account.is_flat()


def test_a_second_close_that_is_accepted_fails(run: SimpleNamespace, capsys: pytest.CaptureFixture[str]) -> None:
    run.account.guards_the_stop = False
    assert run.main() == 1
    assert "ORB must not run live" in capsys.readouterr().out
    assert run.account.is_flat()


def test_fills_the_stream_does_not_tell_are_not_seen(run: SimpleNamespace) -> None:
    run.account.message_delay = lambda order: None
    assert run.main() == 3
    assert run.account.is_flat()


def test_a_fill_that_counts_twice_fails(run: SimpleNamespace, capsys: pytest.CaptureFixture[str]) -> None:
    show = run.account._show_fill

    def twice(*args: Any) -> None:
        show(*args)
        show(*args)

    run.account._show_fill = twice
    assert run.main() == 1
    assert "FAIL: the position shows as short of 1 share, and each fill counts once" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("refusal", "verdict"),
    [(None, "FAIL"), ("422 closing_with_no_position_error: no", "PASS"), ("429 too many requests", "NOT SEEN")],
)
def test_only_the_expected_refusal_is_a_pass(refusal: str | None, verdict: str) -> None:
    assert live._judge("a close is refused", refusal, live.NO_POSITION) == verdict


@pytest.mark.parametrize(("verdicts", "code"), [(["PASS"], 0), (["PASS", "NOT SEEN"], 3), (["PASS", "LATE"], 3), (["NOT SEEN", "LATE", "FAIL"], 1)])
def test_exit_codes(verdicts: list[str], code: int) -> None:
    assert live._exit_code(verdicts) == code


# --- nothing is left behind ------------------------------------------------------------------


def test_an_interrupt_at_any_request_leaves_nothing(run: SimpleNamespace) -> None:
    run.main()
    total = run.account.requests
    assert total > 40
    for when in ("before", "after"):
        for number in range(1, total + 1):
            run.account = _Account()
            run.account.interrupt_at = {number: when}
            assert run.main() == 1, (when, number)
            assert run.account.is_flat(), (when, number)


LAGS = [(places, lag) for lag in (3.0, 15.0) for places in (("list",), ("positions",), ("check",), ("list", "positions"), ("list", "check"), ("positions", "check"), ("list", "positions", "check"))]


@pytest.mark.parametrize(("places", "lag"), LAGS, ids=lambda value: value if isinstance(value, float) else "+".join(value))
def test_an_interrupt_while_tastytrade_shows_things_late(run: SimpleNamespace, capsys: pytest.CaptureFixture[str], places: tuple[str, ...], lag: float) -> None:
    """At every request of the short and of the long: never reversed, never a false "nothing is left"."""

    def account() -> _Account:
        late = _Account()
        late.listing, late.settling, late.checking = (lag if place in places else 0.0 for place in ("list", "positions", "check"))
        return late

    run.account = account()
    run.main()
    capsys.readouterr()
    for when in ("before", "after"):
        for number in range(1, run.account.requests + 1):
            run.account = account()
            run.account.interrupt_at = {number: when}
            run.main()
            out = capsys.readouterr().out
            assert run.account.reversed == [], (when, number)
            stopped = "\nFAIL:" in out and "Interrupted" in out  # the run had failed by itself: the interrupt stopped its cleanup
            assert run.account.is_flat() or (stopped and ("1 share of F to close it" in out or "result is not known" in out)), (when, number)
            assert len(run.account.sent) <= len(ROUND_TRIPS) + 4, (when, number)
            assert ("Nothing is left" in out) is not ("STILL OPEN" in out) or not run.account.sent, (when, number)


def test_a_known_fill_that_the_positions_never_show_is_told(run: SimpleNamespace, capsys: pytest.CaptureFixture[str]) -> None:
    run.account.settling = 1000.0
    assert run.main() == 1
    out = capsys.readouterr().out
    assert "Nothing is left" not in out
    assert "short 1 share: BUY 1 share of F" in out and "position in F: none shown" in out
    assert ("Market", "Buy to Close") not in run.account.order_kinds()


def test_a_close_that_fills_between_two_reads_of_the_cleanup_is_not_sent_twice(run: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    """It is read as working, then the stream tells its fill, while the positions and the check of a close still show the short."""
    run.account.settling = run.account.checking = 3.0
    fill, refresh = run.account.fill, TastytradeBroker.refresh_order
    waiting: list[Body] = []

    def held_back(order: Body, *args: Any, **kwargs: Any) -> None:
        if order["order-type"] == "Market" and order["legs"][0]["action"] == "Buy to Close" and len(run.account.sent) == 4:
            waiting.append(order)
        else:
            fill(order, *args, **kwargs)

    def fills_first(self: TastytradeBroker, order: Any, answer: Any = None) -> None:
        if waiting:
            fill(waiting.pop())
        refresh(self, order, answer)

    def interrupted(*args: Any) -> None:
        raise KeyboardInterrupt

    run.account.fill = held_back
    monkeypatch.setattr(TastytradeBroker, "refresh_order", fills_first)
    monkeypatch.setattr(live, "_protect", interrupted)
    assert run.main() == 1
    assert run.account.order_kinds().count(("Market", "Buy to Close")) == 1
    assert run.account.is_flat()


def test_after_three_refused_closes_it_stops_and_tells(run: SimpleNamespace, capsys: pytest.CaptureFixture[str]) -> None:
    place = run.account._place

    def refused(body: Body) -> Body:
        if body["order-type"] == "Market" and body["legs"][0]["action"].endswith("Close"):
            raise TastytradeHTTPError(422, "422 trading_halted")
        return place(body)

    run.account._place = refused
    assert run.main() == 1
    assert "STILL OPEN" in capsys.readouterr().out
    assert run.account.order_kinds().count(("Market", "Buy to Close")) == 1 + 3


@pytest.mark.parametrize("fate", ["accepted", "lost"])
@pytest.mark.parametrize("which", range(len(ROUND_TRIPS)))
def test_an_order_without_an_answer_is_not_sent_again_and_leaves_nothing(run: SimpleNamespace, fate: str, which: int) -> None:
    """An accepted one shows in the list and on the stream only 15 seconds later."""
    count = iter(range(100))
    run.account.fate = lambda body: fate if next(count) == which else None
    run.account.listing = 15
    run.account.message_delay = lambda order: 15.0
    run.main()
    assert run.account.is_flat()
    if fate == "accepted":
        assert len([kind for kind in run.account.order_kinds() if kind == ROUND_TRIPS[which]]) == 1


@pytest.fixture
def ruled_out(run: SimpleNamespace) -> SimpleNamespace:
    """The first order gets no answer, and shows in the list only after the broker has ruled it out."""
    left = ["accepted"]
    run.account.fate = lambda body: left.pop() if left else None
    run.account.listing, run.account.message_delay = 76.0, lambda order: None
    return run


def test_an_order_that_shows_after_it_was_ruled_out_is_cancelled(ruled_out: SimpleNamespace, caplog: pytest.LogCaptureFixture, capsys: pytest.CaptureFixture[str]) -> None:
    assert ruled_out.main() == 1
    assert "two spaced lookups" in caplog.text
    assert "Nothing is left" in capsys.readouterr().out
    assert [order["status"] for order in ruled_out.account.orders.values()] == ["Cancelled"]


def test_an_order_that_shows_after_it_was_ruled_out_is_told(ruled_out: SimpleNamespace, capsys: pytest.CaptureFixture[str]) -> None:
    """Its cancel is refused every time."""
    delete = ruled_out.account._delete

    def refused(number: int, *, lost: bool) -> Body:
        if ruled_out.account.orders[number]["status"] == "Live":
            raise TastytradeHTTPError(422, "422 cannot_update_order")
        return delete(number, lost=lost)

    ruled_out.account._delete = refused
    assert ruled_out.main() == 1
    out = capsys.readouterr().out
    assert "STILL OPEN" in out and "Tastytrade shows: order Live: Stop, Sell to Open" in out


def test_a_cover_that_never_fills_is_told_with_the_way_to_close_it(run: SimpleNamespace, capsys: pytest.CaptureFixture[str]) -> None:
    fill = run.account.fill
    run.account.fill = lambda order, *args, **kwargs: None if order["legs"][0]["action"] == "Buy to Close" else fill(order, *args, **kwargs)
    assert run.main() == 1
    out = capsys.readouterr().out
    assert "STILL OPEN" in out and "Market, Buy to Close" in out
    assert "result is not known" in out and "BUY 1 share of F" not in out  # the cover may still fill: a second one would reverse
    assert run.account.order_kinds().count(("Market", "Buy to Close")) == 1  # never a second one beside it


def test_a_second_interrupt_says_what_is_open(run: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    answer = run.account._answer
    interrupts = [KeyboardInterrupt(), KeyboardInterrupt()]

    def interrupted(method: str, path: str, json: Any = None, params: Any = None) -> Any:
        if method == "DELETE" and run.account.positions.get("F") and interrupts:  # the cancel of the stop, by the check and then by the cleanup
            raise interrupts.pop()
        return answer(method, path, json, params)

    run.account._answer = interrupted
    assert run.main() == 1
    out = capsys.readouterr().out
    assert "STILL OPEN" in out and "Stop, Buy to Close" in out
    assert "result is not known" in out and "BUY 1 share of F" not in out  # the stop may still fill


def test_what_is_open_cannot_be_read(run: SimpleNamespace, capsys: pytest.CaptureFixture[str]) -> None:
    run.account.fails = lambda method, path: method == "GET" and bool(run.account.positions.get("F"))
    assert run.main() == 1
    out = capsys.readouterr().out
    assert "STILL OPEN" in out and "cannot be read" in out


def test_the_way_to_close_by_hand_comes_before_any_read(run: SimpleNamespace, capsys: pytest.CaptureFixture[str]) -> None:
    """The third interrupt comes at the first read after the cleanup was stopped."""
    answer = run.account._answer
    interrupts = [KeyboardInterrupt(), KeyboardInterrupt(), KeyboardInterrupt()]

    def interrupted(method: str, path: str, json: Any = None, params: Any = None) -> Any:
        if run.account.positions.get("F") and interrupts:
            raise interrupts.pop()
        return answer(method, path, json, params)

    run.account._answer = interrupted
    assert run.main() == 1
    out = capsys.readouterr().out
    assert interrupts == [] and "BUY 1 share of F" in out and "3. Look again" in out


def test_a_terminal_that_closes_during_the_cleanup_does_not_stop_it(run: SimpleNamespace) -> None:
    answer = run.account._answer
    sent = []

    def hung_up(method: str, path: str, json: Any = None, params: Any = None) -> Any:
        if run.account.positions.get("F") and len(sent) < 2:
            sent.append(1)
            if len(sent) == 1:
                raise KeyboardInterrupt
            os.kill(os.getpid(), signal.SIGHUP)
        return answer(method, path, json, params)

    run.account._answer = hung_up
    assert run.main() == 1
    assert len(sent) == 2 and run.account.is_flat()


def test_no_account_number_of_the_login_is_printed(run: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """The configured number is wrong: the real check of the account names all those of the login."""

    def build_broker(name: str, *, env: dict[str, str]) -> TastytradeBroker:
        check_account([{"account": {"account-number": number}} for number in ("ABC-1", "5WX12345")], ACCOUNT, is_paper=False, allow_short=True)
        raise AssertionError("unreachable")

    monkeypatch.setattr(run, "build", build_broker)
    assert run.main() == 1
    out = capsys.readouterr().out
    assert "is not an account of this Tastytrade login" in out
    assert not any(number in out for number in (ACCOUNT, "ABC-1", "5WX12345"))


@pytest.mark.parametrize("number", [signal.SIGTERM, signal.SIGHUP])
def test_a_closed_terminal_or_a_sigterm_starts_the_cleanup(run: SimpleNamespace, number: signal.Signals) -> None:
    before = signal.getsignal(number)
    answer = run.account._answer
    sent: list[int] = []

    def killed(method: str, path: str, json: Any = None, params: Any = None) -> Any:
        if run.account.positions.get("F") and not sent:
            sent.append(1)
            os.kill(os.getpid(), number)
        return answer(method, path, json, params)

    run.account._answer = killed
    assert run.main() == 1
    assert sent and run.account.is_flat()
    assert signal.getsignal(number) is before


def test_a_fill_that_the_positions_show_late_is_closed_after_an_interrupt(run: SimpleNamespace) -> None:
    run.account.settling = 8.0
    real = run.account._post

    def post(body: Body) -> Body:
        real(body)
        if body["order-type"] == "Market" and len(run.account.sent) == 3:
            raise KeyboardInterrupt
        return {"order": run.account.orders[max(run.account.orders)]}

    run.account._post = post
    assert run.main() == 1
    assert run.account.is_flat()


def test_shares_that_are_not_the_scripts_are_never_closed(run: SimpleNamespace) -> None:
    """The person buys 5 shares of F by hand while the script runs."""
    fill = run.account.fill

    def and_five_by_hand(order: Body, *args: Any, **kwargs: Any) -> None:
        fill(order, *args, **kwargs)
        if len(run.account.sent) == len(ROUND_TRIPS):
            run.account.positions["F"] = D(5)
            run.account.later(0, lambda: run.account._shown.update(F=D(5)))

    run.account.fill = and_five_by_hand
    assert run.main() == 1
    assert run.account.positions["F"] == 5
    assert all(body["legs"][0]["quantity"] == "1" for _, body in run.account.sent)


# --- the short sale entered with a limit order ------------------------------------------------


def _limits(run: SimpleNamespace) -> list[Body]:
    return [order for order in run.account.orders.values() if order["order-type"] == "Limit"]


def test_a_short_by_limit_rests_far_above_the_price_and_is_cancelled_before_any_position(run: SimpleNamespace, capsys: pytest.CaptureFixture[str]) -> None:
    assert run.main() == 0
    assert "PASS: a short sale by limit far above the price" in capsys.readouterr().out
    assert [D(body["price"]) for _, body in run.account.sent if body["order-type"] == "Limit"] == [D("12")]
    assert run.account.order_kinds()[1] == ("Limit", "Sell to Open")  # no market order before it
    assert [order["status"] for order in _limits(run)] == ["Cancelled"]


def test_a_limit_price_that_tastytrade_shows_differently_fails(run: SimpleNamespace, capsys: pytest.CaptureFixture[str]) -> None:
    place = run.account._place

    def other_price(body: Body) -> Body:
        order = place(body)
        if body["order-type"] == "Limit":
            order["price"] = "11.00"
        return order

    run.account._place = other_price
    assert run.main() == 1
    assert "FAIL: a short sale by limit" in capsys.readouterr().out
    assert run.account.is_flat()


def _refusing(run: SimpleNamespace, how: str) -> None:
    """Tastytrade says no to the limit order, at once or after it has taken it."""
    place, arrive = run.account._place, run.account._arrive

    def at_once(body: Body) -> Body:
        if body["order-type"] == "Limit":
            raise TastytradeHTTPError(422, "422 price_too_far")
        return place(body)

    def after(order: Body) -> None:
        if order["order-type"] != "Limit":
            return arrive(order)
        order["status"], order["reject-reason"] = "Rejected", "price_too_far"
        run.account.tell(order)

    if how == "at once":
        run.account._place = at_once
    else:
        run.account._arrive = after


@pytest.mark.parametrize("how", ["at once", "after it took it"])
def test_a_refused_short_by_limit_fails_and_leaves_orbs_checks(run: SimpleNamespace, capsys: pytest.CaptureFixture[str], how: str) -> None:
    _refusing(run, how)
    assert run.main() == 1
    out = capsys.readouterr().out
    assert "price_too_far" in out and "FAIL: a short sale by limit" in out and out.count("PASS:") == 11
    assert "earnings_open must not run live" in out and "ORB is not concerned" in out and "ORB must not run" not in out
    assert run.account.order_kinds() == ROUND_TRIPS
    assert run.account.is_flat()


def test_an_unconfirmed_cancel_of_the_short_by_limit_stops_the_run(run: SimpleNamespace, capsys: pytest.CaptureFixture[str]) -> None:
    confirm = run.account._confirm_cancel
    run.account._confirm_cancel = lambda order: None if order["order-type"] == "Limit" else confirm(order)
    assert run.main() == 1
    assert "STILL OPEN" in capsys.readouterr().out
    assert run.account.order_kinds() == ROUND_TRIPS[:2]


def test_a_position_after_the_cancel_of_the_short_by_limit_stops_the_run(run: SimpleNamespace, capsys: pytest.CaptureFixture[str]) -> None:
    delete = run.account._delete

    def with_a_position(number: int, *, lost: bool) -> Body:
        if run.account.orders[number]["order-type"] == "Limit":
            run.account.positions["F"] = run.account._shown["F"] = D(-1)
        return delete(number, lost=lost)

    run.account._delete = with_a_position
    assert run.main() == 1
    assert "STILL OPEN" in capsys.readouterr().out
    assert run.account.order_kinds() == ROUND_TRIPS[:2]


def test_a_short_by_limit_that_fills_is_bought_back(run: SimpleNamespace) -> None:
    arrive = run.account._arrive

    def fills(order: Body) -> None:
        arrive(order)
        if order["order-type"] == "Limit":
            run.account.fill(order)

    run.account._arrive = fills
    assert run.main() == 1
    assert run.account.order_kinds() == [*ROUND_TRIPS[:2], ("Market", "Buy to Close")]
    assert run.account.is_flat()


def test_an_interrupt_while_the_short_by_limit_works_cancels_it(run: SimpleNamespace) -> None:
    delete = run.account._delete
    interrupts = [KeyboardInterrupt()]

    def interrupted(number: int, *, lost: bool) -> Body:
        if run.account.orders[number]["order-type"] == "Limit" and interrupts:
            raise interrupts.pop()
        return delete(number, lost=lost)

    run.account._delete = interrupted
    assert run.main() == 1
    assert [order["status"] for order in _limits(run)] == ["Cancelled"]
    assert run.account.is_flat()
