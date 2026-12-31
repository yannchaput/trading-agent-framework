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

    def _answer(self, method: str, path: str, json: Any = None, params: Any = None) -> Any:
        self.requests += 1
        when = self.interrupt_at.get(self.requests)
        if when == "before":
            raise KeyboardInterrupt
        answer = super()._answer(method, path, json, params)
        if when == "after":
            raise KeyboardInterrupt
        return self._dry_run(json) if path == f"{ORDERS}/dry-run" else answer

    def _dry_run(self, body: Body) -> Body:
        leg = body["legs"][0]
        if leg["action"].endswith("Close"):
            held = self.positions.get(leg["symbol"], D(0)) * (-1 if leg["action"].startswith("Buy") else 1)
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
    state = SimpleNamespace(account=_Account(), env=dict(ENV), answer="yes", at=(10, 0), terminal=True)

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
        monkeypatch.setattr(live, "build_broker", build_broker)
        monkeypatch.setattr(live, "time", SimpleNamespace(monotonic=lambda: (clock.now() - started).total_seconds(), sleep=sleep, strftime=lambda form: "0901100000"))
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
    assert out.count("PASS:") == 9 and "FAIL" not in out and "NOT SEEN" not in out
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


def test_a_position_that_shows_late_is_timed_and_the_stop_is_sent_again(run: SimpleNamespace, capsys: pytest.CaptureFixture[str]) -> None:
    """Tastytrade's check of the stop sees the position late too."""
    place = run.account._place

    def late_check(body: Body) -> Body:
        leg = body["legs"][0]
        if leg["action"].endswith("Close") and not run.account._shown.get("F"):
            raise TastytradeHTTPError(422, "422 closing_with_no_position_error")
        return place(body)

    run.account._place, run.account.settling = late_check, 3.0
    assert run.main() == 0
    out = capsys.readouterr().out
    assert out.count("the position does not show yet") == 2
    assert out.count("The position showed 3.") == 2
    assert [kind for kind in run.account.order_kinds() if kind == ("Stop", "Buy to Close")] == [("Stop", "Buy to Close")] * 2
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
    assert run.main() == 0
    assert capsys.readouterr().out.count("A second stop was accepted") == 1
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


@pytest.mark.parametrize(("verdicts", "code"), [(["PASS"], 0), (["PASS", "NOT SEEN"], 3), (["NOT SEEN", "FAIL"], 1)])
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


def test_a_cover_that_never_fills_is_told_with_the_way_to_close_it(run: SimpleNamespace, capsys: pytest.CaptureFixture[str]) -> None:
    fill = run.account.fill
    run.account.fill = lambda order, *args, **kwargs: None if order["legs"][0]["action"] == "Buy to Close" else fill(order, *args, **kwargs)
    assert run.main() == 1
    out = capsys.readouterr().out
    assert "STILL OPEN" in out and "BUY 1 share of F" in out and "Buy to Close" in out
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
    assert "STILL OPEN" in out and "BUY 1 share of F" in out and "Stop, Buy to Close" in out


def test_what_is_open_cannot_be_read(run: SimpleNamespace, capsys: pytest.CaptureFixture[str]) -> None:
    run.account.fails = lambda method, path: method == "GET" and bool(run.account.positions.get("F"))
    assert run.main() == 1
    out = capsys.readouterr().out
    assert "STILL OPEN" in out and "cannot be read" in out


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
        if body["order-type"] == "Market" and len(run.account.sent) == 2:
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
