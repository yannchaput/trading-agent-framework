"""The national bid read on the strategy's own feed."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pytest
from alpaca.data.enums import DataFeed
from tests.fakes import FakeStockHistoricalDataClient, make_alpaca_quote

from trading_agent_framework.utils.errors import BrokerError
from trading_agent_strategies.common.opening.live_data import LiveData, alpaca_data_feed
from trading_agent_strategies.common.opening.parameters import OpeningParameters


def _live(client: FakeStockHistoricalDataClient, tmp_path: Path, feed: str = "iex") -> LiveData:
    return LiveData(client, feed=feed, cache_dir=tmp_path, list_file=tmp_path / "list.json", params=OpeningParameters())


@pytest.mark.parametrize(("env", "expected"), [({"ALPACA_DATA_FEED": "sip"}, DataFeed.SIP), ({}, DataFeed.IEX)])
def test_bids_are_read_on_the_feed_of_the_opening_bars(tmp_path: Path, env: dict[str, str], expected: DataFeed) -> None:
    client = FakeStockHistoricalDataClient()
    live = _live(client, tmp_path, alpaca_data_feed(env))

    live.bids(["AAPL", "MSFT"])

    assert [(request.symbol_or_symbols, request.feed) for request in client.quote_requests] == [(["AAPL", "MSFT"], expected)]
    assert live.feed == expected.value


def test_bids_are_by_the_callers_symbol_and_a_stock_without_one_is_absent(tmp_path: Path) -> None:
    client = FakeStockHistoricalDataClient()
    client.quotes = {"BRK.B": make_alpaca_quote("BRK.B", bid=412.37), "ZERO": make_alpaca_quote("ZERO", bid=0.0)}

    bids = _live(client, tmp_path).bids(["BRK-B", "ZERO", "GONE"])

    assert bids == {"BRK-B": Decimal("412.37")}


def test_bids_of_no_stock_ask_nothing(tmp_path: Path) -> None:
    client = FakeStockHistoricalDataClient()

    assert _live(client, tmp_path).bids([]) == {}
    assert client.quote_requests == []


def test_a_failed_bid_request_is_a_broker_error(tmp_path: Path) -> None:
    client = FakeStockHistoricalDataClient()
    client.raises["get_stock_latest_quote"] = TimeoutError("stalled")

    with pytest.raises(BrokerError, match="stalled"):
        _live(client, tmp_path).bids(["AAPL"])
    assert len(client.quote_requests) == 1
