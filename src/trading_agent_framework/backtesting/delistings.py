"""What a holder receives when a held stock stops trading: a buyout, a bankruptcy, or neither found.

The last exchange price is no answer on its own: a bank that fails is halted at its last quote (SIVB at $106.04) and its
shares are worth nothing after that. `judge_ending` is pure; `EndingLookup` does the I/O (Alpaca corporate actions, SEC
filings). Only `BacktestBroker` may ask, and only after the stock's last bar: the answer lies in the simulated future.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING

from trading_agent_framework.utils.errors import FundamentalsNotFoundError

if TYPE_CHECKING:
    from trading_agent_framework.brokers.alpaca.market_data import AlpacaCorporateActionsClient, EndedSymbol
    from trading_agent_framework.fundamentals.edgar_client import SecEdgarClient

logger = logging.getLogger(__name__)

HALT_SESSIONS = 10  # a stock without bars for more sessions than this stopped trading; fewer can be a halt
# The -55% that Shumway and Warther (Journal of Finance, 1999) estimate for missing returns of Nasdaq performance delistings.
UNKNOWN_PAYOUT = Decimal("0.45")
EVIDENCE_BEFORE = timedelta(days=30)
EVIDENCE_AFTER = timedelta(days=90)


@dataclass(frozen=True, slots=True)
class Ending:
    """How a stock stopped trading.

    Attributes:
        reason: `merger`, `rename`, `bankruptcy`, `unknown` or `lookup failed`.
        payout: What a holder receives, as a fraction of the last traded price.
    """

    reason: str
    payout: Decimal


MERGER = Ending("merger", Decimal(1))
RENAME = Ending("rename", Decimal(1))  # the shares go on under another ticker
BANKRUPTCY = Ending("bankruptcy", Decimal(0))
UNKNOWN = Ending("unknown", UNKNOWN_PAYOUT)
LOOKUP_FAILED = Ending("lookup failed", UNKNOWN_PAYOUT)


def judge_ending(last_session: date, ended: Sequence[EndedSymbol], bankruptcies: Sequence[date], buyouts: Sequence[date]) -> Ending:
    """The ending the evidence dated around `last_session` shows.

    A bankruptcy wins over a merger, a merger over a rename. A worthless removal alone is a bankruptcy, but after a merger
    it only removes what is left of the old shares.

    Args:
        last_session: Date of the last bar.
        ended: Alpaca's corporate actions; it has hardly any before 2020.
        bankruptcies: Dates the company reported a bankruptcy to the SEC.
        buyouts: Dates the company reported to the SEC that it was bought.
    """
    first, last = last_session - EVIDENCE_BEFORE, last_session + EVIDENCE_AFTER
    kinds = {item.kind for item in ended if first <= item.day <= last}
    if "bankrupt_rename" in kinds or any(first <= day <= last for day in bankruptcies):
        return BANKRUPTCY
    if "merger" in kinds or any(first <= day <= last for day in buyouts):
        return MERGER
    if "worthless" in kinds:
        return BANKRUPTCY
    return RENAME if "rename" in kinds else UNKNOWN


class EndingLookup:
    """Finds how a stock ended, and remembers the answers found in a JSON file."""

    def __init__(self, project_root: Path, *, corporate_actions: AlpacaCorporateActionsClient | None = None, edgar: SecEdgarClient | None = None) -> None:
        """Create a lookup.

        Args:
            project_root: Answers are kept in its `cache/delistings.json`.
            corporate_actions: Alpaca client; built from `ALPACA_DATA_*` on first use when omitted.
            edgar: SEC client; built from `SEC_EDGAR_USER_AGENT` on first use when omitted.
        """
        self._project_root = project_root
        self._cache_file = project_root / "cache" / "delistings.json"
        self._corporate_actions = corporate_actions
        self._edgar = edgar

    def __call__(self, symbol: str, last_session: date, cik: str | None) -> Ending:
        """How `symbol` ended after `last_session`; `lookup failed` when a source could not be asked.

        Args:
            symbol: Ticker in our own form (`BRK-B`).
            last_session: Date of its last bar.
            cik: SEC company id; read from today's ticker list when None.
        """
        key = f"{symbol}@{last_session.isoformat()}"
        cached = json.loads(self._cache_file.read_text()) if self._cache_file.exists() else {}
        if key in cached:
            return Ending(cached[key]["reason"], Decimal(cached[key]["payout"]))
        try:
            ending = judge_ending(last_session, self._ended(symbol, last_session), *self._sec_evidence(symbol, last_session, cik))
        except Exception as exc:  # any source failure (network, SDK, credentials): a long run must not die for one holding
            logger.warning("Could not find how %s ended after %s, paying %s of its last price: %s", symbol, last_session, UNKNOWN_PAYOUT, exc)
            return LOOKUP_FAILED
        if ending != UNKNOWN:  # evidence of a recent ending may still be published
            cached[key] = {"reason": ending.reason, "payout": str(ending.payout)}
            self._cache_file.parent.mkdir(parents=True, exist_ok=True)
            temporary = self._cache_file.with_name(f"{self._cache_file.name}.{os.getpid()}.tmp")  # several backtests can run at once
            temporary.write_text(json.dumps(cached, indent=2, sort_keys=True))
            temporary.replace(self._cache_file)
        return ending

    def _ended(self, symbol: str, last_session: date) -> list[EndedSymbol]:
        """Alpaca's corporate actions that ended `symbol` around `last_session`."""
        from trading_agent_framework.brokers.alpaca import market_data
        from trading_agent_framework.brokers.alpaca.client import build_corporate_actions_client
        from trading_agent_framework.config.env import AlpacaCredentials

        if self._corporate_actions is None:
            self._corporate_actions = build_corporate_actions_client(AlpacaCredentials.for_data())
        request = market_data.build_ended_request(last_session - EVIDENCE_BEFORE, last_session + EVIDENCE_AFTER, [symbol])
        # Asking for a symbol also returns the mergers in which it was the buyer.
        return [item for item in market_data.parse_ended(self._corporate_actions.get_corporate_actions(request)) if item.symbol == symbol]

    def _sec_evidence(self, symbol: str, last_session: date, cik: str | None) -> tuple[list[date], list[date]]:
        """Dates the company reported a bankruptcy, and a buyout, to the SEC; none for a company the SEC does not know."""
        from trading_agent_framework.fundamentals import sec
        from trading_agent_framework.fundamentals.edgar_client import default_client

        if self._edgar is None:
            self._edgar = default_client(self._project_root)
        try:
            company = cik or self._edgar.ticker_to_cik(symbol)
            as_of = datetime.combine(last_session + EVIDENCE_AFTER, time.max, UTC)  # a copy cached before then may lack the filing
            payload = self._edgar.get_submissions_payload(company, as_of=as_of)
        except FundamentalsNotFoundError:
            return [], []
        pages = [payload, *(self._edgar.get_submissions_page(name) for name in sec.older_pages(payload, last_session - EVIDENCE_BEFORE))]
        return [day for page in pages for day in sec.bankruptcy_dates(page)], [day for page in pages for day in sec.buyout_dates(page)]
