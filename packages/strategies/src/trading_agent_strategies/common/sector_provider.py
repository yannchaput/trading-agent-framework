"""Sector metadata provider using yfinance. Cached per instance."""

import json
import logging
from bisect import bisect_right
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from trading_agent_framework.utils.errors import FundamentalsError
from trading_agent_framework.utils.log import ColorLogger
from trading_agent_strategies.common.json_state import atomic_write_json

if TYPE_CHECKING:
    from trading_agent_framework.fundamentals.edgar_client import SecEdgarClient

logger = logging.getLogger(__name__)

UNKNOWN = "UNKNOWN"

# First SEC industry code (SIC) of each range, and the sector Yahoo usually gives such companies.
_INDUSTRIES = (
    (100, "Consumer Defensive"),  # agriculture
    (1000, "Basic Materials"),  # metal mining
    (1200, "Energy"),  # coal, oil and gas
    (1400, "Basic Materials"),  # quarrying
    (1500, "Industrials"),  # construction
    (1520, "Consumer Cyclical"),  # home builders
    (1540, "Industrials"),  # contractors
    (2000, "Consumer Defensive"),  # food, drinks, tobacco
    (2200, "Consumer Cyclical"),  # textiles, clothing
    (2400, "Basic Materials"),  # lumber
    (2450, "Consumer Cyclical"),  # mobile homes, furniture
    (2600, "Basic Materials"),  # paper
    (2650, "Consumer Cyclical"),  # packaging
    (2700, "Communication Services"),  # publishing
    (2750, "Industrials"),  # printing
    (2800, "Basic Materials"),  # chemicals
    (2833, "Healthcare"),  # drugs, diagnostics
    (2840, "Consumer Defensive"),  # soap, cosmetics
    (2850, "Basic Materials"),  # paint, farm chemicals
    (2900, "Energy"),  # refining
    (3000, "Consumer Cyclical"),  # rubber, shoes
    (3200, "Basic Materials"),  # glass, steel, metals
    (3400, "Industrials"),  # metal products, machinery
    (3533, "Energy"),  # oil field machinery
    (3534, "Industrials"),  # machinery
    (3570, "Technology"),  # computers
    (3580, "Industrials"),  # other machinery, electrical equipment
    (3630, "Consumer Cyclical"),  # household appliances
    (3640, "Industrials"),  # lighting, wiring
    (3650, "Technology"),  # electronics, chips
    (3690, "Industrials"),  # batteries
    (3710, "Consumer Cyclical"),  # cars
    (3720, "Industrials"),  # aircraft, ships, trains
    (3750, "Consumer Cyclical"),  # motorcycles
    (3760, "Industrials"),  # missiles, defence
    (3820, "Technology"),  # instruments
    (3826, "Healthcare"),  # laboratory instruments
    (3827, "Technology"),  # optical and other instruments
    (3840, "Healthcare"),  # medical devices
    (3860, "Technology"),  # photo equipment
    (3870, "Consumer Cyclical"),  # watches, toys, jewellery
    (4000, "Industrials"),  # transport
    (4600, "Energy"),  # pipelines
    (4700, "Consumer Cyclical"),  # travel
    (4730, "Industrials"),  # freight
    (4800, "Communication Services"),  # telecom, broadcasting
    (4900, "Utilities"),  # electricity
    (4922, "Energy"),  # gas pipelines
    (4924, "Utilities"),  # gas and water distribution
    (4950, "Industrials"),  # waste
    (4960, "Utilities"),  # steam
    (5000, "Industrials"),  # wholesale
    (5045, "Technology"),  # computer wholesale
    (5047, "Healthcare"),  # medical wholesale
    (5048, "Industrials"),  # wholesale
    (5122, "Healthcare"),  # drug wholesale
    (5123, "Industrials"),  # wholesale
    (5140, "Consumer Defensive"),  # food wholesale
    (5170, "Energy"),  # fuel wholesale
    (5180, "Consumer Defensive"),  # drinks wholesale
    (5190, "Industrials"),  # wholesale
    (5200, "Consumer Cyclical"),  # shops
    (5330, "Consumer Defensive"),  # general stores
    (5340, "Consumer Cyclical"),  # shops
    (5400, "Consumer Defensive"),  # food shops
    (5500, "Consumer Cyclical"),  # car, clothing shops, restaurants
    (5912, "Healthcare"),  # pharmacies
    (5913, "Consumer Cyclical"),  # shops
    (6000, "Financial Services"),  # banks, brokers, insurers
    (6324, "Healthcare"),  # health insurers
    (6325, "Financial Services"),  # insurers
    (6500, "Real Estate"),  # real estate
    (6700, "Financial Services"),  # blank checks, funds
    (6792, "Energy"),  # oil royalties
    (6793, "Financial Services"),  # investors
    (6798, "Real Estate"),  # REITs
    (6799, "Financial Services"),  # investors
    (7000, "Consumer Cyclical"),  # hotels, personal services
    (7310, "Communication Services"),  # advertising
    (7320, "Financial Services"),  # credit agencies
    (7330, "Industrials"),  # business services
    (7370, "Technology"),  # software, data
    (7380, "Industrials"),  # business services
    (7500, "Consumer Cyclical"),  # car rental, repairs
    (7800, "Communication Services"),  # films
    (7900, "Consumer Cyclical"),  # leisure
    (8000, "Healthcare"),  # care providers
    (8200, "Consumer Defensive"),  # education
    (8300, "Industrials"),  # other services
    (8731, "Healthcare"),  # research laboratories
    (8732, "Industrials"),  # consulting
)


def sector_of_industry(code: str | None) -> str:
    """Yahoo's sector for an SEC industry code, 'UNKNOWN' without one; it agrees with Yahoo for about five companies in six."""
    if not code or not code.isdigit() or int(code) < _INDUSTRIES[0][0]:
        return UNKNOWN
    return _INDUSTRIES[bisect_right(_INDUSTRIES, int(code), key=lambda row: row[0]) - 1][1]


class SectorProvider:
    """Provide sector classifications via yfinance, cached per instance.

    Known limitation: In backtesting mode, yfinance returns current (live)
    sector classification, not point-in-time data. Acceptable for a diagnostic.
    """

    def __init__(self, path: Path | None = None) -> None:
        """Create a provider; with `path` the sectors found are kept in that JSON file for the next run."""
        self._path = path
        self._cache: dict[str, str] = json.loads(path.read_text(encoding="utf-8")) if path is not None and path.exists() else {}

    def get_sector(self, symbol: str) -> str:
        """Return sector string or 'UNKNOWN'. Caches per instance."""
        if symbol in self._cache:
            return self._cache[symbol]
        sector = self._fetch_sector(symbol)
        self._cache[symbol] = sector
        if self._path is not None and sector != UNKNOWN:  # a failed request also ends as UNKNOWN: asked again next time
            atomic_write_json(self._path, {ticker: known for ticker, known in self._cache.items() if known != UNKNOWN}, log=ColorLogger(logger, "sectors"), what="sector list")
        return sector

    def get_sector_map(self, symbols: list[str]) -> dict[str, str]:
        """Bulk lookup returning {symbol: sector}."""
        return {sym: self.get_sector(sym) for sym in symbols}

    def _fetch_sector(self, symbol: str) -> str:
        try:
            import yfinance as yf

            ticker = yf.Ticker(symbol)
            info = ticker.info
            if info is None:
                return UNKNOWN
            sector = info.get("sector")
            if sector is None or not isinstance(sector, str) or not sector.strip():
                return UNKNOWN
            return sector.strip()
        except Exception:
            logger.debug("Failed to fetch sector for %s", symbol, exc_info=True)
            return UNKNOWN


class Sectors:
    """Sector of each company, in Yahoo's words.

    Yahoo knows nothing about a company that is gone, or answers for the ticker's new owner. "Unknown" would tell a backtest
    which companies will disappear, so those get the sector of their SEC industry code, under the same names.
    """

    def __init__(self, edgar: SecEdgarClient, yahoo: Callable[[str], str]) -> None:
        """Ask `yahoo` for a ticker's sector, 'UNKNOWN' when it has none."""
        self._edgar, self._yahoo = edgar, yahoo
        self._known: dict[tuple[str, str], str] = {}

    def get(self, symbol: str, cik: str | None, *, listed: bool, at: datetime) -> str:
        """Sector of the company `cik` that has the ticker at that time; `listed` when it still has it today."""
        if cik is None:  # none is known for many dead companies: Yahoo's answer for the living ones alone would tell them apart
            return UNKNOWN
        company = (symbol, cik)
        if company not in self._known:
            sector = self._yahoo(symbol) if listed else UNKNOWN
            self._known[company] = self._from_sec(cik, at) if sector == UNKNOWN else sector
        return self._known[company]

    def _from_sec(self, cik: str, at: datetime) -> str:
        try:
            return sector_of_industry(self._edgar.get_submissions_payload(cik, as_of=at).get("sic"))
        except FundamentalsError:
            return UNKNOWN
