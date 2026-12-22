from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from tests.fakes import et

from trading_agent_framework.utils.errors import FundamentalsError
from trading_agent_strategies.common.sector_provider import SectorProvider, sector_of_industry
from trading_agent_strategies.diamonds.companies import Sectors

NOW = et(2025, 5, 8, 11)


class _Edgar:
    """Companies by their industry code."""

    def __init__(self, **codes: str) -> None:
        self.codes, self.asked = codes, 0

    def get_submissions_payload(self, cik: str, *, as_of: datetime) -> dict[str, Any]:
        self.asked += 1
        if cik not in self.codes:
            raise FundamentalsError(f"no company {cik}")
        return {"sic": self.codes[cik]}


def _sectors(edgar: _Edgar, **yahoo: str) -> Sectors:
    client: Any = edgar
    return Sectors(client, lambda symbol: yahoo.get(symbol, "UNKNOWN"))


def test_a_listed_company_has_the_sector_yahoo_gives_it() -> None:
    edgar = _Edgar(c1="7372")

    assert _sectors(edgar, AAA="Healthcare").get("AAA", "c1", listed=True, at=NOW) == "Healthcare"
    assert edgar.asked == 0


def test_a_company_that_is_gone_never_gets_the_sector_of_the_tickers_new_owner() -> None:
    sectors = _sectors(_Edgar(c1="7372"), AAA="Healthcare")

    assert sectors.get("AAA", "c1", listed=False, at=NOW) == "Technology"
    assert sectors.get("AAA", "c2", listed=True, at=NOW) == "Healthcare"


def test_the_industry_code_replaces_a_sector_yahoo_does_not_know() -> None:
    edgar = _Edgar(c1="2836")
    sectors = _sectors(edgar)

    assert [sectors.get("AAA", "c1", listed=True, at=NOW) for _ in range(2)] == ["Healthcare"] * 2
    assert edgar.asked == 1
    assert sectors.get("BBB", "c9", listed=True, at=NOW) == "UNKNOWN"


@pytest.mark.parametrize("listed", [True, False])
def test_without_an_sec_number_the_sector_is_unknown_for_the_living_and_the_dead(listed: bool) -> None:
    assert _sectors(_Edgar(), AAA="Healthcare").get("AAA", None, listed=listed, at=NOW) == "UNKNOWN"


@pytest.mark.parametrize(
    ("code", "sector"),
    [
        ("1311", "Energy"), ("3533", "Energy"), ("4922", "Energy"), ("4911", "Utilities"), ("2834", "Healthcare"), ("6324", "Healthcare"), ("3674", "Technology"),
        ("7372", "Technology"), ("6022", "Financial Services"), ("6798", "Real Estate"), ("5812", "Consumer Cyclical"), ("5411", "Consumer Defensive"),
        ("4813", "Communication Services"), ("3728", "Industrials"), ("1040", "Basic Materials"), ("0000", "UNKNOWN"), ("", "UNKNOWN"), (None, "UNKNOWN"),
    ],
)  # fmt: skip
def test_industry_codes_become_yahoos_sectors(code: str | None, sector: str) -> None:
    assert sector_of_industry(code) == sector


def test_sectors_are_kept_for_the_next_run_but_not_a_failed_answer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[str] = []

    def fetch(provider: SectorProvider, symbol: str) -> str:
        asked.append(symbol)
        return "Energy" if symbol == "AAA" else "UNKNOWN"

    monkeypatch.setattr(SectorProvider, "_fetch_sector", fetch)
    for _ in range(2):
        provider = SectorProvider(tmp_path / "cache" / "sectors.json")
        assert (provider.get_sector("BBB"), provider.get_sector("AAA")) == ("UNKNOWN", "Energy")

    assert asked == ["BBB", "AAA", "BBB"]
