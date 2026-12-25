"""Which company had a ticker on a past day, from the SEC's filing tables."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date
from typing import Any

import pytest

from trading_agent_strategies.common.all_stocks import sec_records
from trading_agent_strategies.common.all_stocks.listings import Listing
from trading_agent_strategies.common.all_stocks.sec_records import SecRecords

EXXON, NEW_EXXON = "0000000034", "0000000099"
MATCH, IAC = "0000000015", "0000000089"
HARRIS_MARK = "0000000007"


class _Edgar:
    """Filing tables with these filings: (company, day, name, ticker in the file name). Only IAC's name of today is asked for."""

    def __init__(self, *rows: tuple[str, str, str, str]) -> None:
        self.rows = rows

    def get_filers_table(self, year: int, quarter: int) -> str:
        chosen = [row for row in self.rows if (int(row[1][:4]), (int(row[1][4:6]) + 2) // 3) == (year, quarter)]
        return "\n".join(["cik\tname\tsic\tform\tfiled\tinstance", *(f"{int(cik)}\t{name}\t2911\t10-Q\t{day}\t{mark}-{day}.xml" for cik, day, name, mark in chosen)])

    def tickers_by_cik(self) -> dict[str, set[str]]:
        return {}

    def get_submissions_payload(self, cik: str) -> dict[str, Any]:
        return {"name": {IAC: "Match Group, Inc."}.get(cik, "SOMETHING ELSE")}


class _Foreign(_Edgar):
    """The same filings as foreign annual reports."""

    def get_filers_table(self, year: int, quarter: int) -> str:
        return super().get_filers_table(year, quarter).replace("10-Q", "40-F")


def _records(*rows: tuple[str, str, str, str], renames: Mapping[str, Sequence[tuple[str, date]]] | None = None, listings: Sequence[Listing] = ()) -> SecRecords:
    edgar: Any = _Edgar(*rows)
    return SecRecords(edgar, date(2020, 1, 1), date(2021, 12, 31), renames or {}, listings)


def _listing(ticker: str, cik: str | None) -> Listing:
    return Listing(ticker, ticker, ticker, cik, ticker, date(2019, 1, 2), date(2021, 12, 31))


EXXON_ROWS = ((EXXON, "20200505", "EXXON MOBIL CORP", "xom"), (EXXON, "20210505", "EXXON MOBIL CORP", "xom"), (NEW_EXXON, "20210805", "EXXONMOBIL HOLDINGS", "xom"))
MATCH_ROWS = ((MATCH, "20200508", "MATCH GROUP, INC.", "mtch"), (IAC, "20200511", "IAC/INTERACTIVECORP", "iac"), (IAC, "20200810", "MATCH GROUP, INC.", "mtch"))


@pytest.mark.parametrize(
    ("rows", "owner", "ticker", "day", "expected"),
    [
        pytest.param(EXXON_ROWS, NEW_EXXON, "XOM", date(2021, 7, 1), EXXON, id="the new SEC id has not filed yet: the one before it"),
        pytest.param(EXXON_ROWS, NEW_EXXON, "XOM", date(2021, 9, 1), NEW_EXXON, id="the new SEC id has filed"),
        pytest.param(EXXON_ROWS[:1], NEW_EXXON, "XOM", date(2021, 7, 1), NEW_EXXON, id="nobody filed under the ticker for a year"),
        pytest.param(MATCH_ROWS, IAC, "MTCH", date(2020, 6, 1), MATCH, id="the former parent took over the company, its name and its ticker"),
        pytest.param(MATCH_ROWS, IAC, "MTCH", date(2020, 9, 1), IAC, id="after the takeover"),
        pytest.param(
            ((HARRIS_MARK, "20200505", "II-VI INC", "iivi"), ("0000000021", "20200506", "COHERENT INC", "cohr")),
            HARRIS_MARK,
            "COHR",
            date(2020, 6, 1),
            HARRIS_MARK,
            id="the ticker of a company it bought",
        ),
        pytest.param(
            (("0000000005", "20200505", "PARENT", "xom"), ("0000000006", "20200506", "SUBSIDIARY", "xom")), NEW_EXXON, "XOM", date(2020, 6, 1), "0000000005", id="a parent and its subsidiary"
        ),
        pytest.param(EXXON_ROWS, None, "XOM", date(2021, 7, 1), None, id="unknown stays unknown"),
    ],
)
def test_the_company_behind_a_ticker_is_the_one_of_that_day(rows: tuple[tuple[str, str, str, str], ...], owner: str | None, ticker: str, day: date, expected: str | None) -> None:
    listing = _listing(ticker, owner)

    assert _records(*rows, listings=[listing]).company_id(listing, day) == expected


def test_the_mark_is_the_last_ticker_in_a_companys_files() -> None:
    records = _records(*MATCH_ROWS)

    assert (records.mark(IAC, date(2020, 6, 1)), records.mark(IAC, date(2020, 9, 1)), records.mark(EXXON, date(2020, 9, 1))) == ("IAC", "MTCH", None)


def test_the_company_before_is_never_one_with_its_own_listing_under_the_ticker() -> None:
    """A company new on the ticker has not filed yet, and the dead one before it has: they are two stocks."""
    new, dead = _listing("XOM", NEW_EXXON), _listing("XOM", EXXON)

    assert _records(*EXXON_ROWS, listings=[new, dead]).company_id(new, date(2021, 7, 1)) == NEW_EXXON


def test_the_company_is_looked_up_under_the_ticker_of_that_day() -> None:
    """HTA bought Healthcare Realty in 2022 and took its name and its ticker HR, but the prices of the years before are HTA's."""
    rows = (("0000000031", "20200505", "HEALTHCARE REALTY TRUST INC", "hr"), (IAC, "20200506", "HEALTHCARE TRUST OF AMERICA", "hta"))
    records = _records(*rows, renames={"HR": [("HTA", date(2021, 7, 21))]})

    assert records.company_id(_listing("HR", IAC), date(2020, 6, 1)) == IAC


def test_a_ticker_is_the_one_of_that_day() -> None:
    records = _records(renames={"XYZ": [("SQ", date(2021, 1, 21))]})

    assert [records.ticker(_listing("XYZ", MATCH), date(2021, 1, day)) for day in (20, 21)] == ["SQ", "XYZ"]


def test_before_alpaca_knows_renames_the_ticker_is_the_one_in_the_sec_files(monkeypatch: pytest.MonkeyPatch) -> None:
    records, listing = _records(*MATCH_ROWS[1:]), _listing("MTCH", IAC)
    assert records.ticker(listing, date(2020, 6, 1)) == "MTCH"

    monkeypatch.setattr(sec_records, "RENAMES_KNOWN_FROM", date(2020, 12, 1))

    assert [records.ticker(listing, date(2020, month, 1)) for month in (6, 9)] == ["IAC", "MTCH"]


def test_the_ticker_in_a_foreign_annual_report_is_not_taken_for_the_american_one() -> None:
    """Methanex files as `MX`, its ticker in Toronto: MX was another company in New York."""
    edgar: Any = _Foreign(("0000886977", "20180316", "METHANEX CORP", "mx"))
    records = SecRecords(edgar, date(2018, 1, 1), date(2018, 12, 31), {}, [])
    listing = Listing("MEOH", "MEOH", "MEOH", "0000886977", "MEOH", date(2016, 1, 4), date(2021, 12, 31))

    assert records.ticker(listing, date(2018, 6, 29)) == "MEOH"
    assert records.identified("0000886977", "MEOH", date(2018, 6, 29))
    assert records.name("0000886977", date(2018, 6, 29)) == "METHANEX CORP"


def test_a_reorganised_foreign_company_is_found_by_its_annual_report() -> None:
    """Sibanye was SBGL under another SEC id until February 2020: without it, its name and its news were missing."""
    old, new = "0001561694", "0001786909"
    edgar: Any = _Foreign((old, "20190409", "SIBANYE GOLD LTD", "sbgl"), (new, "20200428", "SIBANYE STILLWATER LTD", "sbsw"))
    listing = _listing("SBSW", new)
    records = SecRecords(edgar, date(2020, 1, 1), date(2020, 12, 31), {"SBSW": [("SBGL", date(2020, 2, 24))]}, [listing])

    assert [records.company_id(listing, day) for day in (date(2020, 2, 4), date(2020, 6, 2))] == [old, new]
    assert records.name(old, date(2020, 2, 4)) == "SIBANYE GOLD LTD"
