from __future__ import annotations

from datetime import date

from trading_agent_framework.brokers.alpaca.market_data import EndedSymbol
from trading_agent_framework.fundamentals.sec import Filer
from trading_agent_strategies.common.all_stocks.listings import Candidate, Listing, merge_candidates, owner_at

FILED = date(2022, 12, 7)
BIG = Filer("0000768835", "BIG LOTS INC", "BIG", "5331", FILED)


def test_a_company_that_disappeared_is_added_as_of_its_last_filing() -> None:
    later = Filer(BIG.cik, "BIG LOTS INC", "BIG", "5331", date(2024, 6, 12))

    result = merge_candidates(["AAPL"], {}, [later, BIG], [])

    assert result == [Candidate("AAPL", None, "AAPL", None), Candidate("BIG", BIG.cik, "BIG LOTS INC", date(2024, 6, 12))]
    assert [candidate.key for candidate in result] == ["AAPL", "BIG@2024-06-12"]


def test_a_company_that_changed_its_ticker_is_asked_for_under_each() -> None:
    """Pennsylvania REIT filed under PEI, then under PRET over the counter, where Alpaca has no bars."""
    renamed = Filer(BIG.cik, "BIG LOTS INC", "BIGL", "5331", date(2024, 6, 12))

    assert [candidate.key for candidate in merge_candidates([], {}, [renamed, BIG], [])] == ["BIG@2022-12-07", "BIGL@2024-06-12"]


def test_warrants_units_rights_and_preferred_shares_of_today_are_dropped() -> None:
    """Yahoo calls them equity. HUBCW, a warrant at $0.02, looks like a fallen stock that rises again."""
    today = ["HUBC", "RYAAY", "HUBCW", "HUBCZ", "AFJKU", "AFJKR", "AGNCP", "GOOGL", "FWONK", "BRK-B", "MKC-V"]

    assert [candidate.key for candidate in merge_candidates(today, {}, [], [])] == ["BRK-B", "FWONK", "GOOGL", "HUBC", "MKC-V", "RYAAY"]


def test_a_company_still_listed_is_not_added_under_an_old_ticker_or_another_share_class() -> None:
    ciks = {"0001326801": {"META"}, "0001067983": {"BRK-A", "BRK-B"}}
    filers = [Filer("0001326801", "FACEBOOK", "FB", "7370", FILED), Filer("0001067983", "BERKSHIRE", "BRKA", "6331", FILED)]

    result = merge_candidates(["META", "BRK-B"], ciks, filers, [])

    assert [(candidate.key, candidate.cik) for candidate in result] == [("BRK-B", "0001067983"), ("META", "0001326801")]


def test_a_company_left_only_over_the_counter_is_added() -> None:
    """The SEC's ticker list keeps BIGGQ after Big Lots left the exchange; today's stocks do not."""
    assert [candidate.key for candidate in merge_candidates([], {BIG.cik: {"BIGGQ"}}, [BIG], [])] == ["BIG@2022-12-07"]


def test_a_commodity_trust_is_dropped() -> None:
    assert merge_candidates([], {}, [Filer("0001383062", "INVESCO DB", "DBA", "6221", FILED)], []) == []


def test_a_ticker_reused_by_another_company_gives_both() -> None:
    old = Filer("0000886158", "BED BATH & BEYOND", "BBBY", "5700", FILED)

    result = merge_candidates(["BBBY"], {"0001130713": {"BBBY"}}, [old], [])

    assert [(candidate.key, candidate.cik) for candidate in result] == [("BBBY", "0001130713"), ("BBBY@2022-12-07", "0000886158")]


def test_a_ticker_whose_current_owner_is_unknown_is_not_doubled() -> None:
    old = Filer("0000886158", "BED BATH & BEYOND", "BBBY", "5700", FILED)

    assert [candidate.key for candidate in merge_candidates(["BBBY"], {}, [old], [])] == ["BBBY"]


def test_an_ended_symbol_missing_from_the_sec_file_is_added_a_week_before_its_end() -> None:
    ended = [EndedSymbol("FRC", date(2023, 5, 8), "merger")]

    assert merge_candidates([], {}, [], ended) == [Candidate("FRC", None, "FRC", date(2023, 5, 1))]


def test_an_ended_symbol_already_a_candidate_or_a_fund_or_only_renamed_adds_nothing() -> None:
    ended = [EndedSymbol("BIG", date(2024, 9, 10), "bankrupt_rename"), EndedSymbol("DBA", date(2024, 9, 10), "merger"), EndedSymbol("FB", date(2022, 6, 9), "rename")]
    fund = Filer("0001383062", "INVESCO DB", "DBA", "6221", FILED)

    assert [candidate.key for candidate in merge_candidates([], {}, [BIG, fund], ended)] == ["BIG@2022-12-07"]


def test_an_ended_symbol_whose_ticker_is_used_again_is_added() -> None:
    assert [candidate.key for candidate in merge_candidates(["LION"], {}, [], [EndedSymbol("LION", date(2023, 3, 8), "merger")])] == ["LION", "LION@2023-03-01"]


def test_the_owner_of_a_ticker_depends_on_the_date() -> None:
    first = Listing("BBBY@2022-12-07", "BBBY@2022-12-07", "BBBY", "1", "Bed Bath", date(2016, 1, 4), date(2023, 5, 2))
    second = Listing("BBBY", "BBBY", "BBBY", "2", "Beyond", date(2025, 8, 29), date(2026, 12, 21))
    listings = [second, first]

    assert owner_at(listings, date(2015, 12, 31)) is None
    assert owner_at(listings, date(2023, 1, 3)) == first
    assert owner_at(listings, date(2024, 6, 3)) == first
    assert owner_at(listings, date(2025, 8, 29)) == second


def test_companies_filing_under_one_ticker_in_the_same_month_are_one_candidate_of_unknown_company() -> None:
    """Alpaca has one price series for them, and the file name alone does not say whose it is."""
    bluebird = Filer("0001293971", "BLUEBIRD BIO, INC.", "BLUE", "2836", date(2025, 3, 27))
    foundry = Filer("0001846017", "BLUE FOUNDRY BANCORP", "BLUE", "6035", date(2025, 3, 4))
    earlier = Filer("0000000009", "BLUE OLD CORP", "BLUE", "1000", date(2022, 5, 2))

    found = merge_candidates([], {}, [bluebird, foundry, earlier], [])

    assert found == [Candidate("BLUE", "0000000009", "BLUE OLD CORP", date(2022, 5, 2)), Candidate("BLUE", None, "BLUE", date(2025, 3, 4))]


def test_ended_securities_that_are_not_stocks_are_dropped() -> None:
    """Alpaca also ends warrants, units, rights, preferred shares and mutual funds, and names some by CUSIP, which its bars refuse."""
    symbols = ["ATVI", "PTVCA", "LGF-B", "30283W112", "TMCWW", "AACBR", "AAC-U", "ZNAVIX", "FIFIX", "PLMNF", "APCA.WS", "CMA.PRB"]

    found = merge_candidates([], {}, [], [EndedSymbol(symbol, date(2023, 10, 13), "merger") for symbol in symbols])

    assert [candidate.ticker for candidate in found] == ["ATVI", "LGF-B", "PTVCA"]
