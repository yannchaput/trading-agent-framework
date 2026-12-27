from __future__ import annotations

from datetime import UTC, date, datetime

import pytest

from trading_agent_framework.fundamentals import sec
from trading_agent_framework.utils.clock import MARKET_TZ

_TICKERS_PAYLOAD = {
    "0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."},
    "1": {"cik_str": 789019, "ticker": "MSFT", "title": "Microsoft Corp"},
}


def test_parse_company_tickers_finds_the_cik_case_insensitively() -> None:
    assert sec.parse_company_tickers(_TICKERS_PAYLOAD, "aapl") == "0000320193"


def test_parse_company_tickers_raises_for_an_unknown_ticker() -> None:
    with pytest.raises(ValueError, match="ZZZZ"):
        sec.parse_company_tickers(_TICKERS_PAYLOAD, "ZZZZ")


def _facts(tag: str, *rows: dict[str, object]) -> dict[str, object]:
    return {tag: {"units": {"USD": list(rows)}}}


def test_filter_facts_as_of_excludes_post_cutoff_facts() -> None:
    facts = _facts(
        "NetIncomeLoss",
        {"val": 100, "filed": "2026-01-01", "form": "10-K", "accn": "a1"},
        {"val": 200, "filed": "2026-06-01", "form": "10-K", "accn": "a2"},
    )
    as_of = datetime(2026, 3, 1, tzinfo=UTC)

    candidates = sec.filter_facts_as_of(facts, ["NetIncomeLoss"], as_of)

    assert [c["value"] for c in candidates] == [100]


@pytest.mark.parametrize(
    ("value", "known"),
    [
        ("2025-05-07", True),
        ("2025-05-08", False),  # most reports are filed after the close of that day
        ("2025-05-09", False),
        (None, False),
        ("2025-05-08T14:59:00Z", True),
        ("2025-05-08T15:01:00Z", False),
    ],
)
def test_a_filing_date_counts_from_the_next_day_and_a_time_from_that_time(value: str | None, known: bool) -> None:
    assert sec.known_at(value, datetime(2025, 5, 8, 11, tzinfo=MARKET_TZ)) is known


def test_a_statement_hides_the_figures_filed_the_same_day() -> None:
    row = {"val": 7, "filed": "2025-05-08", "form": "10-Q", "accn": "a", "start": "2025-01-01", "end": "2025-03-31"}
    payload = {"facts": {"us-gaap": _facts("Revenues", row)}}

    assert "revenue" not in sec.income_statement(payload, as_of=datetime(2025, 5, 8, 11, tzinfo=MARKET_TZ))
    assert sec.income_statement(payload, as_of=datetime(2025, 5, 9, 11, tzinfo=MARKET_TZ))["revenue"]["value"] == 7


def test_total_debt_hides_the_row_filed_the_same_day() -> None:
    gaap = _facts("DebtLongtermAndShorttermCombinedAmount", {"val": 9, "filed": "2025-05-08", "form": "10-Q", "accn": "a", "end": "2025-03-31"})

    assert sec.total_debt(gaap, end="2025-03-31", as_of=datetime(2025, 5, 8, 11, tzinfo=MARKET_TZ)) is None
    found = sec.total_debt(gaap, end="2025-03-31", as_of=datetime(2025, 5, 9, 11, tzinfo=MARKET_TZ))
    assert found is not None
    assert found["value"] == 9


def test_filter_facts_as_of_prefers_10k_then_most_recent() -> None:
    facts = _facts(
        "NetIncomeLoss",
        {"val": 50, "filed": "2026-01-01", "form": "8-K", "accn": "a1"},
        {"val": 60, "filed": "2026-01-01", "form": "10-K", "accn": "a2"},
    )
    as_of = datetime(2026, 6, 1, tzinfo=UTC)

    candidates = sec.filter_facts_as_of(facts, ["NetIncomeLoss"], as_of)
    fact = sec.latest_fact(candidates)

    assert fact is not None
    assert fact["value"] == 60


def test_latest_fact_of_no_candidates_is_none() -> None:
    assert sec.latest_fact([]) is None


def test_compact_company_facts_orders_priority_tags_first_and_caps_at_max_facts() -> None:
    payload = {
        "facts": {
            "us-gaap": {
                "NetIncomeLoss": {"units": {"USD": [{"val": 10, "filed": "2026-01-01", "form": "10-K"}]}},
                "ZzzCustomTag": {"units": {"USD": [{"val": 1, "filed": "2026-01-01", "form": "10-K"}]}},
                "Assets": {"units": {"USD": [{"val": 20, "filed": "2026-01-01", "form": "10-K"}]}},
            }
        }
    }
    as_of = datetime(2026, 6, 1, tzinfo=UTC)

    result = sec.compact_company_facts(payload, as_of=as_of, max_facts=2)

    assert result["fact_count"] == 2
    assert result["truncated"] is True
    assert set(result["facts"]) <= {"NetIncomeLoss", "Assets", "ZzzCustomTag"}


def test_statement_values_omits_a_field_whose_only_candidate_mismatches_the_anchor_period() -> None:
    payload = {
        "facts": {
            "us-gaap": {
                "NetIncomeLoss": {"units": {"USD": [{"val": 10, "filed": "2026-01-01", "form": "10-K", "end": "2025-12-31", "accn": "a1"}]}},
                "GrossProfit": {"units": {"USD": [{"val": 99, "filed": "2026-01-01", "form": "10-K", "end": "2024-12-31", "accn": "a2"}]}},
            }
        }
    }
    as_of = datetime(2026, 6, 1, tzinfo=UTC)

    values = sec.statement_values(payload, {"net_income": ["NetIncomeLoss"], "gross_profit": ["GrossProfit"]}, as_of=as_of)

    # anchor is whichever candidate sorts first (NetIncomeLoss, filed/end used as sort keys);
    # gross_profit's different `end` means it can't match that anchor and is omitted.
    assert "net_income" in values
    assert "gross_profit" not in values


def test_parse_filings_filters_by_form_and_as_of() -> None:
    submissions = {
        "filings": {
            "recent": {
                "form": ["10-K", "8-K", "10-K"],
                "accessionNumber": ["0000320193-26-000001", "0000320193-26-000002", "0000320193-26-000003"],
                "filingDate": ["2026-01-01", "2026-02-01", "2026-12-01"],
                "reportDate": ["2025-12-31", "2026-01-31", "2026-11-30"],
                "acceptanceDateTime": ["2026-01-01T20:00:00Z", "2026-02-01T20:00:00Z", "2026-12-01T20:00:00Z"],
                "primaryDocument": ["aapl-10k.htm", "aapl-8k.htm", "aapl-10k2.htm"],
            }
        }
    }
    as_of = datetime(2026, 6, 1, tzinfo=UTC)

    rows = sec.parse_filings(submissions, cik="0000320193", as_of=as_of, form="10-K", limit=10)

    assert [row["accession_number"] for row in rows] == ["0000320193-26-000001"]
    assert rows[0]["document_url"] == sec.filing_url("0000320193", "0000320193-26-000001", "aapl-10k.htm")


def test_parse_filings_respects_the_limit() -> None:
    submissions = {
        "filings": {
            "recent": {
                "form": ["10-Q", "10-Q", "10-Q"],
                "accessionNumber": ["a1", "a2", "a3"],
                "filingDate": ["2026-01-01", "2026-02-01", "2026-03-01"],
                "reportDate": [None, None, None],
                "acceptanceDateTime": ["2026-01-01T20:00:00Z", "2026-02-01T20:00:00Z", "2026-03-01T20:00:00Z"],
                "primaryDocument": ["d1.htm", "d2.htm", "d3.htm"],
            }
        }
    }
    as_of = datetime(2026, 6, 1, tzinfo=UTC)

    rows = sec.parse_filings(submissions, cik="1", as_of=as_of, limit=2)

    assert len(rows) == 2


def test_filing_url_strips_dashes_and_leading_zeros() -> None:
    url = sec.filing_url("0000320193", "0000320193-26-000001", "aapl-10k.htm")
    assert url == "https://www.sec.gov/Archives/edgar/data/320193/000032019326000001/aapl-10k.htm"


def test_strip_html_removes_tags_and_collapses_whitespace() -> None:
    raw = "<html><body><p>Hello &amp; welcome</p><script>bad()</script></body></html>"
    assert sec.strip_html(raw) == "Hello & welcome"


@pytest.mark.parametrize(
    "block",
    [
        "<script>bad()</script >",
        "<script>bad()</script foo=bar>",
        "<SCRIPT type='x'>bad()</SCRIPT >",
        "<style>.a{color:red}</style >",
        "<style>.a{color:red}</style foo>",
    ],
)
def test_strip_html_drops_script_and_style_with_loose_end_tags(block: str) -> None:
    """HTML allows whitespace and junk inside an end tag (`</script >`); the body must not leak into the text."""
    assert sec.strip_html(f"<p>Hello</p>{block}<p>World</p>") == "Hello\nWorld"


def test_strip_html_keeps_text_of_tags_that_only_start_with_script() -> None:
    assert sec.strip_html("<p>Hi</p><scripts>keep</scripts>") == "Hi\nkeep"


# --- IFRS filers (20-F / 40-F): the `ifrs-full` taxonomy ---------------------------------------------------------
# Shapes follow real company-facts payloads: Kinross (40-F) tags revenue `RevenueFromContractsWithCustomers`, UMC reports
# in TWD and USD, and Celestica / SSR Mining carry both taxonomies because they changed reporting framework.


def _row(val: object, filed: str, end: str, form: str = "20-F", accn: str = "a1") -> dict[str, object]:
    return {"val": val, "filed": filed, "end": end, "form": form, "accn": accn}


def _ifrs_payload() -> dict[str, object]:
    return {
        "facts": {
            "dei": {},
            "ifrs-full": {
                "RevenueFromContractsWithCustomers": {"units": {"EUR": [_row(7_051, "2026-03-26", "2025-12-31")]}},
                "ProfitLossFromOperatingActivities": {"units": {"EUR": [_row(3_277, "2026-03-26", "2025-12-31")]}},
                "ProfitLossAttributableToOwnersOfParent": {"units": {"EUR": [_row(2_390, "2026-03-26", "2025-12-31")]}},
                "BasicEarningsLossPerShare": {"units": {"EUR/shares": [_row(1.96, "2026-03-26", "2025-12-31")]}},
                "Assets": {"units": {"EUR": [_row(12_411, "2026-03-26", "2025-12-31")]}},
                "EquityAttributableToOwnersOfParent": {"units": {"EUR": [_row(8_576, "2026-03-26", "2025-12-31")]}},
                "Borrowings": {"units": {"EUR": [_row(738, "2026-03-26", "2025-12-31")]}},
            },
        }
    }


_AS_OF = datetime(2026, 6, 1, tzinfo=UTC)


def test_an_ifrs_filers_income_statement_is_read_from_the_ifrs_full_taxonomy() -> None:
    values = sec.statement_values(_ifrs_payload(), sec.INCOME_STATEMENT_TAGS, as_of=_AS_OF, ifrs_tag_map=sec.IFRS_INCOME_STATEMENT_TAGS)

    assert values["revenue"]["value"] == 7_051 and values["revenue"]["unit"] == "EUR"
    assert values["operating_income"]["value"] == 3_277
    assert values["net_income"]["value"] == 2_390
    assert values["eps_basic"]["value"] == 1.96 and values["eps_basic"]["unit"] == "EUR/shares"


def test_an_ifrs_filers_balance_sheet_is_read_from_the_ifrs_full_taxonomy() -> None:
    values = sec.statement_values(_ifrs_payload(), sec.BALANCE_SHEET_TAGS, as_of=_AS_OF, ifrs_tag_map=sec.IFRS_BALANCE_SHEET_TAGS)

    assert values["assets"]["value"] == 12_411
    assert values["equity"]["value"] == 8_576
    assert values["debt"]["value"] == 738


def test_without_an_ifrs_tag_map_statement_values_reads_us_gaap_only() -> None:
    """The default keeps every existing caller exactly as it was."""
    assert sec.statement_values(_ifrs_payload(), sec.INCOME_STATEMENT_TAGS, as_of=_AS_OF) == {}


def test_an_ifrs_tag_map_changes_nothing_for_a_us_gaap_filer() -> None:
    payload = {
        "facts": {
            "us-gaap": {
                "Revenues": {"units": {"USD": [_row(500, "2026-02-01", "2025-12-31", "10-K")]}},
                "NetIncomeLoss": {"units": {"USD": [_row(40, "2026-02-01", "2025-12-31", "10-K")]}},
            }
        }
    }

    plain = sec.statement_values(payload, sec.INCOME_STATEMENT_TAGS, as_of=_AS_OF)
    with_ifrs = sec.statement_values(payload, sec.INCOME_STATEMENT_TAGS, as_of=_AS_OF, ifrs_tag_map=sec.IFRS_INCOME_STATEMENT_TAGS)

    assert plain == with_ifrs and plain["revenue"]["value"] == 500


def _both_taxonomies() -> dict[str, object]:
    """A filer that reported under IFRS until its 2024-03 20-F and under US GAAP since (Celestica's shape)."""
    return {
        "facts": {
            "ifrs-full": {"Assets": {"units": {"USD": [_row(5_890, "2024-03-11", "2023-12-31", accn="old")]}}},
            "us-gaap": {"Assets": {"units": {"USD": [_row(6_700, "2026-02-05", "2025-12-31", "10-K", accn="new")]}}},
        }
    }


def test_when_a_filer_has_both_taxonomies_the_most_recently_filed_fact_wins() -> None:
    values = sec.statement_values(_both_taxonomies(), sec.BALANCE_SHEET_TAGS, as_of=_AS_OF, ifrs_tag_map=sec.IFRS_BALANCE_SHEET_TAGS)

    assert values["assets"]["value"] == 6_700


def test_ifrs_facts_are_filtered_by_as_of_like_us_gaap_facts() -> None:
    """No look-ahead: a backtest dated before the switch must see the IFRS figure, not the later US GAAP one."""
    values = sec.statement_values(_both_taxonomies(), sec.BALANCE_SHEET_TAGS, as_of=datetime(2025, 1, 1, tzinfo=UTC), ifrs_tag_map=sec.IFRS_BALANCE_SHEET_TAGS)

    assert values["assets"]["value"] == 5_890


def test_the_same_tag_name_in_both_taxonomies_is_never_read_from_the_wrong_one() -> None:
    """`Assets` exists in us-gaap and ifrs-full: a us-gaap tag map must not pick up the ifrs-full fact on its own."""
    payload = {"facts": {"ifrs-full": {"Assets": {"units": {"USD": [_row(1, "2026-03-01", "2025-12-31")]}}}}}

    assert sec.statement_values(payload, sec.BALANCE_SHEET_TAGS, as_of=_AS_OF) == {}


def test_compact_company_facts_includes_an_ifrs_filers_facts_marked_with_their_taxonomy() -> None:
    result = sec.compact_company_facts(_ifrs_payload(), as_of=_AS_OF)

    assert result["fact_count"] == 7
    assert result["facts"]["RevenueFromContractsWithCustomers"] == {"value": 7_051, "unit": "EUR", "filed": "2026-03-26", "form": "20-F", "taxonomy": "ifrs-full"}


def test_compact_company_facts_for_a_us_gaap_filer_has_no_taxonomy_key() -> None:
    payload = {"facts": {"us-gaap": {"NetIncomeLoss": {"units": {"USD": [{"val": 10, "filed": "2026-01-01", "form": "10-K"}]}}}}}

    result = sec.compact_company_facts(payload, as_of=_AS_OF)

    assert result["facts"]["NetIncomeLoss"] == {"value": 10, "unit": "USD", "filed": "2026-01-01", "form": "10-K"}


def test_compact_company_facts_keeps_the_newer_fact_when_both_taxonomies_use_a_tag_name() -> None:
    result = sec.compact_company_facts(_both_taxonomies(), as_of=_AS_OF)

    assert result["facts"]["Assets"]["value"] == 6_700 and "taxonomy" not in result["facts"]["Assets"]


# --- total debt and cash flow: one definition for the agent tools and bill_ackman's screen ---------------------------

_ANNUAL = frozenset({"10-K", "10-K/A"})


def _usd(*rows: dict[str, object]) -> dict[str, object]:
    return {"units": {"USD": list(rows)}}


def test_total_debt_sources_follow_the_order_of_preference() -> None:
    year_end = {"end": "2025-12-31", "filed": "2026-02-01", "form": "10-K"}
    gaap = {
        "LongTermDebt": _usd({"val": 900, **year_end}),
        "LongTermDebtNoncurrent": _usd({"val": 700, **year_end}),
        "LongTermDebtCurrent": _usd({"val": 200, **year_end}),
        "DebtLongtermAndShorttermCombinedAmount": _usd({"val": 950, **year_end}),
    }

    sources = sec.total_debt_sources(gaap, _ANNUAL)

    assert [rows[0]["value"] if rows else None for rows in sources] == [900, None, 900, None, 950]
    assert sources[0][0] == {"end": "2025-12-31", "value": 900, "filed": "2026-02-01"}


def test_a_noncurrent_debt_without_its_current_part_counts_the_current_part_as_zero() -> None:
    gaap = {"LongTermDebtNoncurrent": _usd({"val": 700, "end": "2025-12-31", "filed": "2026-02-01", "form": "10-K"})}

    assert sec.total_debt_sources(gaap, _ANNUAL)[2] == [{"end": "2025-12-31", "value": 700, "filed": "2026-02-01"}]


def test_total_debt_sources_read_only_the_forms_asked_for() -> None:
    gaap = {"LongTermDebt": _usd({"val": 900, "end": "2026-03-31", "filed": "2026-05-01", "form": "10-Q"})}

    assert sec.total_debt_sources(gaap, _ANNUAL)[0] == []
    assert sec.total_debt_sources(gaap, frozenset({"10-Q"}))[0] == [{"end": "2026-03-31", "value": 900, "filed": "2026-05-01"}]


# --- statement periods and the prior year -------------------------------------------------------------------------


def _flow(val: object, start: str, end: str, filed: str = "2026-05-01", form: str = "10-Q", accn: str = "q1") -> dict[str, object]:
    return {"val": val, "start": start, "end": end, "filed": filed, "form": form, "accn": accn}


def test_a_value_carries_its_period_and_the_same_quarter_a_year_earlier() -> None:
    payload = {"facts": {"us-gaap": {"Revenues": _usd(_flow(120, "2026-01-01", "2026-03-31"), _flow(100, "2025-01-01", "2025-03-31"))}}}

    values = sec.statement_values(payload, {"revenue": ["Revenues"]}, as_of=_AS_OF)

    assert values["revenue"] == {
        "value": 120,
        "unit": "USD",
        "filed": "2026-05-01",
        "form": "10-Q",
        "start": "2026-01-01",
        "end": "2026-03-31",
        "prior_year": {"value": 100, "start": "2025-01-01", "end": "2025-03-31"},
    }


def test_a_quarter_is_never_compared_with_a_year_to_date_figure() -> None:
    """A 10-Q tags a 3-month and a 9-month figure ending the same day: each has its own prior year."""
    payload = {
        "facts": {
            "us-gaap": {
                "Revenues": _usd(
                    _flow(120, "2025-07-01", "2025-09-30", filed="2025-11-01"),
                    _flow(330, "2025-01-01", "2025-09-30", filed="2025-11-01"),
                    _flow(270, "2024-01-01", "2024-09-30", filed="2025-11-01"),  # only the 9-month prior year is reported
                )
            }
        }
    }

    values = sec.statement_values(payload, {"revenue": ["Revenues"]}, as_of=_AS_OF)

    assert values["revenue"]["value"] == 120 and values["revenue"]["start"] == "2025-07-01"
    assert "prior_year" not in values["revenue"]  # 270 covers nine months, not three


def test_a_balance_compares_with_the_balance_a_year_earlier() -> None:
    k1 = {"filed": "2026-02-01", "form": "10-K", "accn": "k1"}
    payload = {"facts": {"us-gaap": {"Assets": _usd({"val": 50, "end": "2025-12-31", **k1}, {"val": 40, "end": "2024-12-31", **k1})}}}

    values = sec.statement_values(payload, {"assets": ["Assets"]}, as_of=_AS_OF)

    assert values["assets"] == {"value": 50, "unit": "USD", "filed": "2026-02-01", "form": "10-K", "end": "2025-12-31", "prior_year": {"value": 40, "end": "2024-12-31"}}


def test_the_prior_year_is_point_in_time() -> None:
    """No look-ahead: a prior-year figure first filed after `as_of` (a later restatement) is not read."""
    payload = {"facts": {"us-gaap": {"Revenues": _usd(_flow(120, "2026-01-01", "2026-03-31"), _flow(100, "2025-01-01", "2025-03-31", filed="2026-07-01", accn="later"))}}}

    values = sec.statement_values(payload, {"revenue": ["Revenues"]}, as_of=_AS_OF)

    assert "prior_year" not in values["revenue"]


# --- the agent statements: total debt, cash flow, staleness -------------------------------------------------------


def _q(val: object, end: str = "2026-03-31", filed: str = "2026-05-01", accn: str = "q1") -> dict[str, object]:
    return {"val": val, "end": end, "filed": filed, "form": "10-Q", "accn": accn}


def test_the_balance_sheets_debt_is_total_debt_not_the_current_portion() -> None:
    """VSXY's shape: the agent tool used to show $4M (the current portion) against $3.93B of liabilities."""
    payload = {"facts": {"us-gaap": {"Liabilities": _usd(_q(3_930)), "LongTermDebtCurrent": _usd(_q(4)), "LongTermDebtNoncurrent": _usd(_q(1_200))}}}

    values = sec.balance_sheet(payload, as_of=_AS_OF)

    assert values["debt"] == {"value": 1_204, "unit": "USD", "filed": "2026-05-01", "end": "2026-03-31"}
    assert values["liabilities"]["value"] == 3_930


def test_total_debt_carries_the_balance_a_year_earlier() -> None:
    payload = {"facts": {"us-gaap": {"Assets": _usd(_q(9_000)), "LongTermDebt": _usd(_q(900), _q(800, end="2025-03-31", filed="2025-05-01", accn="q0"))}}}

    assert sec.balance_sheet(payload, as_of=_AS_OF)["debt"]["prior_year"] == {"value": 800, "end": "2025-03-31"}


def test_an_ifrs_filers_debt_is_still_its_borrowings() -> None:
    assert sec.balance_sheet(_ifrs_payload(), as_of=_AS_OF)["debt"]["value"] == 738


def test_a_company_without_a_debt_figure_has_no_debt_field() -> None:
    assert "debt" not in sec.balance_sheet({"facts": {"us-gaap": {"Assets": _usd(_q(9_000))}}}, as_of=_AS_OF)


def test_long_term_investments_are_read_once_from_the_securities_tag_first() -> None:
    """Global Blood Therapeutics tags the same bonds; two tags at one date are two names for the holding, never a sum."""
    tags = {"AssetsCurrent": _usd(_q(150)), "LongTermInvestments": _usd(_q(60)), "AvailableForSaleSecuritiesNoncurrent": _usd(_q(50))}

    assert sec.balance_sheet({"facts": {"us-gaap": tags}}, as_of=_AS_OF)["long_term_investments"]["value"] == 50
    del tags["AvailableForSaleSecuritiesNoncurrent"]
    assert sec.balance_sheet({"facts": {"us-gaap": tags}}, as_of=_AS_OF)["long_term_investments"]["value"] == 60


def test_long_term_investments_of_an_older_balance_sheet_are_left_out() -> None:
    older = _q(50, end="2025-12-31", filed="2026-02-01", accn="k1")
    payload = {"facts": {"us-gaap": {"Assets": _usd(_q(200)), "AssetsCurrent": _usd(_q(150)), "MarketableSecuritiesNoncurrent": _usd(older)}}}

    assert "long_term_investments" not in sec.balance_sheet(payload, as_of=_AS_OF)


def test_the_income_statement_adds_cash_flow_and_free_cash_flow() -> None:
    year = {"start": "2025-01-01", "end": "2025-12-31", "filed": "2026-02-01", "form": "10-K", "accn": "k1"}
    before = {"start": "2024-01-01", "end": "2024-12-31", "filed": "2026-02-01", "form": "10-K", "accn": "k1"}
    payload = {
        "facts": {
            "us-gaap": {
                "Revenues": _usd({"val": 1_000, **year}),
                "NetCashProvidedByUsedInOperatingActivities": _usd({"val": 300, **year}, {"val": 250, **before}),
                "PaymentsToAcquirePropertyPlantAndEquipment": _usd({"val": 100, **year}, {"val": 90, **before}),
            }
        }
    }

    values = sec.income_statement(payload, as_of=_AS_OF)

    assert values["operating_cash_flow"]["value"] == 300 and values["capex"]["value"] == 100
    assert values["free_cash_flow"] == {
        "value": 200,
        "unit": "USD",
        "start": "2025-01-01",
        "end": "2025-12-31",
        "prior_year": {"value": 160, "start": "2024-01-01", "end": "2024-12-31"},
    }


def test_free_cash_flow_needs_both_figures_over_the_same_period() -> None:
    year = {"start": "2025-01-01", "end": "2025-12-31", "filed": "2026-02-01", "form": "10-K", "accn": "k1"}
    payload = {"facts": {"us-gaap": {"NetCashProvidedByUsedInOperatingActivities": _usd({"val": 300, **year})}}}

    assert "free_cash_flow" not in sec.income_statement(payload, as_of=_AS_OF)


def test_an_ifrs_filers_cash_flow_is_read_from_the_ifrs_full_taxonomy() -> None:
    year = {"start": "2025-01-01", "end": "2025-12-31", "filed": "2026-03-26", "form": "20-F", "accn": "a1"}
    payload = {
        "facts": {
            "ifrs-full": {
                "CashFlowsFromUsedInOperatingActivities": {"units": {"EUR": [{"val": 500, **year}]}},
                "PurchaseOfPropertyPlantAndEquipmentClassifiedAsInvestingActivities": {"units": {"EUR": [{"val": 120, **year}]}},
            }
        }
    }

    values = sec.income_statement(payload, as_of=_AS_OF)

    assert values["free_cash_flow"]["value"] == 380 and values["free_cash_flow"]["unit"] == "EUR"


def test_a_statement_whose_newest_period_ended_over_18_months_ago_is_stale() -> None:
    """Ticker B (2026-02-17) returned 2011 figures, and the bear called the company's data 'unknowable'."""
    old = {"facts": {"us-gaap": {"Assets": _usd({"val": 1, "end": "2011-03-31", "filed": "2011-04-05", "form": "10-K", "accn": "o"})}}}
    fresh = {"facts": {"us-gaap": {"Assets": _usd(_q(1))}}}

    assert sec.is_stale_statement(sec.balance_sheet(old, as_of=_AS_OF), as_of=_AS_OF)
    assert not sec.is_stale_statement(sec.balance_sheet(fresh, as_of=_AS_OF), as_of=_AS_OF)
    assert not sec.is_stale_statement({}, as_of=_AS_OF)


# --- total debt for 20-F / 40-F filers and non-USD reporters ------------------------------------------------------


def _in(unit: str, *rows: dict[str, object]) -> dict[str, object]:
    return {"units": {unit: list(rows)}}


def _annual_report(val: object, form: str, end: str = "2025-12-31", filed: str = "2026-03-01", accn: str = "a1") -> dict[str, object]:
    return {"val": val, "end": end, "filed": filed, "form": form, "accn": accn}


def test_a_us_gaap_filer_of_a_20f_still_has_debt() -> None:
    """Nebius's shape: us-gaap debt facts exist only under 20-F; the statement used to drop the debt field."""
    payload = {"facts": {"us-gaap": {"Assets": _usd(_annual_report(9_000, "20-F")), "LongTermDebt": _usd(_annual_report(2_400, "20-F"))}}}

    assert sec.balance_sheet(payload, as_of=_AS_OF)["debt"] == {"value": 2_400, "unit": "USD", "filed": "2026-03-01", "end": "2025-12-31"}


def test_a_40f_filers_debt_is_read_too() -> None:
    payload = {"facts": {"us-gaap": {"Assets": _usd(_annual_report(9_000, "40-F")), "LongTermDebt": _usd(_annual_report(700, "40-F"))}}}

    assert sec.balance_sheet(payload, as_of=_AS_OF)["debt"]["value"] == 700


def test_a_non_usd_reporters_debt_carries_its_currency() -> None:
    """Hesai's shape: assets and debt both in CNY; the debt is read in that unit, never converted or dropped."""
    payload = {"facts": {"us-gaap": {"Assets": _in("CNY", _annual_report(9_000, "20-F")), "LongTermDebt": _in("CNY", _annual_report(116, "20-F"))}}}

    values = sec.balance_sheet(payload, as_of=_AS_OF)

    assert values["assets"]["unit"] == "CNY"
    assert values["debt"] == {"value": 116, "unit": "CNY", "filed": "2026-03-01", "end": "2025-12-31"}


def test_debt_in_another_currency_than_the_statements_is_not_mixed_in() -> None:
    payload = {"facts": {"us-gaap": {"Assets": _usd(_annual_report(9_000, "10-K")), "LongTermDebt": _in("CNY", _annual_report(116, "10-K"))}}}

    assert "debt" not in sec.balance_sheet(payload, as_of=_AS_OF)


def test_a_10k_filers_debt_still_resolves_in_usd() -> None:
    payload = {"facts": {"us-gaap": {"Assets": _usd(_annual_report(9_000, "10-K")), "LongTermDebt": _usd(_annual_report(2_400, "10-K"))}}}

    assert sec.balance_sheet(payload, as_of=_AS_OF)["debt"]["unit"] == "USD"


def test_the_screens_total_debt_sources_stay_usd_only() -> None:
    gaap = {"LongTermDebt": _in("CNY", _annual_report(116, "10-K")), "LongTermDebtNoncurrent": _in("CNY", _annual_report(50, "10-K"))}

    assert sec.total_debt_sources(gaap, _ANNUAL) == [[], [], [], [], []]
    assert sec.total_debt_sources(gaap, _ANNUAL, unit="CNY")[0] == [{"end": "2025-12-31", "value": 116, "filed": "2026-03-01"}]


def test_revenue_tagged_including_assessed_tax_is_read() -> None:
    # Hecla (HL) and Lumentum (LITE) tag revenue only as RevenueFromContractWithCustomerIncludingAssessedTax: without it
    # the income statement had operating income but no revenue, so no growth and no margin.
    payload = {
        "facts": {
            "us-gaap": {
                **_facts(
                    "RevenueFromContractWithCustomerIncludingAssessedTax",
                    _flow(1_423_019_000, "2025-01-01", "2025-12-31", "2026-02-17", "10-K", "a26"),
                    _flow(930_000_000, "2024-01-01", "2024-12-31", "2026-02-17", "10-K", "a26"),
                ),
                **_facts("OperatingIncomeLoss", _flow(514_795_000, "2025-01-01", "2025-12-31", "2026-02-17", "10-K", "a26")),
            }
        }
    }

    values = sec.income_statement(payload, as_of=datetime(2026, 3, 1, tzinfo=UTC))

    assert values["revenue"]["value"] == 1_423_019_000
    assert values["revenue"]["prior_year"]["value"] == 930_000_000


def test_a_filer_tagging_revenue_both_ways_keeps_the_net_figure() -> None:
    # Within one filing and period, the tag order decides: the net-of-tax ASC 606 tag stays ahead of the gross one.
    payload = {
        "facts": {
            "us-gaap": {
                **_facts("RevenueFromContractWithCustomerExcludingAssessedTax", _flow(100, "2025-01-01", "2025-12-31", "2026-02-17", "10-K", "a26")),
                **_facts("RevenueFromContractWithCustomerIncludingAssessedTax", _flow(104, "2025-01-01", "2025-12-31", "2026-02-17", "10-K", "a26")),
            }
        }
    }

    values = sec.income_statement(payload, as_of=datetime(2026, 3, 1, tzinfo=UTC))

    assert values["revenue"]["value"] == 100


_SUB = (
    "adsh\tcik\tname\tsic\tform\tfiled\tinstance\n"
    "a\t768835\tBIG LOTS INC\t5331\t10-Q\t20221207\tbig-20221029_htm.xml\n"
    "b\t111\tNO TICKER CO\t1000\t10-Q\t20221101\tform10-q_htm.xml\n"
    "c\t222\tFUND\t6221\t8-K\t20221101\tdba-20221101_htm.xml\n"
)


def test_parse_filers_reads_the_ticker_and_counts_the_unreadable() -> None:
    filers, unreadable = sec.parse_filers(_SUB)

    assert filers == [sec.Filer("0000768835", "BIG LOTS INC", "BIG", "5331", date(2022, 12, 7))]
    assert unreadable == 1


def test_parse_filer_names_keeps_every_form_and_a_file_name_without_ticker() -> None:
    text = "\n".join(
        [
            "cik\tname\tform\tfiled\tinstance",
            "1158114\tAPPLIED OPTOELECTRONICS, INC.\t10-Q\t20250807\taaoi20250630_10q_htm.xml",
            "1500217\tATA CREATIVITY GLOBAL\t20-F\t20250430\taacg-20241231.xml",
        ]
    )

    assert list(sec.parse_filer_names(text)) == [
        ("0001158114", date(2025, 8, 7), "APPLIED OPTOELECTRONICS, INC."),
        ("0001500217", date(2025, 4, 30), "ATA CREATIVITY GLOBAL"),
    ]


@pytest.mark.parametrize(("form", "read"), [("10-K", True), ("20-F", True), ("40-F", True), ("6-K", False)])
def test_parse_filers_reads_the_annual_reports_of_foreign_companies(form: str, read: bool) -> None:
    """Not their 6-K: it is often named after the ticker of another exchange (`ATH` was Athene in New York, Alterity in Sydney)."""
    filers, _ = sec.parse_filers(_SUB + f"d\t1713443\tKIRKLAND LAKE GOLD LTD.\t1040\t{form}\t20210401\tkl-20201231.xml\n", foreign=True)

    assert ("KL" in {filer.ticker for filer in filers}) is read


def test_parse_filers_does_not_count_a_company_readable_in_another_filing() -> None:
    text = _SUB + "d\t768835\tBIG LOTS INC\t5331\t10-K\t20221208\tform10-k_htm.xml\n"

    assert sec.parse_filers(text)[1] == 1


def test_bankruptcy_dates_reads_item_1_03_of_8ks_only() -> None:
    recent = {"form": ["8-K", "8-K", "10-Q"], "filingDate": ["2024-09-10", "2024-08-01", "2024-09-11"], "items": ["1.03,2.04", "2.02", "1.03"]}

    assert sec.bankruptcy_dates({"filings": {"recent": recent}}) == [date(2024, 9, 10)]
    assert sec.bankruptcy_dates(recent) == [date(2024, 9, 10)]  # an older page has its columns at the top level


@pytest.mark.parametrize(
    ("items", "bought"),
    [("2.01,3.01,5.01", True), ("2.01,3.01", True), ("3.01,5.01", True), ("2.01", False), ("5.01", False), ("3.01", False), ("12.01,3.01", False)],
)
def test_a_buyout_is_a_delisting_reported_with_the_deal(items: str, bought: bool) -> None:
    recent = {"form": ["8-K", "10-Q"], "filingDate": ["2018-03-06", "2018-03-07"], "items": [items, "2.01,3.01"]}

    assert sec.buyout_dates({"filings": {"recent": recent}}) == ([date(2018, 3, 6)] if bought else [])


def test_the_daily_index_is_read_in_both_layouts() -> None:
    """The columns move from one year to another and a form can hold a space: only the right-hand columns are fixed."""
    text = """Description:           Daily Index of EDGAR Dissemination Feed by Form Type
Form Type   Company Name                                                  CIK
      Date Filed  File Name
-----------------------------------------------------------------------------
8-K              1 800 FLOWERS COM INC                     1084869     20250508    edgar/data/1084869/0001437749-25-015520.txt
10-Q             1 800 FLOWERS COM INC                     1084869     20250508    edgar/data/1084869/0001437749-25-015521.txt
8-K         ACCURAY INC                  1138723     20241125    edgar/data/1138723/0000950170-24-130548.txt
1-A POS     Armed Forces Brewing Company, Inc.   1832987     20241125    edgar/data/1832987/0001832987-24-000014.txt
"""

    assert sec.parse_daily_index(text) == {"0001084869": {"8-K", "10-Q"}, "0001138723": {"8-K"}, "0001832987": {"1-A POS"}}


def _submission(*documents: tuple[str, str]) -> str:
    parts = [f"<DOCUMENT>\n<TYPE>{kind}\n<SEQUENCE>1\n<TEXT>\n{text}\n</TEXT>\n</DOCUMENT>" for kind, text in documents]
    return "<SEC-DOCUMENT>x.txt\n" + "\n".join(parts)


def test_the_press_release_is_the_first_exhibit_99_without_its_tags() -> None:
    submission = _submission(("8-K", "<p>cover</p>"), ("EX-10.1", "a lease"), ("EX-99.1", "<p>Revenue <b>rose</b> 12%</p>"), ("EX-99.2", "slides"))

    assert sec.press_release(submission) == "Revenue rose 12%"


def test_a_submission_without_exhibit_99_has_no_press_release() -> None:
    assert sec.press_release(_submission(("8-K", "cover"))) is None


# --- figures that must belong together: the margin's period, the whole revenue, the debt held in notes ----------------


def _annual_flow(val: object, start: str, end: str) -> dict[str, object]:
    return _flow(val, start, end, "2026-02-17", "10-K", "k1")


def test_a_10k_with_quarterly_revenue_only_compares_the_year_with_the_year() -> None:
    """NVDA's 10-K of 2017: revenue of the quarter and of the year, operating income of the year alone (a margin of 89%)."""
    quarter, year, year_before = ("2025-10-01", "2025-12-31"), ("2025-01-01", "2025-12-31"), ("2024-01-01", "2024-12-31")
    gaap = {
        **_facts("Revenues", _annual_flow(2_173, *quarter), _annual_flow(6_910, *year), _annual_flow(5_010, *year_before)),
        **_facts("OperatingIncomeLoss", _annual_flow(1_934, *year), _annual_flow(747, *year_before)),
    }

    values = sec.income_statement({"facts": {"us-gaap": gaap}}, as_of=datetime(2026, 3, 1, tzinfo=UTC))

    assert (values["revenue"]["value"], values["revenue"]["start"]) == (6_910, "2025-01-01")
    assert values["revenue"]["prior_year"]["value"] == 5_010
    assert (values["operating_income"]["value"], values["operating_income"]["prior_year"]["value"]) == (1_934, 747)


def test_a_10k_with_quarterly_operating_income_only_compares_the_year_with_the_year() -> None:
    gaap = {
        **_facts("Revenues", _annual_flow(4_272, "2025-01-01", "2025-12-31")),
        **_facts("OperatingIncomeLoss", _annual_flow(-3, "2025-10-01", "2025-12-31"), _annual_flow(-372, "2025-01-01", "2025-12-31")),
    }

    values = sec.income_statement({"facts": {"us-gaap": gaap}}, as_of=datetime(2026, 3, 1, tzinfo=UTC))

    assert values["operating_income"]["value"] == -372


def test_the_whole_income_statement_moves_to_the_period_of_the_revenue() -> None:
    quarter, year = ("2025-10-01", "2025-12-31"), ("2025-01-01", "2025-12-31")
    gaap = {
        **_facts("Revenues", _annual_flow(2_173, *quarter), _annual_flow(6_910, *year)),
        **_facts("OperatingIncomeLoss", _annual_flow(1_934, *year)),
        **_facts("NetIncomeLoss", _annual_flow(655, *quarter), _annual_flow(1_666, *year)),
        "EarningsPerShareDiluted": {"units": {"USD/shares": [_annual_flow(0.99, *quarter), _annual_flow(2.57, *year)]}},
    }

    values = sec.income_statement({"facts": {"us-gaap": gaap}}, as_of=datetime(2026, 3, 1, tzinfo=UTC))

    assert (values["net_income"]["value"], values["eps_diluted"]["value"]) == (1_666, 2.57)


def test_revenue_keeps_its_latest_period_when_no_operating_income_covers_the_same_one() -> None:
    """The prior year's pair in the same filing is no substitute for this year's revenue."""
    gaap = {
        **_facts("Revenues", _annual_flow(2_173, "2025-10-01", "2025-12-31"), _annual_flow(5_010, "2024-01-01", "2024-12-31")),
        **_facts("OperatingIncomeLoss", _annual_flow(1_934, "2025-01-01", "2025-12-31"), _annual_flow(747, "2024-01-01", "2024-12-31")),
    }

    values = sec.income_statement({"facts": {"us-gaap": gaap}}, as_of=datetime(2026, 3, 1, tzinfo=UTC))

    assert values["revenue"]["value"] == 2_173


def test_revenue_is_the_whole_top_line_when_the_customer_contract_tag_is_a_part_of_it() -> None:
    """Oscar Health, an insurer: customer contracts are $15M of its $5.9B of revenue. The prior year comes from the same tag."""
    now, before = ("2025-01-01", "2025-12-31"), ("2024-01-01", "2024-12-31")
    gaap = {
        **_facts("RevenueFromContractWithCustomerExcludingAssessedTax", _annual_flow(15, *now), _annual_flow(9_999, *before)),
        **_facts("Revenues", _annual_flow(5_863, *now), _annual_flow(3_964, *before)),
    }

    values = sec.income_statement({"facts": {"us-gaap": gaap}}, as_of=datetime(2026, 3, 1, tzinfo=UTC))

    assert (values["revenue"]["value"], values["revenue"]["prior_year"]["value"]) == (5_863, 3_964)


def test_debt_held_in_convertible_notes_is_read_with_its_year_before() -> None:
    """Okta, MongoDB, Twilio: no long-term debt tag at all, so the agents wrote "no debt"."""
    before = {"end": "2025-03-31", "filed": "2025-05-01", "accn": "q0"}
    gaap = {
        "Assets": _usd(_q(9_000)),
        "ConvertibleLongTermNotesPayable": _usd(_q(900), _q(700, **before)),
        "ConvertibleNotesPayableCurrent": _usd(_q(50)),
    }

    debt = sec.balance_sheet({"facts": {"us-gaap": gaap}}, as_of=_AS_OF)["debt"]

    assert debt == {"value": 950, "unit": "USD", "filed": "2026-05-01", "end": "2026-03-31", "prior_year": {"value": 700, "end": "2025-03-31"}}


def test_two_names_for_the_same_notes_are_never_added_up() -> None:
    gaap = {"Assets": _usd(_q(582)), "SeniorNotes": _usd(_q(250)), "SeniorLongTermNotes": _usd(_q(245)), "LongTermLineOfCredit": _usd(_q(26))}

    assert sec.balance_sheet({"facts": {"us-gaap": gaap}}, as_of=_AS_OF)["debt"]["value"] == 250


def test_a_long_term_debt_tag_stays_ahead_of_the_notes() -> None:
    gaap = {"Assets": _usd(_q(9_000)), "LongTermDebt": _usd(_q(900)), "SeniorNotes": _usd(_q(1_000))}

    assert sec.balance_sheet({"facts": {"us-gaap": gaap}}, as_of=_AS_OF)["debt"]["value"] == 900


def test_an_unused_credit_line_is_not_a_debt_of_zero() -> None:
    gaap = {"Assets": _usd(_q(9_000)), "LongTermLineOfCredit": _usd(_q(0))}

    assert "debt" not in sec.balance_sheet({"facts": {"us-gaap": gaap}}, as_of=_AS_OF)


def test_the_screens_debt_sources_do_not_read_the_notes() -> None:
    """bill_ackman's stored records are built from `total_debt_sources`: adding a source there needs a new SCHEMA_VERSION."""
    gaap = {"SeniorNotes": _usd({"val": 900, "end": "2025-12-31", "filed": "2026-02-01", "form": "10-K"})}

    assert not any(sec.total_debt_sources(gaap, _ANNUAL))


def _filing_columns(rows: list[tuple[str, str, str, str]]) -> dict[str, list[str]]:
    """rows: (form, items, acceptanceDateTime, accessionNumber)."""
    return {
        "form": [r[0] for r in rows],
        "items": [r[1] for r in rows],
        "acceptanceDateTime": [r[2] for r in rows],
        "accessionNumber": [r[3] for r in rows],
        "primaryDocument": [f"{r[3]}.htm" for r in rows],
        "filingDate": [r[2][:10] for r in rows],
    }


def test_only_8k_filings_with_item_2_02_are_events_across_recent_and_older_pages() -> None:
    recent = {
        "filings": {
            "recent": _filing_columns(
                [
                    ("8-K", "2.02,9.01", "2026-07-28T20:07:49.000Z", "acc-3"),
                    ("8-K", "7.01", "2026-06-01T12:00:00.000Z", "acc-x1"),
                    ("8-K/A", "2.02", "2026-07-29T12:00:00.000Z", "acc-x2"),
                    ("10-Q", "", "2026-07-30T12:00:00.000Z", "acc-x3"),
                    ("8-K", "1.01,2.03", "2026-05-01T12:00:00.000Z", "acc-x4"),
                    ("8-K", "2.02", "2026-04-28T20:08:25.000Z", "acc-2"),
                ]
            ),
            "files": [],
        }
    }
    page = _filing_columns([("8-K", "2.02,7.01,9.01", "2026-01-20T21:01:00.000Z", "acc-1"), ("8-K", "2.02", "2026-04-28T20:08:25.000Z", "acc-2")])
    events = sec.earnings_events("omc", [recent, page])
    assert [e.accession_number for e in events] == ["acc-1", "acc-2", "acc-3"]  # oldest first, the duplicate accession once
    assert events[0] == sec.EarningsEvent("OMC", datetime(2026, 1, 20, 21, 1, tzinfo=UTC), "acc-1", "2026-01-20")


def test_a_row_without_a_timestamp_is_skipped() -> None:
    payload = {"filings": {"recent": _filing_columns([("8-K", "2.02", "", "acc-1")])}}
    assert sec.earnings_events("AAA", [payload]) == []


def test_older_pages_are_those_reaching_since() -> None:
    payload = {
        "filings": {
            "recent": {},
            "files": [
                {"name": "CIK1-submissions-001.json", "filingFrom": "2024-01-01", "filingTo": "2026-01-31"},
                {"name": "CIK1-submissions-002.json", "filingFrom": "2010-01-01", "filingTo": "2023-12-31"},
                {"name": "bad.json"},
            ],
        }
    }
    assert sec.older_pages(payload, date(2025, 9, 1)) == ["CIK1-submissions-001.json"]
    assert sec.older_pages(payload, date(2023, 6, 1)) == ["CIK1-submissions-001.json", "CIK1-submissions-002.json"]
