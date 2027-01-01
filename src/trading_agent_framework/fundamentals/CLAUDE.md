# fundamentals/ -- SEC EDGAR client

## Decisions

- **`ticker_to_cik` reads the SEC's list of today**: in a backtest a delisted company is missing from it, or its ticker is another company's. Ask `Broker.company_id(symbol)` first, as the agents' tools do.
- **`sec.py` is pure; `edgar_client.py` is the only module importing `httpx` for SEC access.**
- **bill_ackman's screen depends on `sec.py`'s tag maps** (`INCOME_STATEMENT_TAGS["revenue"|"operating_income"]`, `BALANCE_SHEET_TAGS["cash"]`, `CASH_FLOW_TAGS`, `total_debt_sources`, the one definition of total debt). Changing them requires bumping its `SCHEMA_VERSION`. Debt held only in notes or credit lines (`NOTE_DEBT_TAGS`) is read for the agent tools alone, the largest tag and never a sum: tags overlap.
- **IFRS filers (20-F/40-F, facts under `ifrs-full`) have their own tag maps**, used by the agent tools only: candidates of both taxonomies compete and the most recently filed wins. `unit` carries the reporting currency, labelled and never converted.
- **Cache freshness follows the strategy clock, checked at each read** (`README.md`, "SEC data cache"): a file's modification time is compared with `as_of`. A backtest refetches a file only for simulated days after it was saved. `read_earnings_events` and insider_trades accept no delay (`max_age_days=0`); bill_ackman's screen has its own store.
- **A failed refresh serves the old copy**, except with `fresh_only=True`, for a caller to whom an old copy is a wrong answer (a company that just reported would look as if it had not).
- **Read a company's older submissions pages through `submission_pages` only.** New filings push older ones to the next page, and the list and its pages are saved at different times. A filing is then on neither, or on a page after the last one the list gives, without an error. Only the number of filings shows it: the SEC's dates are often a few days off.
- **Cache for good only what a filing number or a past day identifies**, never what a position or a ticker does.
- **Statement values carry their period and `prior_year`** (same-length period a year earlier), so a 10-Q quarter is never paired with a year-to-date figure. In `income_statement` the other fields follow the revenue to the latest period it shares with operating income: one 10-K can hold a quarter's revenue and only a year's operating income. The tools add `stale: true` when the newest period ended more than 548 days before `as_of`.
- **`sec.earnings_events` finds the earnings releases for diamonds, earnings_drift, earnings_open and release_rank**: a change moves them all. It reads today's SEC file, so in a backtest it also returns later releases: each caller drops those accepted after its clock.
- **The SEC's recent list of a company is today's**: in a backtest the filings of the time can be on its older pages. List filings through `edgar_client.read_filings`, never `parse_filings` on the recent list alone.
- **A filing date alone counts from the next day** (`sec.known_at`): most 10-K and 10-Q are filed after the close, so the same day would show a morning agent that evening's figures. An acceptance time counts from that time.
