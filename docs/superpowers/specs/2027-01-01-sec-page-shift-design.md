# SEC list and older pages that disagree: design

**Goal.** A backtest finds every filing the SEC has, also for the companies that file the most. Today a release can be missed without an
error.

## The problem

The SEC gives each company a recent list, and older pages with the number of filings and the dates of each. New filings push older ones to
the next page. `edgar_client` saves the list and the pages separately, each at its own time.

- **A page older than its list** is handled today: `get_submissions_page` compares the page with the list's count and downloads it again.
- **A list older than its pages** is not. The list says on which page to stop, and the filing has moved to the page after it.

Measured on the saved files: 29 of 51,287 earnings releases on older pages are out of reach, all of five banks (Morgan Stanley 10,
JPMorgan 7, Goldman Sachs 6, Bank of America 4, Citigroup 2). JPMorgan's release of 2023-04-14 is on page 028, and the list stops at 027.

**How to see it:** the number of filings of a page differs from the list's. All 668 pages saved together with their list agree with it. Of
the pages that moved, 3 of about 85 agree by chance; reading always starts at page 001, so another page shows the move. Dates are no help:
the SEC's own dates are often a few days off.

## Approaches

1. **Repair when they disagree (chosen by the user).** Downloads only when something moved.
2. Always save the list and the pages together. Simplest rule, but each refresh of JPMorgan's list could cost 73 downloads for nothing.
3. Read some pages more than the list says. A guess: one page moved by 233 days, and a miss stays silent.

## The design

All of it is in `src/trading_agent_framework/fundamentals/edgar_client.py`. No strategy gets code of its own.

- **`submission_pages(client, cik, recent, since)`**, one generator: the recent list, then each older page back to `since`, one download at
  a time as today. When a page's count differs from the list's, it asks the client to refresh, then starts again from the new list. The caller
  can therefore get a filing twice; all of them already drop repeats, or do not mind them.
- **`SecEdgarClient.refresh_submissions(cik, names)`**: downloads the list and these pages, and saves them only once all have arrived, so that
  a failure halfway leaves the old files as they were. On a failure it logs a warning and the reading goes on with the saved copies, as today.
- **No endless downloads:** a list and a page saved within one minute of each other are accepted as they are, even when the SEC's count is
  wrong.
- **`get_submissions_page` becomes a plain cached read**: the new function covers its check, in both directions.

The four places that read older pages today, each with its own loop, all use `submission_pages`:

| Reader | Used by |
|---|---|
| `read_earnings_events` | diamonds, earnings_drift, earnings_open, release_rank |
| `read_filings` | the agents' SEC tools |
| `insider_trades/form4/source.py` | insider_trades (its count of ignored forms must not count a form twice) |
| `backtesting/delistings.py` | every backtest that holds a stock that disappears |

## Not done

- The research scripts that read pages directly: their studies are finished.
- No cleaning of the cache: a company is repaired the first time it is read.
- No change in which filings a strategy may see: each still drops what was accepted after its clock.

## Checks

- Tests without network: a list older than its pages finds the moved release; a page older than its list still works; a failure halfway keeps
  the old files; a wrong count of the SEC costs one refresh, not one per read; the insider count is right after a refresh.
- On a copy of the five banks' files, with real SEC downloads: the 29 releases are found, and a second read downloads nothing.
- The full quality gate.

## Consequences

- Backtests that read the filings of these banks can change a little: do not compare runs from before and after on them.
- The first read of such a company is slower, once: up to 74 downloads for JPMorgan over its whole history.
