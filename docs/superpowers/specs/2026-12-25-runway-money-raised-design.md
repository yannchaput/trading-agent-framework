# bull_bear runway: long-term investments and money raised since the report

Status: approved 2026-12-25. Size: small change.

**Why.** `runway_months` is current assets less current liabilities over the monthly cash burn. It leaves out long-term
investments, and money raised after the balance sheet date: Cara in May 2017 showed 4 months although a share sale had
brought it to about 16. The judge cites the runway in 39-57% of its refusals. The goal is correct facts, not a higher return.

**Goals**
- `sec.balance_sheet` returns `long_term_investments`, only at the same date as the other figures.
- The runway counts them; the fact sheet shows `long_term_investments_bn` when the company reports any.
- The shared fact-sheet prompt says that money raised since the balance sheet is not in `runway_months`.

**Not goals.** No change to the runway of a company without long-term investments, to the judge's rules, or to other strategies.

**Approaches**
- Picked: count the investments in code, explain the raised money in the prompt.
- Rejected: add the raised money in code. SEC data shows it only in the next report; reading amounts out of news could put wrong figures on the sheet.
- Rejected: prompt only. The figure stays too low for companies with long-term investments.

**Accepted limit.** `LongTermInvestments` is read last, after the securities tags. It can include stakes that are hard to sell, so a runway can be too long.

**Consequence.** Backtests before and after this change are not strictly comparable.
