# Diamonds: winners pay for a new stock

Changes the sizing rules of `2026-12-22-diamonds-in-the-rough-design.md`. Approved by the user on 2026-12-24.

## Why

In run `2026-12-23_220201` the winners grew until 9 holdings had about 95% of the money. 107 of 154 purchases were refused:
in 105 of them a place was free, but the cash left was under half a position. The user wants a promising stock to get its chance.

## Rule

- When the purchases on a sheet cost more than the cash available, code trims the largest holdings to a common level, just
  enough to pay for them at full size.
- Cash available = `spendable_cash()` (2% of the portfolio stays in cash) plus the sales and trims already on the sheet.
- No holding is trimmed below a full position (9.8%). With at most 10 stocks wanted, that always frees enough.
- These are ordinary `trim` lines: the trader sees them and cannot refuse them, and code places those it forgets.
- Both prompts say so.

Example, 2026-02-05: DLTR 14.6%, AMRC 13.2%, TMDX 12.9% and MYE 12.5% go to 11.7%; the other five stay; the new stock gets 9.8%.

## Approaches

1. **Trim lines on the order sheet (chosen).** Pure arithmetic in `sheet.py`; the desk already handles trims, their order and
   live fills. If the trader refuses the purchase, the trims still happen and the cash waits for the next pick.
2. Trim only when the trader confirms the purchase: no needless sale, but hidden from the sheet and more order code.
3. Sell the weakest old holding: rejected, those stocks gained 11% on average over the 20 sessions after a refusal.

## Not included

- No limit on how long a stock is held: when all 10 places are taken, the researcher still has to sell one.
- No promise of a better return: the refused stocks lost 5% on average over 20 sessions. The user's next backtest decides.
- A purchase the cash cannot cover at least half is still refused. It remains the safety net, e.g. when a trim fails.
