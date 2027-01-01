# ORB "quality over quantity": frozen test on 2017-01 to 2024-08

Written on 2027-01-01, before any data of the test period was downloaded or read. The rules were found on March-May 2016
and 2024-09 to 2026-12 (about 80 combinations tried). They are run once and are not changed afterwards.

## Rules

- Universe: ORB's monthly list (1,000 stocks, price above $5), ATR(14) above $0.50.
- Earnings: an 8-K with item 2.02 accepted after 16:00 on the previous evening (or over the weekend) and before 09:30 of the day.
- Relative volume of the 09:30-09:35 bar above 5 (mean of the 14 previous ones, at least 10).
- Estimated half spread below 15 bps, with the model fitted on 1,069 quotes of 2024-2026, coefficients unchanged.
- First 5-minute bar in the direction of the overnight gap; a gap of 50% or more is left out (splits).
- Enter at the 09:35 price in that direction, long or short; no stop; out at the official close. Moves are cut at +/-30%.

## Cost

Half spread at entry; none at the exit (closing auction). The model's cost of each trade is multiplied by
(mean measured half spread / mean modelled one) on a random sample (seed 3) of 600 of the test's trades, quotes at 09:35:05.

## Pass mark (all three)

1. Mean net profit of at least 20 bps a trade.
2. t-statistic of the daily sum of net profits of at least 2.
3. At least 6 of the 8 calendar years positive (2024: to August).

A fail parks ORB. No tuning on these years either way.

## Result (2027-01-01, run once, rules unchanged)

**PASS on the written mark**: 2,485 trades over 1,928 sessions, gross 43.9 bps, net 30.9 (se 8.0), t 3.74, 8 of 8 years positive.
Half spread on 593 real quotes: mean 13.0, model 8.5, ratio 1.52. SEC files for 1,333 of 1,404 companies.
Net by year 2017-2024: 40 / 57 / 10 / 34 / 30 / 30 / 7 / 49. Long 20.4 (t 1.7), short 41.0 (t 3.3). Without the best 20 trades: 18.9.

**Missed by the test: the US short-sale rule (Rule 201).** Once a stock is down 10% on the day, a short may no longer be sold at the bid.
496 of the 1,262 shorts were already there at 09:35, and they earn 78 bps. Without them: 1,989 trades, net 19.1, t 2.29.

Portfolio at 10% a trade, 100% at most, before interest on cash: +110%, 10.2% a year, worst fall -10.5%.
Without the restricted shorts: +44%, 4.9% a year, -8.1%. SPY with dividends: +184%, 14.6% a year, -33.7%. Correlation with SPY: -0.04.

## Check of the blocked shorts (written before any of its data was read)

- Blocked: a short whose stock traded 10% below the previous close by 09:35, or did so the day before (the rule lasts through the next day).
- Order: one sell limit at the bid + $0.01, bid read at 09:35:05, cancelled at 09:40. It is never moved.
- **Strict fill, which decides:** a regular trade strictly above the limit before 09:40. Fill at the limit, no spread to pay. Out at the official close.
- Not filled: no trade, no profit. Without a quote: counted as not filled.
- **It survives if** the filled shorts together with all trades that are not blocked still meet the three pass marks.
- For information only: a trade at the limit counts as a fill; the limit moved to the bid + $0.01 every 10 seconds.

### Result of the check (2027-01-01, run once)

**It survives.** 473 of 496 blocked shorts filled (95%), half of them within 0.5 s, net 59.3 bps (se 24.6) against 78.2 as first tested.
13 were missed (they would have made 626 bps each), 10 had no usable quote.
With the other trades: 2,462 trades, net 26.8, t 3.26, 8 of 8 years positive; 8.7% a year at 10% a trade, worst fall -10.5%.
For information: a trade at the limit counted as a fill: 29.5 in all; limit moved every 10 seconds: 28.7.
Still not measured: whether the shares could be borrowed (no history exists).

## Scripts

`scripts/orb/earnings_quality_fetch.py` (download), then `scripts/orb/earnings_quality.py` (test and check). They were rewritten from the
scripts of the run to be readable, and give the same results. `explore` gives 1,061 trades, 50.1 bps net of the modelled cost, where the
exploration had 1,058 and 49.8: the download filled stocks that were missing in the last days of August 2024.
