# cross_momentum with the Duo Béton as fall cover (research, throwaway)

## Why

Step two of the Duo Béton spike (`2026-12-02-duo-beton-spike-design.md`, NO solo: its stock engine halves
point-in-time, but it holds a drawdown near -25%). Here the Duo is used only as cover: cross_momentum by default,
the Duo while the market-fall warning (`utils/helpers.in_market_fall`, the "VIX alone" rule) is ON. The goal is
better results than cross_momentum alone, not only a shallower drawdown.

## Approach

Splice two real daily return streams (chosen over rebuilding cross_momentum in pandas, about 15 rules that would
drift from the real strategy, and over a framework strategy, premature before a GO):

- **cross_momentum**: the validated point-in-time run `logs/cross_momentum/backtesting/2026-11-21_211324_backtesting`
  (2016-01-04 to 2026-10-05), daily return = `portfolio_value` change. Its pass-bar figures were not looked at
  before this document.
- **Duo**: the solo spike's Duo, universe (b) (point-in-time top 500, `cache/stress_2005`), 10 bps.

Both books are weights driven by the market, not by capital, so entering either one at any date earns its
stream's daily return.

## The rule

- `in_market_fall(vix, vix3m, vixy)` evaluated at every close on the 250 sessions up to it (Yahoo `^VIX`, `^VIX3M`,
  `VIXY`, cached in `cache/duo_beton/`), exactly the framework function.
- Decided at close d, traded at close d+1 (same convention as the solo spike): the new stream earns from d+2.
- A switch costs a full sell and rebuy: 2 x 10 bps of the book (25 bps stress).

## Window

2017-01-03 to 2026-10-05 (the end of the cross_momentum run). Note: `in_market_fall` was designed on 2016-2024
and checked on 2025-2026, so this window is in-sample for the switch; no clean holdout exists here.

## Pass bar (fixed before any result)

GO only if all hold:

1. Sharpe of the switch >= cross_momentum solo and >= SPY;
2. CAGR of the switch >= cross_momentum solo - 1 point;
3. max drawdown shallower than cross_momentum solo;
4. robust: 1 and 3 still hold with the switch one session later (traded at d+2), and at 25 bps per side.

Reported: cross_momentum solo, Duo solo, SPY, the switch (base, +1 session, 25 bps); time in the Duo, switches
per year, crashes 2018 / 2020 / 2022 and the 2025-2026 falls, calendar years.

## Known limits

- cross_momentum's equity may be sampled at its 12:00 rebalance rather than the close (its CLAUDE.md), so its
  daily returns can be noon-to-noon against the Duo's close-to-close: up to half a session of misalignment at each
  switch.
- The splice skips the real switching friction beyond the cost (cash-account settlement, partial fills).
- Window in-sample for the switch (above).

## Result (2026-12-03): NO, 0 of 5

`uv run python scripts/regime/duo_beton_spike.py switch`, 2017-01-03 to 2026-10-05.

| Row | CAGR | Sharpe | max DD |
|---|---|---|---|
| SPY | +15.4% | 0.88 | -33.7% |
| cross_momentum solo | +25.2% | 1.00 | -26.3% |
| Duo solo | +11.4% | 0.81 | -25.4% |
| switch (10 bps) | +10.8% | 0.58 | -36.3% |
| switch +1 session | +13.0% | 0.66 | -31.0% |
| switch 25 bps | +6.9% | 0.42 | -42.4% |
| switch, no cost (diagnostic) | +13.5% | 0.69 | -32.0% |

- In the Duo 40% of sessions, 11.9 switches a year (about 2.4%/yr of cost at 10 bps).
- **Why:** on the sessions the warning sends to the Duo, cross_momentum itself earns +39.9%/yr (annualised mean),
  against +16.7% on the others: the warning stays ON through the rebounds (it ends late, by design), which are
  cross_momentum's best stretches. Even without costs the switch is half of cross_momentum's CAGR and a deeper DD.
- The two streams correlate 0.81 daily: the Duo is not a hedge for cross_momentum, its own overlay already holds
  2022 at -0.5%.
- Check: with the warning never ON the splice equals cross_momentum exactly.
