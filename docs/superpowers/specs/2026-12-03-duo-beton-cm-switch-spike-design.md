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
