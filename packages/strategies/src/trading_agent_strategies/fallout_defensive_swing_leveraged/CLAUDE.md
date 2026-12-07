# fallout_defensive_swing_leveraged/ -- SPY and QQQ sleeves in 1x/2x ETFs by trend (3x off, no LLM)

> Nested `CLAUDE.md`; project-wide rules are in the root `CLAUDE.md`. Design: `docs/superpowers/specs/2026-12-05-fallout-defensive-swing-leveraged-design.md`.

`signals.py`, `rule.py` (`Sleeve` and its transitions) and `reconcile.py` are pure; `store.py` holds the sleeves JSON (wiped by backtests); the strategy file is the tick and the orders.

## The rule

1. Two sleeves: `spy` (SPY/SSO/UPRO) and `qqq` (QQQ/QLD/TQQQ), each up to 49% of portfolio value at each buy, capped by `spendable_cash()`; a buy-back is sized the same way, not from the stop proceeds.
2. Tier from the index's daily bars up to yesterday: above EMA100 -> 2 if ADX(14) > 20, else 1; below EMA100 -> 1 if MACD(12,26,9) is above its signal, else 0 (park in SHV). First match wins. Tier 3 (the 3x funds) is off by design: its ADX threshold sits above ADX's ceiling of 100, so it is one setting away. Four optional settings, off by default: `park_below_ema` False never parks (tier 1 below the EMA), `vol_x2` puts the 2x tier on realised volatility instead of ADX, `macd_x2` also asks MACD above its signal for the 2x tier, `sma_x2` the close above its simple average of that length.
3. States: FRESH, INVESTED (tier fund + stop), PARKED (SHV), STOPPED (cash + buy-back).
4. Ticks every minute from 09:31 ET; a sleeve is planned once per session, on the first tick that has its bars.
5. Switch: marketable DAY limits (quote -/+ 0.2%, last trade when the quote is one-sided); the sale on one tick, the buy on a later one; an order not final after 60 s is canceled and re-priced later.
6. Stop: DAY sell stop at entry fill - 1.5 x ATR(14) of the fund, never moved (only rescaled on a recognised fund split), re-placed each session. A price already at or under it sells at once with a marketable limit, recorded as a stop fill.
7. Stop fill -> STOPPED: from the next session a DAY buy limit at sale price - 1%, re-placed each session while the tier is unchanged; a new tier cancels it. Optional `buyback_days` (off by default): after that many calendar days the wait ends and the sleeve buys its tier fund at the market, as after a new tier. A stop that fills while a switch is pending gives no buy-back.
8. Every tick: record finished orders, reconcile with the account, then act sleeve by sleeve (one sleeve's error does not stop the other).

## Decisions

- **Alpaca only**: `initialize` raises `ConfigurationError` when `BROKER` is not `alpaca`, in every mode (in a backtest it sets the fees), because only Alpaca takes fractional limit and stop orders.
- **The account is the truth, and it is not checked for strangers.** Positions in the sleeve funds and SHV are treated as this strategy's, other symbols are ignored. Unknown shares (seen on two reads) are adopted when a sleeve can take them, missing ones (two reads) are removed, and an active order of this strategy the state does not know is adopted (the stop) or canceled; one that cannot be canceled blocks its sleeve. The one SHV position is split by the saved quantities. Sizing uses the whole account's value.
- **No settlement guard** (user decision): Alpaca opens accounts as margin accounts, so the good-faith-violation rule very likely does not apply (inferred, not confirmed). It would apply on a real cash account. The pattern-day-trader rule is retired, so the code holding a stop back after such a refusal is leftover.
- Daily bars (signals, ATR) are Alpaca SIP in every mode. Backtests read minute bars through `YearChunkedData`; daily history comes from `daily_assets`, so there is no `warmup_trading_days` and no `preload_assets`.
- **The Alpaca stream does not replay lost order events**: stop and buy-back orders of an earlier session and switch orders of an earlier tick are re-read over REST (`Broker.refresh_order`). A fill lost on an order placed today is seen only at the next session; a sleeve with such an order is not reconciled.

## Known limits

- No stop while a switch sale keeps failing; a partly filled entry or buy-back is not topped up.
- A fund split is recognised only for an INVESTED sleeve whose price moved with it, against `seen_price`: after more than a 41% move on a 2:1 split, or with no price, the old stop may sell once; a reverse split is booked as shares gone with the stop unscaled.
- The text matched for a PDT refusal (`_PDT_MARKS`) is not verified against real Alpaca.
- A backtest's daily indicators use ~283 sessions (the framework floor), live 300.
- The defaults are not to be tuned to one window; a minute backtest checks the code, not the edge.
