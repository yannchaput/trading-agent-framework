# fallout_defensive_swing_leveraged/ -- SPY and QQQ sleeves in 1x/2x/3x ETFs by trend (no LLM)

> Nested `CLAUDE.md`; project-wide rules are in the root `CLAUDE.md`. Design: `docs/superpowers/specs/2026-12-05-fallout-defensive-swing-leveraged-design.md`.

- `signals.py` -- pure `read_tier` and `atr`; `rule.py` -- pure `Sleeve` and its transitions (`plan_session`, `on_entry_fill`, `on_exit_fill`, `on_stop_fill`, `buyback_limit`, `stop_crossed`); `reconcile.py` -- pure account/sleeve differences and split test; `store.py` -- the sleeves JSON (`data/fallout_defensive_swing_leveraged_state_<mode>.json`, wiped by backtests); `agent_fallout_defensive_swing_leveraged.py` -- the tick and the orders.

## The rule

1. Two sleeves: `spy` (SPY/SSO/UPRO) and `qqq` (QQQ/QLD/TQQQ), each up to 49% of the portfolio value at each buy, capped by `spendable_cash()`; a buy-back is sized the same way (not from the stop proceeds).
2. Tier from the index's daily bars up to yesterday: above EMA100 -> 3 if ADX(14) > 30, 2 if > 20, else 1; below EMA100 -> 1 if MACD(12,26,9) is above its signal, else 0 (park in SHV). First match wins.
3. States: FRESH (nothing, or between funds), INVESTED (tier fund + stop), PARKED (SHV), STOPPED (cash + buy-back).
4. Ticks every minute from 09:31 ET; a sleeve is planned once per session, on the first tick that has its bars.
5. Switch: marketable DAY limits (quote -/+ 0.2%, last trade when the quote is one-sided); the sale on one tick, the buy on a later one; an order not final after 60 s is canceled and re-priced later.
6. Stop: DAY sell stop at entry fill - 1 x ATR(14) of the fund (completed sessions), never moved (only rescaled on a recognised fund split), re-placed each session. Price already at or under it: sell at once with a marketable limit, recorded as a stop fill.
7. Stop fill -> STOPPED: from the next session, a DAY buy limit at sale price - 1%, re-placed each session while the tier is unchanged; a new tier cancels it (tier 0 -> SHV). A stop that fills while a switch is pending gives no buy-back.
8. Every tick: record finished orders, reconcile with the account, then act sleeve by sleeve (one sleeve's error does not stop the other).

## Account and data

- **Alpaca only:** `initialize` raises `ConfigurationError` when `BROKER` is not `alpaca`, in every mode (in a backtest it only sets the fees), so the strategy's env files need `BROKER=alpaca`. Only Alpaca takes its fractional limit and stop orders.
- **The account is not checked.** Positions in the sleeve funds and SHV are treated as this strategy's, other symbols are ignored; the account is the truth for those: unknown shares (seen on two reads) are adopted when a sleeve can take them (else only warned about), missing ones (seen on two reads) are removed, the sleeve waiting in between; and an active order of this strategy that the state does not know is adopted (the stop) or canceled. One that cannot be canceled blocks its sleeve; on SHV, a sleeve not holding SHV still gets its stop. The one SHV position is split by the saved quantities. Sizing uses the whole account's value.
- **No settlement guard** (user, 2026-12-05): Alpaca opens every account as a margin account, 1x under $2,000, so the cash-account good-faith-violation rule very likely does not apply (inferred, not confirmed by Alpaca support). On a real cash account it would (5 candidates in the 2025-26 backtest): a guard and a cheaper variant were tried, see section 8 of `docs/superpowers/specs/2026-12-05-fallout-defensive-swing-leveraged-design.md`.
- **The pattern day trader rule was retired** (FINRA, 2026-06-04; replaced by intraday margin standards, none for cash accounts). The code that holds a stop back after such a refusal is leftover.
- Daily bars (signals and ATR) are Alpaca SIP in every mode; quotes and last trades are IEX live. Fees come from `BROKER`.
- Backtests: Alpaca minute bars by year (`YearChunkedData`); `_preload_daily_bars` loads 300 sessions of daily history, so there is no `warmup_trading_days`. No `preload_assets`: each fund's minutes are fetched on first use, and again for each year chunk.

## Smoke test not run yet

`scripts/tests/smoke_alpaca_fractional_limit_stop.py` (does Alpaca accept a fractional DAY stop?) has **not been run**. Run it before any paper run: it also checks the fractional DAY limit orders that every buy, switch sale and buy-back uses. No fallback (a stop checked by the strategy) is built: if Alpaca refuses fractional stops, positions have only the per-tick crossed-stop check, which runs only while no stop order is recorded, and each refused submit is retried every minute.

## Known limits

- No stop while a switch sale keeps failing (the sleeve holds a fund it no longer wants).
- A partly filled entry or buy-back is not topped up.
- A fund split is recognised only for an INVESTED sleeve whose price moved with it, against the price saved when the sleeve was last planned (`seen_price`, else the entry price): after more than a 41% move since then on a 2:1 split, or with no price, the old stop may sell once. `seen_price` is also taken after the split when the account shows the new shares later than the price: a forward split may then sell once, and a reverse split is booked as shares gone with the stop left unscaled.
- The Alpaca stream does not replay lost order events: stop and buy-back orders of an earlier session, and switch orders of an earlier tick, are re-read over REST. A fill lost on a stop or buy-back placed today is seen only at the next session: a sleeve with such an order is not reconciled.
- The text matched for a PDT refusal (`_PDT_MARKS`) is not verified against real Alpaca; if it differs, the stop is retried every tick.
- A backtest's SPY EMA uses about 283 sessions of history (the benchmark's own daily preload wins), live uses 300.

## Acceptance backtest (2026-12-05, passed)

Run with Tastytrade fees (`BROKER=tastytrade`), which `initialize` now refuses: a rerun uses Alpaca fees.

`logs/fallout_defensive_swing_leveraged/backtesting/2026-12-05_051513_backtesting`, minute bars 2025-01-02 .. 2026-12-02, budget 10000, against the daily spike:

| | backtest | spike | tolerance |
|---|---|---|---|
| total return | +56.6% (SPY +26.7%) | +64.8% | 15 points |
| worst drop | -14.8% (SPY -18.8%) | -14.4% | 5 points |
| stop sales | 39 (35 stop orders, 4 crossed) | 38 | 30% |
| switches planned | 78 | 87 | 30% |

The run charged Tastytrade fees (about $33 in total), taken from the parent env file's `BROKER`, although the strategy trades on Alpaca.

## Do not tune

Do not tune the defaults to the 2025-2026 window. The research spike (daily Yahoo bars, 2025-01-02 .. 2026-12-04, 3 falls) gave +64.8% with a -14.4% worst drop against SPY's +26.0% / -18.8%, but it is the best of many tries on one window (spec section 3): it is no estimate of the edge. A minute backtest checks the code, not the edge.
