# fallout_defensive_swing_leveraged/ -- SPY and QQQ sleeves levered by volatility (no LLM)

> Nested `CLAUDE.md`; project-wide rules are in the root `CLAUDE.md`.

`signals.py` is pure (volatility to leverage to fund weights); the strategy file is the one daily tick, traded by `common/rebalancer.py`. No state file.

## Decisions

- **Leverage is `target_vol / realised volatility`, 0.5x to 2x, target 28%** sizes each sleeve to a roughly constant risk. The target and the 0.5x floor are user decisions; a sleeve may sit partly out of the market.
- **No stops and no buy-back**: the volatility sizing already cuts risk, and they cost far more code than they were worth. The cost is accepted: a crash inside one session is taken in full, and a worst drawdown of about -70% over long histories.
- **Daily closes through yesterday only** (no look-ahead); today's partial bar is dropped.
- **The band is per sleeve, on held exposure (0.15x)**: a sleeve is traded whole or not at all. A per-fund band leaves a small leftover unsold and can trade one leg only, moving exposure the wrong way.
- **A traded sleeve has both its funds in the target, at 0 when unused**, because the rebalancer sells in full a held symbol missing from it; an in-band sleeve's funds are passed as `keep`. For the same reason a session without a reading for every index trades nothing.
- **Holdings outside the four funds and SHV are passed as `keep`** too, so a shared account is not liquidated. They still count in the portfolio value the targets are measured in.
- **Fills can lag the signal**: a daily-bar backtest trades at the next open, live at 10:00 the same day.
- **Alpaca only**: `initialize` raises `ConfigurationError` when `BROKER` is not `alpaca`, in every mode (in a backtest it sets the fees).
- **The account is the slice**: under `--janus` it is this strategy's budget, not the whole account.
