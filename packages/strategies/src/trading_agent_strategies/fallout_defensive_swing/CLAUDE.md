# fallout_defensive_swing/ -- XLP + XLU take-profit / buy-back tactic (no LLM)

> Nested `CLAUDE.md`; project-wide rules are in the root `CLAUDE.md`. Conditions of applicability: `README.md`. Design: `docs/superpowers/specs/2026-11-26-fallout-defensive-swing-design.md`.

`rule.py` is pure (`decide(state, ...) -> Action`); `store.py` is the `SwingState` JSON; the strategy file is the 30-minute tick and the orders.

- **Settlement guard, never remove**: no sale until the last sale has settled (a later session, at least one day since the sale on which banks are open; Columbus and Veterans Day trade but do not settle). Checked before `selling`, so a retried sale obeys it too. It prevents a good-faith violation on a cash account.
- **Cash reset**: in cash, `decide` returns `RESET` (a warning, then the mix bought at market) once `cash_reset_days` (`None` turns it off) weekdays have passed since the last sale, dip or not; a dip still buys earlier. Holidays count, so it can come a day early.
- **The saved state is corrected from the account on every tick.** Mix held but phase not holding: adopt it, basis = market value. Phase holding but nothing held: cash, sale prices = today's, `last_sale_session` = today (nothing bought now is sold before tomorrow).
- **Orders**: waits are bounded, an unfinished order is canceled, nothing is saved while one is active, and a tick with an active order does nothing. A buy that filled after a basis was saved without it would look like a huge gain and be sold at once. Each buy is capped at a fresh `spendable_cash()` (the earlier buy fills above its sizing price). `selling=True` only when part of a sale filled; the rest then sells whatever the price. An order whose submit or cancel raises is logged and the tick goes on, because the other leg must still be recorded.
- **Known limits**: if the account stream reports nothing, the order stays open and every tick waits (a restart recovers); if one leg is sold by hand while holding, the basis still covers both, so sell the other leg by hand too.
- No stop-loss and no trailing exit by design (both did worse in every study run); don't tune the thresholds to a backtest.
