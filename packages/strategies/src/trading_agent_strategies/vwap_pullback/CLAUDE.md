# vwap_pullback/ -- intraday, code only

> Nested `CLAUDE.md`; project-wide rules are in the root `CLAUDE.md`. Paths are relative to `packages/strategies/src/trading_agent_strategies/` unless they start with `tests/`, `scripts/` or `docs/`; a core module is named by its path under `src/trading_agent_framework/` (`agents/submit.py`, `utils/errors.py`).

## Architecture

- Registered as `"vwap_pullback_continuation"`: strictly intraday, 5-minute ticks, no LLM, no news. A tick is reconcile -> scan -> enter; a trade ends on its stop or at the 15:50 flatten. `Desk` is the only order code. Closed trades go to `trades.jsonl` through a `RunLog` (an I/O error is logged, never raised out of the order hook).
- **Backtests use today's universe file** (it holds today's winners), not the point-in-time history, so results carry that bias, and they charge the default 5 bps slippage per side.

## Decisions

- **It never leaves a position without a stop.** `Desk` cancels a stop and waits for the cancel before the flatten sell through `common/stops.release_stop` (both brokers refuse a sell above held minus pending sells), replaces a stop it cannot place with an immediate market sell, and `reconcile` re-places a stop that errored or was cancelled from outside.
  - A failed stop lookup in `_release_stop` is a refused exit with a warning. One persisting on the second `get_order` in `_reprotect` still raises, but the flatten logs it and leaves that trade alone: the stop's state is unknown, so it is neither assumed gone (that would sell shares a live stop covers) nor allowed to abort the other trades' flatten.
  - A cancel not confirmed in time leaves `_expected_cancels`, so its late CANCELED reads as an outside cancel and the stop is placed again; only `flatten_all` re-expects it, after a timed-out cancel (`Release.timed_out`), because the flatten sells those shares itself.
  - It flattens and restart-closes only positions this strategy owns.
- **Backtests wait in 60 s slices** (`initialize` sets `max_wait_slice = 60.0` on that run's `BacktestClock` instance, not the class): a 5-minute tick would otherwise be one clock jump, so an entry filled on the tick's first bar got its stop (placed by the fill hook dispatched between slices) only at the tick's end and the bars in between were never checked against it.
- **Backtests read minute bars through `YearChunkedData`** (a 5Y window fetched in one go was OOM-killed): the scanner's `_preload` still passes the whole window and the wrapper narrows a minute `load()` to the current year; a minute cutoff before the current chunk's fetch window raises `BacktestDataError`.
- `enter_triggered` tries every triggered setup, best stage-2 score first when triggers outnumber free slots.
