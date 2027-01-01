# orb/ -- opening range breakout, long and short, code only

Source of the rules: [the QuantConnect article](https://www.quantconnect.com/research/18444/opening-range-breakout-for-stocks-in-play/p1), followed by the book. Orders, data, paper, live and the backtest's limits: `common/opening/CLAUDE.md`.

## Differences from the article

- **Stocks only, the companies delisted since included**; the article also trades ETFs.
- **A position is capped at 4.9% of the portfolio**, not 5%: 20 of them must fit beside the framework's 2% reserve.
- **5 bps of slippage a side and Alpaca's fees**; the article has no slippage. The stop is 10% of the ATR away, so costs are a large part of what a trade risks: read the results with them.
- **The exit comes five minutes before the close**, not one (why: `common/opening/CLAUDE.md`).
- **$10,000 instead of $10 million**: sizes are whole shares, and a stock above $490 is never traded.
- **A stock new to the monthly list can trade on its first day**: its past opening volumes are read for the sessions before it entered.

## Known optimism of the backtest

- **The stop is so close that it is often crossed in the minute of the entry**, which a backtest sees late: this weighs more here than in a strategy with a far stop.
