# List of strategies

Candidate strategies to add to `src/trading_agent_framework/strategies`, taken from
[Claude Trading Strategy Ideas.pdf](Claude%20Trading%20Strategy%20Ideas.pdf) (Nov 28, 2026).

## Strategies

| # | Strategy | Core rule | Source |
|---|----------|-----------|--------|
| 1 | The Wheel (cash-secured puts → covered calls) — *options* | Sell a put about 30–45 days to expiry at roughly 0.20–0.30 delta on a stock you'd be happy to own. If assigned, sell covered calls at about 0.30 delta until the shares are called away, then repeat. Close a short option early at 50% of its premium captured; roll it if challenged with fewer than 7 days left. Data: option chain with greeks (Alpaca options API). | |
| 2 | IV-rank-filtered short strangle or iron condor — *options* | Sell premium only when IV rank is above 50. Use 16-delta short strikes, with wings about 5–10 delta further out for the condor. Exit at 50% of max profit, at 21 days to expiry, or when the loss reaches 2× the credit received. | Tastytrade approach (many published backtests) |
| 3 | 0DTE SPX/SPY iron butterfly or credit spread — *options* | Open about 30–60 minutes after the open, centred on the current price. Tight stop at 1.5–2× the credit and a hard time exit before the close. Needs intraday data and fast execution; slippage matters a lot. | |
| 4 | Volatility risk premium with a VIX filter — *options* | Sell SPY put spreads only when VIX is above its 20-day average and the VIX futures curve is in contango (VIX below VIX3M). Go flat in backwardation (VIX above VIX3M). | |
| 5 | Earnings IV crush — *options* | Sell an ATM straddle or iron fly just before earnings, only when the implied move exceeds the stock's average past move. Close at the next open. | |
| 6 | Leveraged trend filter — *leveraged ETFs* | Hold TQQQ (or UPRO) only while QQQ (or SPY) closes above its 200-day moving average; otherwise hold cash or T-bills (SGOV/BIL). Volatility switch: also exit when 20-day realized volatility exceeds about 25–30%. | |
| 7 | Leveraged risk parity — *leveraged ETFs* | About 55% UPRO / 45% TMF, rebalanced quarterly. Stronger variant: replace TMF with T-bills when bonds are trending down (fixes the 2022 failure). | "Hedgefundie" |
| 8 | Short the decay of leveraged ETF pairs — *leveraged ETFs* | Short both the bull and bear versions of a pair (e.g. SOXL and SOXS) in equal dollar amounts, rebalanced weekly, to earn from volatility decay. Borrow costs and availability are the main limits. | |
| 9 | Mean reversion on 3× ETFs — *leveraged ETFs* | Buy when RSI(2) drops below 10 while the underlying index is above its 200-day moving average. Exit when RSI(2) goes above 70 or after 5 days. | Larry Connors (Connors-style) |
| 10 | Time-series momentum / managed futures — *futures* | For each asset, take the sign of its 12-month return. Size each position to the same volatility target (e.g. 10% a year divided by the asset's realized volatility). Run across a diversified basket: ES, NQ, ZN, GC, CL, 6E, etc. ETF proxies: SPY, TLT, GLD, USO, UUP, DBC. | |
| 11 | Carry: VIX futures term structure — *futures* | Short VIX exposure (SVIX, or a small short in VX futures) when the front contract trades more than 5% above spot VIX. Exit when the curve inverts. | |
| 12 | Overnight vs. intraday edge — *futures / index* | Buy at the close, sell at the open (most equity index returns have historically come overnight); test with a regime filter. | |

## Trading patterns from the trader

| Strategy | Core rule | Source |
|----------|-----------|--------|
| Donchian breakout | Enter on a 20- or 55-day high or low. Exit on a 10- or 20-day opposite extreme. Size with ATR (the "N" unit), add units every 0.5N. | Richard Dennis / Turtles |
| Trend following with EMAs | Fast/slow EMA crossover plus ATR-based stop and risk-based sizing. | Ed Seykota |
| Volatility breakout | Buy above open + k × previous day's range (k ≈ 0.5–0.6). Exit at the close or next profitable open. | Larry Williams |
| 200-day filter | Long only above the 200-day moving average. Useful as a filter on other strategies. | Paul Tudor Jones |
| All Weather | Weight stocks, long bonds, intermediate bonds, gold and commodities by risk contribution; rebalance on a schedule. | Bridgewater (Dalio) |
| Value + momentum combo | Rank on 12-1 month momentum and a value factor. Long the combined top decile, optionally short the bottom. | AQR (Asness) |
| Dual Momentum (GEM) | Pick the stronger of US vs international stocks on 12-month return; if it doesn't beat T-bills, switch to bonds. Rebalance monthly. | Gary Antonacci |
| VCP / trend template | Above 50/150/200-day MAs, within 25% of 52-week high, shrinking pullbacks. Buy the breakout on volume. | Mark Minervini |
| "Holy Grail" | When ADX > 30, buy the first pullback to the 20-day EMA. | Linda Raschke |
| Statistical arbitrage pairs | Test pairs for cointegration; trade the z-score of the spread, enter at ±2, exit at 0. | Jim Simons (style) |
