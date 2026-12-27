"""Help text of each performance metric: what it measures, the usual thresholds, and SPY's own figure.

SPY's long-run figures come from `backtesting.metrics.compute_metrics` on its dividend-adjusted closes, February 1993 to
December 2026, at a 0% risk-free rate. The lines are parted by a blank line because the Scorecard's column help is
Markdown, which would join them otherwise.
"""

METRIC_HELP = {
    "Total Return": (
        "Gain or loss over the whole run, from the starting budget.\n\n"
        "Above SPY: the strategy beat simply holding the index. Below: it did not pay for its effort.\n\n"
        "It grows with the length of the run: use CAGR to compare runs of different lengths."
    ),
    "CAGR": (
        "Average yearly growth, compounded.\n\n"
        "Below 0%: loses money. 0 to 10%: behind SPY's long-run pace. 10 to 20%: good. Above 20%: excellent, and rarely lasts.\n\n"
        "SPY since 1993: about 11%. On a run under a year it is an extrapolation: do not trust it."
    ),
    "Sharpe": (
        "Yearly return above the risk-free rate, per unit of volatility (up and down moves alike).\n\n"
        "Below 0: loses to cash. 0 to 1: weak to fair. 1 to 2: good. 2 to 3: very good. Above 3: suspect a short run or an error.\n\n"
        "SPY since 1993: about 0.6."
    ),
    "Sortino": (
        "Like Sharpe, but only the moves below the risk-free rate count as risk, so big gains are not punished.\n\n"
        "Below 0: loses to cash. 0 to 1: weak. 1 to 2: fair to good. 2 to 3: very good. Above 3: suspect a short run or an error.\n\n"
        "SPY since 1993: about 0.9. It is normally higher than Sharpe: compare it with another Sortino only."
    ),
    "Calmar": (
        "CAGR divided by the worst drawdown: the yearly gain for each point of the deepest fall.\n\n"
        "Below 0.5: weak. 0.5 to 1: fair. 1 to 3: good. Above 3: excellent, or a run too short to have met a real fall.\n\n"
        "SPY since 1993: about 0.2, since that includes the 55% fall of 2007-2009."
    ),
    "Omega": (
        "Sum of the daily gains divided by the sum of the daily losses, both measured from the risk-free rate.\n\n"
        "Below 1: losses outweigh gains. 1 to 1.2: ordinary. 1.2 to 1.5: good. Above 1.5: excellent, rare over several years.\n\n"
        "SPY since 1993: about 1.13."
    ),
    "Max DD": (
        "Deepest fall from a peak to the next low: the worst loss you would have sat through.\n\n"
        "Down to -10%: mild. -10 to -20%: moderate. -20 to -35%: severe. Beyond -35%: hard to hold; a 50% fall needs a 100% gain to recover.\n\n"
        "SPY: -34% in 2020, -55% in 2007-2009."
    ),
    "Volatility": (
        "How widely the daily returns swing, scaled to a year.\n\n"
        "Below 10%: calm. 10 to 20%: like a stock index. 20 to 30%: high. Above 30%: like a single stock or a leveraged fund.\n\n"
        "SPY since 1993: about 19%."
    ),
    "Avg DD": (
        "Average distance below the last peak, over the days spent below it.\n\n"
        "Down to -3%: shallow. -3 to -10%: usual for stocks. Beyond -10%: the strategy spends long periods deep in loss.\n\n"
        "SPY: about -5% since 2017, -10% since 1993."
    ),
    "Longest DD Days": (
        "Longest time spent below a previous peak, in trading days (about 21 a month, 252 a year).\n\n"
        "Below 126 (6 months): short. 126 to 252: usual. Above 252 (a year): tests anyone's patience.\n\n"
        "SPY: 488 from January 2022, 1,656 from March 2000."
    ),
    "Win Days %": (
        "Share of trading days with a gain. A flat day counts as not won.\n\n"
        "Below 50%: needs gains larger than its losses. 52 to 56%: usual for stocks. Above 60%: rare, check that the few losses are not huge.\n\n"
        "SPY since 1993: 54%. A high figure alone does not mean a profit."
    ),
    "Win Month %": (
        "Share of calendar months with a gain.\n\n"
        "Below 50%: irregular. 55 to 65%: usual for stocks. Above 70%: very regular.\n\n"
        "SPY since 1993: 65%. Under 24 months, one or two months change it a lot."
    ),
    "Skew": (
        "Which side the extreme days fall on: 0 is balanced.\n\n"
        "Below -0.5: the big surprises are mostly losses. -0.5 to 0.5: roughly balanced. Above 0.5: mostly gains.\n\n"
        "SPY: about 0 since 1993, -0.3 since 2017. One extreme day can move it."
    ),
    "Kurtosis": (
        "How often extreme days occur, compared with a normal bell curve (0). It does not say whether they are gains or losses.\n\n"
        "Around 0: few surprises. 1 to 5: usual for stocks. Above 10: a few extreme days dominate, and volatility understates the risk.\n\n"
        "SPY since 1993: about 12, because of 2008 and 2020."
    ),
    "Beta": (
        "How much the strategy moves, on average, when SPY moves by 1%.\n\n"
        "Below 0: moves against the market. 0 to 0.5: little exposure. Around 1: moves like SPY. Above 1.3: amplifies its rises and falls.\n\n"
        "It covers only the part tied to the market: a low beta can still be very volatile."
    ),
    "Alpha": (
        "Yearly return that beta does not explain, as a fraction: 0.05 is 5% a year.\n\n"
        "Below 0: SPY at the same beta would have done better. 0 to 0.05: small, may be luck. Above 0.05: strong if it holds over several years.\n\n"
        "SPY is 0 by definition. Over one or two years, even a large alpha can be chance."
    ),
    "Correlation": (
        "How closely the daily moves follow SPY's, from -1 to 1. It says nothing about their size: that is beta.\n\n"
        "Below 0.3: mostly independent, diversifies well. 0.3 to 0.7: partly tied. Above 0.7: largely follows the market.\n\n"
        "Below 0: tends to move the opposite way."
    ),
    "Treynor": (
        "Yearly return above the risk-free rate, per unit of beta, as a fraction: 0.12 is 12% a year for a beta of 1.\n\n"
        "Below SPY's: the market risk was poorly paid. Above it: well paid.\n\n"
        "SPY since 1993: about 0.12. Ignore it when beta is near 0 or negative: the figure explodes or changes sign."
    ),
}
