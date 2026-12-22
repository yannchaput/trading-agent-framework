"""Prompts and the macro ETF universe for the ray_dalio idea-meritocracy strategy.

Adapted from LumiBot (MIT License, Lumiwealth), example_strategies/ai_trading_team_ray_dalio_idea_meritocracy.py, with this
framework's tool names; code trades the basket, so the disagreement agent also has the duties of LumiBot's trader. This
strategy is not affiliated with Ray Dalio or Bridgewater; the name only describes the idea-meritocracy process.
"""

# What each fund holds and its issuer, so the agents read it instead of guessing from memory: LumiBot's 13 funds plus HYG,
# EMB, XLP, XLV, XLU, XLE, EWJ, INDA and DBA, each a bet the 13 cover poorly.
UNIVERSE = {
    "SPY": "US large caps, S&P 500 (State Street)",
    "QQQ": "US large growth and technology, Nasdaq-100 (Invesco)",
    "IWM": "US small caps, Russell 2000 (iShares)",
    "VNQ": "US real estate (Vanguard)",
    "EEM": "emerging-market stocks (iShares)",
    "FXI": "China large caps (iShares)",
    "TLT": "20+ year US Treasuries, long duration (iShares)",
    "IEF": "7-10 year US Treasuries, medium duration (iShares)",
    "TIP": "US inflation-protected Treasuries (iShares)",
    "GLD": "gold bullion (State Street)",
    "DBC": "broad commodity futures, mostly energy (Invesco)",
    "UUP": "the US dollar against major currencies, rises when the dollar strengthens (Invesco)",
    "HYG": "US high-yield corporate bonds, credit risk (iShares)",
    "EMB": "emerging-market government bonds in US dollars (iShares)",
    "XLP": "US consumer staples, defensive (State Street)",
    "XLV": "US health care, defensive (State Street)",
    "XLU": "US utilities, defensive and rate-sensitive (State Street)",
    "XLE": "US energy companies (State Street)",
    "EWJ": "Japanese stocks, unhedged yen (iShares)",
    "INDA": "Indian stocks (iShares)",
    "DBA": "agricultural commodity futures (Invesco)",
    "SHV": "0-1 year US Treasury bills, the cash sleeve (iShares)",
}
MIN_POSITIONS = 3
ANALYSTS = {"growth_agent": "growth", "inflation_agent": "inflation", "debt_liquidity_agent": "liquidity"}
DISAGREEMENT = "thoughtful_disagreement"

# The FRED series the agents may ask for, checked one by one against the API: they guessed names that do not exist ("HYOAS").
# Every one is also served at a past date, as a backtest asks for it (SP500 is not). WTREGEN is left out: its unit changed.
FRED_SERIES = {
    "DFEDTARU": "Fed funds target, upper limit, % (daily: the policy rate today)",
    "FEDFUNDS": "Fed funds rate, monthly average, %",
    "DGS2": "2-year Treasury yield, %",
    "DGS10": "10-year Treasury yield, %",
    "DGS30": "30-year Treasury yield, %",
    "DFII10": "10-year real yield, %",
    "T10Y2Y": "10-year minus 2-year yield, points",
    "T10Y3M": "10-year minus 3-month yield, points",
    "CPIAUCSL": "CPI, index level",
    "CPILFESL": "core CPI, index level",
    "PCEPILFE": "core PCE prices, index level",
    "T10YIE": "10-year breakeven inflation, %",
    "T5YIE": "5-year breakeven inflation, %",
    "UNRATE": "unemployment rate, %",
    "PAYEMS": "nonfarm payrolls, thousands",
    "ICSA": "weekly jobless claims",
    "INDPRO": "industrial production, index level",
    "GDPC1": "real GDP, billions of dollars",
    "M2SL": "M2 money supply, billions of dollars",
    "WALCL": "Fed balance sheet, millions of dollars",
    "RRPONTSYD": "Fed overnight reverse repo, billions of dollars",
    "BAMLH0A0HYM2": "high-yield credit spread, %",
    "BAMLC0A0CM": "investment-grade credit spread, %",
    "NFCI": "Chicago Fed financial conditions, above 0 is tight",
    "DRTSCILM": "banks tightening business loans, net %",
    "DTWEXBGS": "broad dollar index",
    "VIXCLS": "VIX",
    "DCOILWTICO": "WTI oil, dollars a barrel",
}
_FRED_RULE = "Ask FRED only for these series: " + "; ".join(f"{series} ({meaning})" for series, meaning in FRED_SERIES.items()) + "."

DATA_USAGE_RULE = (
    "Use the built-in tools by their real names: get_fred_snapshot, get_fred_latest, and get_fred_series for macro "
    "evidence on rates, inflation, liquidity, growth, and credit; search_news for recent market and ETF-proxy headlines; "
    "SEC tools only when sector or company fundamentals are relevant. Keep tool use bounded: at most one FRED snapshot or "
    "short series request and one search_news call per agent run; set search_news limit <= 5; do not paginate or "
    "repeatedly re-check the same evidence. " + _FRED_RULE
)
DIVERSIFICATION_RULE = (
    "Build a diversified macro basket, not a bet on one ETF. Use only symbols from the universe in the context and read "
    "what each fund holds there, never from memory. Hold at least three positions; SHV may count as one when the evidence is weak."
)
_BASKET_RULE = (  # the basket is traded by code, not by an agent (see basket.py)
    "You decide the book. Justify any override of an analyst. Use variable weights and diversify across growth, duration, "
    "inflation/commodities, international/currency, and defensive sleeves when the evidence supports it. "
    "End by calling submit_basket with weights as fractions of the portfolio (0.35 means 35%), "
    'for example {"SPY": 0.35, "IEF": 0.25, "GLD": 0.20, "SHV": 0.20}. '
    "The weights other than SHV add up to at most 0.98 and each is above 0.03. Submit your best basket for today: "
    "code trades once a week, towards the average of your recent baskets. "
    "If submit_basket returns an error, fix the basket and call it again."
)
_TREND_RULE = "`trends` gives each ETF's price trend, computed from completed sessions; weigh it with the macro evidence."
_LAST_BASKET_RULE = "`last_basket` is the basket you submitted last time (empty the first time); change a position when the evidence changed, and say what changed."
_ANALYST_RULES = " ".join(("Be direct and expose weak assumptions.", DATA_USAGE_RULE, DIVERSIFICATION_RULE, _TREND_RULE))
_DISAGREEMENT_RULES = " ".join((_BASKET_RULE, _LAST_BASKET_RULE, DATA_USAGE_RULE, DIVERSIFICATION_RULE, _TREND_RULE))

SYSTEM_PROMPTS = {
    "growth_agent": ("Argue which ETFs win if growth improves. Inspect FRED growth, liquidity, and rates context and relevant news before answering. " + _ANALYST_RULES),
    "inflation_agent": (
        "Argue which ETFs win or lose if inflation and rates surprise. Inspect FRED CPI, inflation expectations, and "
        "Treasury and policy-rate data and relevant news before answering. " + _ANALYST_RULES
    ),
    "debt_liquidity_agent": (
        "Argue from debt, liquidity, currency, and policy pressure. Inspect FRED liquidity, credit, dollar, and rate context and relevant news before answering. " + _ANALYST_RULES
    ),
    "thoughtful_disagreement": (
        "Challenge all views with thoughtful disagreement. Identify the best diversified basket after stress testing. "
        "Check whether the upstream agents actually used FRED and news evidence. Do not re-call tools unless upstream "
        "evidence is entirely absent; if you must, make only one short FRED call and one search_news call with limit <= 5. " + _DISAGREEMENT_RULES
    ),
}

TASK_PROMPTS = {
    "growth_agent": "Use FRED growth, liquidity, and rate context and search_news, then rank the strongest ETFs from a growth-regime view.",
    "inflation_agent": "Use FRED inflation and rate context and search_news, then rank the strongest ETFs from an inflation-and-rates view.",
    "debt_liquidity_agent": "Use FRED debt, liquidity, and currency context and search_news, then rank the strongest ETFs from a debt-and-liquidity view.",
    "thoughtful_disagreement": (
        "Challenge the growth, inflation, and liquidity views. Prefer a diversified basket of at least three ETFs unless risk evidence argues for SHV as ballast. "
        "Finish by calling submit_basket with your final basket."
    ),
}

CONTEXT = {
    "universe": UNIVERSE,
    "min_positions": MIN_POSITIONS,
    "data_expectation": "Use the FRED tools and search_news commonly; the run log records the actual tool calls.",
    "basket_expectation": "Use only the universe's ETFs, hold at least three positions, and diversify across macro drivers.",
}
