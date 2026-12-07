"""Pure comparison of the account's fund shares with what the sleeves say they own."""

from collections.abc import Mapping, Set
from decimal import Decimal

from trading_agent_strategies.fallout_defensive_swing_leveraged.rule import Sleeve

# (sleeve, symbol, shares): positive = the account has more than the sleeve, negative = fewer.
Difference = tuple[str, str, Decimal]

# new shares per old share
_SPLIT_RATIOS = tuple(ratio for n in (2, 3, 4, 5, 10) for ratio in (Decimal(n), 1 / Decimal(n)))
_SPLIT_TOLERANCE = Decimal("0.0001")  # relative: a split rounds fractional shares


def is_split(saved: Decimal, held: Decimal, before: Decimal, last: Decimal | None) -> bool:
    """Whether going from `saved` to `held` shares is a fund split: a clean ratio that the price agrees with.

    A manual sale or a lost partial fill can leave a clean ratio too, but does not move the price: `last` times
    the ratio must be closer (in log terms) than `last` itself to `before`, the price seen in a previous session
    (the entry price until there is one). False without a price.
    """
    if saved <= 0 or held <= 0 or last is None or last <= 0:
        return False
    ratio = held / saved
    clean = any(abs(ratio / split - 1) <= _SPLIT_TOLERANCE for split in _SPLIT_RATIOS)
    return clean and _distance(last * ratio, before) < _distance(last, before)


def _distance(price: Decimal, other: Decimal) -> Decimal:
    """Orders pairs as `abs(log(price / other))` does, without leaving `Decimal`."""
    return max(price / other, other / price)


def differences(
    sleeves: Mapping[str, Sleeve],
    account: Mapping[str, Decimal],
    funds: Mapping[str, Set[str]],
    busy: Set[str],
) -> list[Difference]:
    """Where the account and the sleeves disagree.

    Args:
        sleeves: Saved sleeves by name.
        account: Shares held by symbol.
        funds: Each sleeve's tier funds.
        busy: Sleeves with an order not yet recorded: their funds are not compared.

    Returns:
        One entry per disagreement.
    """
    found: list[Difference] = []
    for name, symbols in funds.items():
        if name in busy:
            continue
        sleeve = sleeves[name]
        for symbol in sorted(symbols):
            owned = sleeve.quantity if sleeve.held == symbol else Decimal(0)
            shares = account.get(symbol, Decimal(0)) - owned
            if shares:
                found.append((name, symbol, shares))
    return found
