"""Pure comparison of the account's fund shares with what the sleeves say they own."""

from collections.abc import Mapping, Set
from decimal import Decimal

from trading_agent_strategies.fallout_defensive_swing_leveraged.rule import Mode, Sleeve

# (sleeve, symbol, shares): positive = the account has more than the sleeve, negative = fewer.
# The sleeve is None for shares no sleeve can take.
Difference = tuple[str | None, str, Decimal]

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
    park: str,
    busy: Set[str],
    park_busy: bool,
) -> list[Difference]:
    """Where the account and the sleeves disagree.

    Args:
        sleeves: Saved sleeves by name.
        account: Shares held by symbol.
        funds: Each sleeve's tier funds.
        park: The park fund, shared by the sleeves.
        busy: Sleeves with an order not yet recorded: their funds are not compared.
        park_busy: An order on the park fund is not yet recorded.

    Returns:
        One entry per disagreement.
    """
    found: list[Difference] = []
    for name, symbols in funds.items():
        if name in busy:
            continue
        sleeve = sleeves[name]
        for symbol in sorted(symbols - {park}):
            owned = sleeve.quantity if sleeve.held == symbol else Decimal(0)
            shares = account.get(symbol, Decimal(0)) - owned
            if shares:
                found.append((name, symbol, shares))
    return found if park_busy else found + _park_differences(sleeves, account.get(park, Decimal(0)), park, busy)


def _park_differences(sleeves: Mapping[str, Sleeve], held: Decimal, park: str, busy: Set[str]) -> list[Difference]:
    """The one park position against the sum of the sleeves' shares of it.

    Extra shares go to a sleeve that holds nothing and wants the park fund (its buy was not recorded), else to the
    largest parked sleeve, else to one that holds nothing (never a stopped or busy one). Missing shares come off the largest parked sleeve first.
    """
    parked = sorted((name for name, s in sleeves.items() if s.held == park), key=lambda name: sleeves[name].quantity, reverse=True)
    extra = held - sum((sleeves[name].quantity for name in parked), Decimal(0))
    if extra > 0:
        empty = [name for name, s in sleeves.items() if s.held is None and s.mode is not Mode.STOPPED and name not in busy]
        takers = [name for name in empty if sleeves[name].want == park] + parked + empty
        return [(takers[0] if takers else None, park, extra)]
    found: list[Difference] = []
    for name in parked:
        gone = min(-extra, sleeves[name].quantity)
        if gone > 0:
            found.append((name, park, -gone))
            extra += gone
    return found
