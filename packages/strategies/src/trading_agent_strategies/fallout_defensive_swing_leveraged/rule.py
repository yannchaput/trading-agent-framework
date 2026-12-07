"""Pure rule: one sleeve's state and its transitions. Prices and quantities are exact `Decimal`."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import date
from decimal import Decimal
from enum import StrEnum


class Mode(StrEnum):
    """What a sleeve is doing."""

    FRESH = "fresh"  # no position of its own yet: never traded, or between two funds
    INVESTED = "invested"  # holds a tier fund; `held`, `quantity`, `entry_price` set, `stop_price` unless bought without a stop
    STOPPED = "stopped"  # in cash waiting for the buy-back; `sale_price` set, `held` None


@dataclass(frozen=True)
class Sleeve:
    """One sleeve's saved state."""

    mode: Mode = Mode.FRESH
    held: str | None = None  # fund the sleeve owns
    quantity: Decimal = Decimal(0)
    want: str | None = None  # fund it should hold; None = cash (STOPPED only)
    tier: int | None = None  # tier when `want` was set
    below_ema: bool = False  # the index closed under its EMA when the sleeve was last planned
    entry_price: Decimal | None = None
    stop_price: Decimal | None = None
    sale_price: Decimal | None = None  # price of the stop sale (STOPPED only)
    stop_session: date | None = None  # session of the stop sale
    stop_order_id: str | None = None
    buyback_order_id: str | None = None
    planned_session: date | None = None
    stop_placed_session: date | None = None  # session of the stop order: a DAY order can only fill in it
    buyback_placed_session: date | None = None  # session of the buy-back order
    seen_price: Decimal | None = None  # price of `held` when last planned; None = none since the entry


@dataclass(frozen=True)
class SleeveParams:
    """A sleeve's funds per tier (1-2), stop and buy-back distances."""

    funds: Mapping[int, str]
    stop_atr: Decimal  # stop distance under the entry price, in ATRs
    buyback_dip: Decimal  # buy-back distance under the stop sale price, as a fraction
    buyback_days: int | None = None  # calendar days after the stop sale at which the wait ends and the sleeve buys at the market; None = wait for the dip
    stop_atr_below_ema: Decimal | None = None  # stop distance, in ATRs, of the 1x fund bought while the index is under its EMA; 0 = no stop; None = `stop_atr`

    def fund(self, tier: int) -> str:
        """The fund a sleeve wants at `tier`."""
        return self.funds[tier]


def plan_session(sleeve: Sleeve, tier: int, session: date, params: SleeveParams, below_ema: bool = False) -> Sleeve:
    """Set what the sleeve wants for `session` from its tier; `below_ema` says the index closed under its EMA.

    A STOPPED sleeve keeps waiting for its buy-back while the tier is unchanged and the wait
    (`buyback_days`) has not run out; otherwise it drops the buy-back and becomes FRESH. Other modes
    change only on a fill.
    """
    if sleeve.mode is Mode.STOPPED:
        expired = params.buyback_days is not None and sleeve.stop_session is not None and (session - sleeve.stop_session).days >= params.buyback_days
        if tier == sleeve.tier and not expired:
            return replace(sleeve, planned_session=session, below_ema=below_ema)
        sleeve = replace(sleeve, mode=Mode.FRESH, sale_price=None, stop_session=None)
    want = params.fund(tier)
    return replace(sleeve, want=want, tier=tier, planned_session=session, below_ema=below_ema)


def buyback_limit(sleeve: Sleeve, params: SleeveParams) -> Decimal | None:
    """Unrounded buy-back limit price, or None when the sleeve is not waiting for one."""
    if sleeve.mode is not Mode.STOPPED or sleeve.sale_price is None:
        return None
    return sleeve.sale_price * (1 - params.buyback_dip)


def on_entry_fill(
    sleeve: Sleeve,
    fund: str,
    quantity: Decimal,
    price: Decimal,
    atr: Decimal | None,
    params: SleeveParams,
) -> Sleeve:
    """Add a buy fill of `fund`, with a stop `stop_atr` ATRs under `price`.

    The 1x fund bought while `sleeve.below_ema` uses `stop_atr_below_ema` instead when it is set; 0 gives no stop.

    Raises:
        ValueError: shares of another fund are still held, or `atr` is None.
    """
    if sleeve.held != fund and sleeve.quantity > 0:
        raise ValueError(f"bought {fund} while the sleeve still holds {sleeve.held}")
    if atr is None:
        raise ValueError(f"no ATR to set the stop of {fund}")
    owned = sleeve.quantity if sleeve.held == fund else Decimal(0)
    wide = sleeve.below_ema and fund == params.funds[1] and params.stop_atr_below_ema is not None
    distance = params.stop_atr_below_ema if wide else params.stop_atr
    return replace(
        sleeve,
        mode=Mode.INVESTED,
        held=fund,
        quantity=owned + quantity,
        want=fund,
        entry_price=price,
        seen_price=None,
        stop_price=price - distance * atr if distance else None,
        sale_price=None,
        stop_session=None,
    )


def _sold_out(sleeve: Sleeve, mode: Mode) -> Sleeve:
    """The sleeve once its whole holding is sold."""
    return replace(
        sleeve,
        mode=mode,
        held=None,
        quantity=Decimal(0),
        entry_price=None,
        seen_price=None,
        stop_price=None,
        stop_order_id=None,
    )


def on_exit_fill(sleeve: Sleeve, quantity: Decimal) -> Sleeve:
    """Subtract a switch sale; FRESH once nothing is left."""
    left = sleeve.quantity - quantity
    return replace(sleeve, quantity=left) if left > 0 else _sold_out(sleeve, Mode.FRESH)


def on_stop_fill(sleeve: Sleeve, quantity: Decimal, price: Decimal, session: date) -> Sleeve:
    """Subtract a stop sale; a partial fill leaves the stop working.

    Once nothing is left the sleeve is STOPPED, or FRESH if a switch to another fund was pending:
    a buy-back priced from the old fund's sale would be wrong for the new one.
    """
    left = sleeve.quantity - quantity
    if left > 0:
        return replace(sleeve, quantity=left)
    if sleeve.want is not None and sleeve.want != sleeve.held:
        return replace(_sold_out(sleeve, Mode.FRESH), sale_price=None, stop_session=None)
    return replace(_sold_out(sleeve, Mode.STOPPED), want=None, sale_price=price, stop_session=session)


def stop_crossed(sleeve: Sleeve, price: Decimal) -> bool:
    """Whether an INVESTED sleeve's stop is at or above `price`."""
    return sleeve.mode is Mode.INVESTED and sleeve.stop_price is not None and price <= sleeve.stop_price
