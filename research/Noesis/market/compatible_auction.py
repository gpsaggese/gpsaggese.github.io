"""
Clear one tier of identified orders with a common feasible price interval.

Import as:

import research.Noesis.market.compatible_auction as rnmcoau
"""

import dataclasses
from typing import Dict, List, Optional, Set

import research.Noesis.market.batch_call_auction as rnbacaau

# #############################################################################
# Clearing result
# #############################################################################


@dataclasses.dataclass(frozen=True)
class OrderFill:
    """
    Record an allocation between two database order ids.
    """

    bid_id: int
    ask_id: int
    n_tasks: int


@dataclasses.dataclass(frozen=True)
class Clearing:
    """
    Store the common price and allocations for one tier.
    """

    price: Optional[float]
    fills: List[OrderFill]


# #############################################################################
# Matching engine
# #############################################################################


def clear_tier(
    bids: Dict[int, rnbacaau.Bid],
    asks: Dict[int, rnbacaau.Ask],
    single_fill_sellers: Optional[Set[str]] = None,
) -> Clearing:
    """
    Apply the MVP compatibility and uniform pricing rules (D22).

    :param bids: pending bids keyed by order id
    :param asks: available asks keyed by order id, with residual quantities
    :param single_fill_sellers: sellers limited to one allocation
    :return: allocations and a price accepted by every matched party
    """
    # Sort by price and then order id to preserve submission priority.
    bid_ids = sorted(bids, key=lambda key: (-bids[key].p_max, key))
    ask_ids = sorted(asks, key=lambda key: (asks[key].p_min, key))
    remaining = {key: ask.n_tasks for key, ask in asks.items()}
    fills: List[OrderFill] = []
    used_sellers: Set[str] = set()
    lower, upper = 0.0, float("inf")
    for bid_id in bid_ids:
        bid = bids[bid_id]
        demand = bid.n_tasks
        for ask_id in ask_ids:
            ask = asks[ask_id]
            # Filter incompatible offers and maintain the feasible interval.
            new_lower = max(lower, ask.p_min)
            new_upper = min(upper, bid.p_max)
            if (
                ask.c_level != bid.c_level_min
                or ask.l_typical > bid.l_max
                or ask.r_typical < bid.r_min
                or new_lower > new_upper
                or remaining[ask_id] == 0
                or ask.seller_id in used_sellers
            ):
                continue
            # Consume only the portion of supply assigned to this bid.
            quantity = min(demand, remaining[ask_id])
            fills.append(OrderFill(bid_id, ask_id, quantity))
            if single_fill_sellers and ask.seller_id in single_fill_sellers:
                used_sellers.add(ask.seller_id)
            remaining[ask_id] -= quantity
            demand -= quantity
            lower, upper = new_lower, new_upper
            if demand == 0:
                break
    # The midpoint avoids exceeding either side's price limit.
    price = lower + (upper - lower) / 2 if fills else None
    return Clearing(price, fills)
