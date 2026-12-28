"""
Test the MVP compatibility filter and feasible clearing interval.
"""

import collections
import math
import random
from typing import Dict, List, Optional, Set, Tuple

import helpers.hunit_test as hunitest

import research.Noesis.market.batch_call_auction as rnbacaau
import research.Noesis.market.compatible_auction as rnmcoau
import research.Noesis.market.scenarios as rnmascen

# Number of seeded books checked against the auction invariants.
_N_BOOKS = 1000

# A side of the order book, keyed by order id.
_Bids = Dict[int, rnbacaau.Bid]
_Asks = Dict[int, rnbacaau.Ask]


# #############################################################################
# Order builders
# #############################################################################


def _bid(
    n_tasks: int,
    p_max: float,
    *,
    tier: str = "standard",
    l_max: float = 2.0,
    r_min: float = 0.9,
) -> rnbacaau.Bid:
    """
    Build a bid, naming only the terms a test cares about.

    :param n_tasks: tasks wanted
    :param p_max: highest price per task the buyer accepts
    """
    return rnbacaau.Bid("buyer", n_tasks, tier, l_max, r_min, p_max)


def _ask(
    n_tasks: int,
    p_min: float,
    *,
    seller_id: str = "seller",
    tier: str = "standard",
    l_typical: float = 1.0,
    r_typical: float = 0.95,
) -> rnbacaau.Ask:
    """
    Build an ask that meets the default bid terms.

    :param n_tasks: tasks offered
    :param p_min: lowest price per task the seller accepts
    """
    return rnbacaau.Ask(seller_id, n_tasks, tier, l_typical, r_typical, p_min)


# #############################################################################
# Random books
# #############################################################################


def _make_book(seed: int) -> Tuple[_Bids, _Asks, Set[str]]:
    """
    Build a reproducible book with up to six bids and six asks.

    Terms come from a few values, so ties and exact threshold matches are common.

    :param seed: random seed of the book
    :return: bids, asks, and sellers limited to one allocation
    """
    rng = random.Random(seed)
    tiers = ["standard", "standard", "standard", "frontier"]
    latencies = [1.0, 2.0, 3.0]
    reliabilities = [0.9, 0.95, 0.99]
    sellers = ["seller_1", "seller_2", "seller_3"]
    # Draw ids out of order, so that id priority differs from insertion order.
    bids = {
        bid_id: rnbacaau.Bid(
            rng.choice(["buyer_1", "buyer_2"]),
            rng.randint(1, 10),
            rng.choice(tiers),
            rng.choice(latencies),
            rng.choice(reliabilities),
            rng.randint(0, 20) / 10,
        )
        for bid_id in rng.sample(range(1, 100), rng.randint(0, 6))
    }
    asks = {
        ask_id: rnbacaau.Ask(
            rng.choice(sellers),
            rng.randint(1, 10),
            rng.choice(tiers),
            rng.choice(latencies),
            rng.choice(reliabilities),
            rng.randint(0, 20) / 10,
        )
        for ask_id in rng.sample(range(1, 100), rng.randint(0, 6))
    }
    restricted = set(rng.sample(sellers, rng.randint(0, 2)))
    return bids, asks, restricted


def _name_cases(
    asks: _Asks, restricted: Set[str], clearing: rnmcoau.Clearing
) -> Set[str]:
    """
    Name the interesting behaviors that a clearing shows.
    """
    cases = set()
    if not clearing.fills:
        cases.add("no_trade")
    if len({fill.bid_id for fill in clearing.fills}) < len(clearing.fills):
        cases.add("split_bid")
    if any(asks[fill.ask_id].seller_id in restricted for fill in clearing.fills):
        cases.add("restricted_fill")
    return cases


# #############################################################################
# Auction invariants
# #############################################################################


def _is_compatible(bid: rnbacaau.Bid, ask: rnbacaau.Ask) -> bool:
    """
    Check the tier, latency, and reliability requirements of a pair.
    """
    return (
        ask.c_level == bid.c_level_min
        and ask.l_typical <= bid.l_max
        and ask.r_typical >= bid.r_min
    )


def _price_limits(
    bids: _Bids, asks: _Asks, clearing: rnmcoau.Clearing
) -> Tuple[float, float]:
    """
    Return the price range that every matched order accepts.
    """
    lower = max((asks[f.ask_id].p_min for f in clearing.fills), default=0.0)
    upper = min((bids[f.bid_id].p_max for f in clearing.fills), default=math.inf)
    return lower, upper


def _filled_tasks(
    clearing: rnmcoau.Clearing,
) -> Tuple[Dict[int, int], Dict[int, int]]:
    """
    Total the allocated tasks by bid id and by ask id.
    """
    bid_tasks: Dict[int, int] = collections.Counter()
    ask_tasks: Dict[int, int] = collections.Counter()
    for fill in clearing.fills:
        bid_tasks[fill.bid_id] += fill.n_tasks
        ask_tasks[fill.ask_id] += fill.n_tasks
    return bid_tasks, ask_tasks


def _find_leftovers(
    bids: _Bids,
    asks: _Asks,
    restricted: Set[str],
    clearing: rnmcoau.Clearing,
) -> Tuple[_Bids, _Asks, Set[str]]:
    """
    Find what the auction left unallocated.

    :return: bids with unmet demand, asks with spare capacity, and restricted
        sellers that used their one fill
    """
    bid_tasks, ask_tasks = _filled_tasks(clearing)
    open_bids = {i: b for i, b in bids.items() if bid_tasks[i] < b.n_tasks}
    open_asks = {i: a for i, a in asks.items() if ask_tasks[i] < a.n_tasks}
    used_sellers = {asks[f.ask_id].seller_id for f in clearing.fills}
    return open_bids, open_asks, used_sellers & restricted


def _check_each_fill(
    bids: _Bids, asks: _Asks, clearing: rnmcoau.Clearing
) -> List[str]:
    """
    Check that each fill is positive, compatible, and within both price limits.
    """
    violations = []
    price = clearing.price
    for fill in clearing.fills:
        bid = bids[fill.bid_id]
        ask = asks[fill.ask_id]
        orders = f"{fill} {bid} {ask}"
        if fill.n_tasks <= 0:
            violations.append(f"non-positive quantity: {orders}")
        if not _is_compatible(bid, ask):
            violations.append(f"incompatible pair: {orders}")
        if price is None or not ask.p_min <= price <= bid.p_max:
            violations.append(f"price outside a limit: {orders}")
    return violations


def _check_quantities(
    bids: _Bids,
    asks: _Asks,
    restricted: Set[str],
    clearing: rnmcoau.Clearing,
) -> List[str]:
    """
    Check order totals, repeated pairs, and the restricted seller limit.
    """
    violations = []
    pairs = [(fill.bid_id, fill.ask_id) for fill in clearing.fills]
    if len(pairs) != len(set(pairs)):
        violations.append(f"repeated pair: {pairs}")
    bid_tasks, ask_tasks = _filled_tasks(clearing)
    for bid_id, n_tasks in bid_tasks.items():
        if n_tasks > bids[bid_id].n_tasks:
            violations.append(f"over-filled bid {bid_id}: {bids[bid_id]}")
    for ask_id, n_tasks in ask_tasks.items():
        if n_tasks > asks[ask_id].n_tasks:
            violations.append(f"over-filled ask {ask_id}: {asks[ask_id]}")
    filled_sellers = [asks[fill.ask_id].seller_id for fill in clearing.fills]
    for seller_id in restricted:
        if filled_sellers.count(seller_id) > 1:
            violations.append(f"restricted seller filled twice: {seller_id}")
    return violations


def _check_price(
    bids: _Bids, asks: _Asks, clearing: rnmcoau.Clearing
) -> List[str]:
    """
    Check that the price is the midpoint of the matched limits, if any.
    """
    lower, upper = _price_limits(bids, asks, clearing)
    if clearing.fills:
        is_right = clearing.price is not None and math.isclose(
            clearing.price, (lower + upper) / 2
        )
    else:
        is_right = clearing.price is None
    message = f"price={clearing.price} for limits [{lower}, {upper}]"
    return [] if is_right else [message]


def _check_no_trade_left(
    bids: _Bids,
    asks: _Asks,
    restricted: Set[str],
    clearing: rnmcoau.Clearing,
) -> List[str]:
    """
    Check that no feasible trade remains between unfilled orders.
    """
    open_bids, open_asks, used_sellers = _find_leftovers(
        bids, asks, restricted, clearing
    )
    lower, upper = _price_limits(bids, asks, clearing)
    return [
        f"trade left open: bid {bid_id}={bid} ask {ask_id}={ask}"
        for bid_id, bid in open_bids.items()
        for ask_id, ask in open_asks.items()
        if ask.seller_id not in used_sellers
        and _is_compatible(bid, ask)
        and max(lower, ask.p_min) <= min(upper, bid.p_max)
    ]


def _check_priority(
    bids: _Bids,
    asks: _Asks,
    restricted: Set[str],
    clearing: rnmcoau.Clearing,
) -> List[str]:
    """
    Check that better prices go first and the order id breaks ties.
    """
    open_bids, open_asks, used_sellers = _find_leftovers(
        bids, asks, restricted, clearing
    )
    violations = []
    for fill in clearing.fills:
        bid = bids[fill.bid_id]
        ask = asks[fill.ask_id]
        # No compatible ask ranked ahead of the chosen one has spare capacity.
        for ask_id, other_ask in open_asks.items():
            ranks_ahead = (other_ask.p_min, ask_id) < (ask.p_min, fill.ask_id)
            # A restricted seller's own fill did not yet block its better asks.
            is_available = (
                other_ask.seller_id not in used_sellers
                or other_ask.seller_id == ask.seller_id
            )
            if ranks_ahead and is_available and _is_compatible(bid, other_ask):
                violations.append(f"ask {ask_id}={other_ask} skipped: {fill}")
        # No compatible bid ranked ahead of the served one is left unfilled.
        for bid_id, other_bid in open_bids.items():
            ranks_ahead = (-other_bid.p_max, bid_id) < (-bid.p_max, fill.bid_id)
            if ranks_ahead and _is_compatible(other_bid, ask):
                violations.append(f"bid {bid_id}={other_bid} skipped: {fill}")
    return violations


def _find_violations(
    bids: _Bids,
    asks: _Asks,
    restricted: Set[str],
    clearing: rnmcoau.Clearing,
) -> List[str]:
    """
    List every auction invariant that a clearing breaks.

    :return: one message per violation, naming the offending orders
    """
    return (
        _check_each_fill(bids, asks, clearing)
        + _check_quantities(bids, asks, restricted, clearing)
        + _check_price(bids, asks, clearing)
        + _check_no_trade_left(bids, asks, restricted, clearing)
        + _check_priority(bids, asks, restricted, clearing)
    )


# #############################################################################
# Test_clear_tier
# #############################################################################


class Test_clear_tier(hunitest.TestCase):
    """
    Test `compatible_auction.clear_tier()`.
    """

    def helper(
        self,
        bids: _Bids,
        asks: _Asks,
        expected: rnmcoau.Clearing,
        *,
        single_fill_sellers: Optional[Set[str]] = None,
    ) -> None:
        """
        Clear a book and compare the whole result.

        :param bids: bids keyed by order id
        :param asks: asks keyed by order id
        :param expected: expected price and fills
        :param single_fill_sellers: sellers limited to one allocation
        """
        # Run test.
        actual = rnmcoau.clear_tier(bids, asks, single_fill_sellers)
        # Check outputs.
        self.assert_equal(str(actual), str(expected))

    def test1(self) -> None:
        """
        Reject the cheapest incompatible ask and preserve every price limit.
        """
        # Prepare inputs.
        bids = {11: _bid(2, 10, l_max=1), 12: _bid(2, 5)}
        asks = {
            21: _ask(2, 1, seller_id="slow", l_typical=2),
            22: _ask(2, 8, seller_id="fast"),
        }
        # Prepare outputs: accepting the second bid would violate ask 22's price.
        expected = rnmcoau.Clearing(9.0, [rnmcoau.OrderFill(11, 22, 2)])
        # Run test.
        self.helper(bids, asks, expected)

    def test2(self) -> None:
        """
        Skip a cheaper ask from another tier.
        """
        # Prepare inputs.
        bids = {11: _bid(1, 10)}
        asks = {21: _ask(1, 1, tier="frontier"), 22: _ask(1, 6)}
        # Prepare outputs.
        expected = rnmcoau.Clearing(8.0, [rnmcoau.OrderFill(11, 22, 1)])
        # Run test.
        self.helper(bids, asks, expected)

    def test3(self) -> None:
        """
        Skip a cheaper ask that is too slow.
        """
        # Prepare inputs.
        bids = {11: _bid(1, 10, l_max=2)}
        asks = {21: _ask(1, 1, l_typical=2.01), 22: _ask(1, 6, l_typical=2)}
        # Prepare outputs.
        expected = rnmcoau.Clearing(8.0, [rnmcoau.OrderFill(11, 22, 1)])
        # Run test.
        self.helper(bids, asks, expected)

    def test4(self) -> None:
        """
        Skip a cheaper ask that is not reliable enough.
        """
        # Prepare inputs.
        bids = {11: _bid(1, 10, r_min=0.9)}
        asks = {21: _ask(1, 1, r_typical=0.89), 22: _ask(1, 6, r_typical=0.9)}
        # Prepare outputs.
        expected = rnmcoau.Clearing(8.0, [rnmcoau.OrderFill(11, 22, 1)])
        # Run test.
        self.helper(bids, asks, expected)

    def test5(self) -> None:
        """
        Trade when latency, reliability, and price all equal the limits.
        """
        # Prepare inputs.
        bids = {11: _bid(1, 7, l_max=2, r_min=0.9)}
        asks = {21: _ask(1, 7, l_typical=2, r_typical=0.9)}
        # Prepare outputs.
        expected = rnmcoau.Clearing(7.0, [rnmcoau.OrderFill(11, 21, 1)])
        # Run test.
        self.helper(bids, asks, expected)

    def test6(self) -> None:
        """
        Return no fills and no price for a non-crossing book.
        """
        # Prepare inputs.
        bid_list, ask_list = rnmascen.make_no_cross_scenario()
        bids = dict(enumerate(bid_list, 1))
        asks = dict(enumerate(ask_list, 1))
        # Prepare outputs.
        expected = rnmcoau.Clearing(None, [])
        # Run test.
        self.helper(bids, asks, expected)

    def test7(self) -> None:
        """
        Return no fills and no price for a book without sellers.
        """
        # Prepare inputs.
        bids = {11: _bid(1, 10)}
        asks: _Asks = {}
        # Prepare outputs.
        expected = rnmcoau.Clearing(None, [])
        # Run test.
        self.helper(bids, asks, expected)

    def test8(self) -> None:
        """
        Price at the midpoint of all matched limits, not of the last pair.
        """
        # Prepare inputs: only ask 22 is fast enough for bid 11.
        bids = {11: _bid(1, 12, l_max=1), 12: _bid(1, 10)}
        asks = {21: _ask(1, 1, l_typical=2), 22: _ask(1, 9)}
        # Prepare outputs: the last pair's midpoint, 5.5, is below ask 22.
        fills = [rnmcoau.OrderFill(11, 22, 1), rnmcoau.OrderFill(12, 21, 1)]
        expected = rnmcoau.Clearing(9.5, fills)
        # Run test.
        self.helper(bids, asks, expected)

    def test9(self) -> None:
        """
        Let a small earlier match shut out a larger lower bid (D22).
        """
        # Prepare inputs: only the expensive ask is fast enough for bid 11.
        bids = {11: _bid(1, 10, l_max=1), 12: _bid(100, 5)}
        asks = {21: _ask(100, 1, l_typical=2), 22: _ask(1, 9)}
        # Prepare outputs: bid 12 and ask 21 cross, but not at 9 or more.
        expected = rnmcoau.Clearing(9.5, [rnmcoau.OrderFill(11, 22, 1)])
        # Run test.
        self.helper(bids, asks, expected)

    def test10(self) -> None:
        """
        Split orders of one buyer and one seller without over-allocating any.
        """
        # Prepare inputs.
        bids = {11: _bid(5, 10), 12: _bid(5, 10)}
        asks = {21: _ask(3, 2), 22: _ask(4, 4)}
        # Prepare outputs: bid 12 is only partially filled.
        fills = [
            rnmcoau.OrderFill(11, 21, 3),
            rnmcoau.OrderFill(11, 22, 2),
            rnmcoau.OrderFill(12, 22, 2),
        ]
        expected = rnmcoau.Clearing(7.0, fills)
        # Run test.
        self.helper(bids, asks, expected)

    def test11(self) -> None:
        """
        Serve the highest bid from the cheapest ask regardless of order id.
        """
        # Prepare inputs.
        bids = {11: _bid(1, 6), 12: _bid(1, 10)}
        asks = {21: _ask(1, 4), 22: _ask(1, 2)}
        # Prepare outputs.
        fills = [rnmcoau.OrderFill(12, 22, 1), rnmcoau.OrderFill(11, 21, 1)]
        expected = rnmcoau.Clearing(5.0, fills)
        # Run test.
        self.helper(bids, asks, expected)

    def test12(self) -> None:
        """
        Break price ties by order id, not by insertion order.
        """
        # Prepare inputs: higher ids are inserted first.
        bids = {12: _bid(1, 10), 11: _bid(1, 10)}
        asks = {22: _ask(1, 4), 21: _ask(1, 4)}
        # Prepare outputs.
        fills = [rnmcoau.OrderFill(11, 21, 1), rnmcoau.OrderFill(12, 22, 1)]
        expected = rnmcoau.Clearing(7.0, fills)
        # Run test.
        self.helper(bids, asks, expected)

    def test13(self) -> None:
        """
        Give a restricted seller one fill across its asks and across bids.
        """
        # Prepare inputs.
        bids = {11: _bid(5, 10), 12: _bid(5, 10)}
        asks = {
            21: _ask(2, 1, seller_id="probation"),
            22: _ask(9, 2, seller_id="probation"),
            23: _ask(9, 4),
        }
        # Prepare outputs.
        fills = [
            rnmcoau.OrderFill(11, 21, 2),
            rnmcoau.OrderFill(11, 23, 3),
            rnmcoau.OrderFill(12, 23, 5),
        ]
        expected = rnmcoau.Clearing(7.0, fills)
        # Run test.
        self.helper(bids, asks, expected, single_fill_sellers={"probation"})

    def test14(self) -> None:
        """
        Keep every auction invariant on seeded random books.
        """
        # Prepare inputs.
        seeds = range(_N_BOOKS)
        # Prepare outputs: the books must exercise these cases.
        expected_cases = ["no_trade", "restricted_fill", "split_bid"]
        cases: Set[str] = set()
        for seed in seeds:
            bids, asks, restricted = _make_book(seed)
            # Run test.
            actual = rnmcoau.clear_tier(bids, asks, restricted)
            # Check outputs: a failure prints the seed and the whole book.
            violations = _find_violations(bids, asks, restricted, actual)
            book = (
                f"seed={seed}\nbids={bids}\nasks={asks}\n"
                f"restricted={restricted}\n{actual}"
            )
            self.assertEqual(violations, [], book)
            cases |= _name_cases(asks, restricted, actual)
        # Guard against a generator that stops producing interesting books.
        self.assert_equal(str(sorted(cases)), str(expected_cases))

    def test15(self) -> None:
        """
        Ignore insertion order and leave the inputs unchanged.
        """
        # Prepare inputs.
        seeds = range(_N_BOOKS)
        for seed in seeds:
            bids, asks, restricted = _make_book(seed)
            reversed_bids = dict(reversed(bids.items()))
            reversed_asks = dict(reversed(asks.items()))
            # Prepare outputs.
            expected_inputs = repr((bids, asks, restricted))
            # Run test.
            actual = rnmcoau.clear_tier(bids, asks, restricted)
            reordered = rnmcoau.clear_tier(
                reversed_bids, reversed_asks, restricted
            )
            # Check outputs.
            self.assertEqual(reordered, actual, f"seed={seed}")
            inputs = repr((bids, asks, restricted))
            self.assertEqual(inputs, expected_inputs, f"seed={seed}")
