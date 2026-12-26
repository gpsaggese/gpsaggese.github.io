"""
Test the MVP compatibility filter and feasible clearing interval.
"""

import helpers.hunit_test as hunitest

import research.Noesis.market.batch_call_auction as rnbacaau
import research.Noesis.market.compatible_auction as rnmcoau

# #############################################################################
# Test_clear_tier
# #############################################################################


class Test_clear_tier(hunitest.TestCase):
    def test1(self) -> None:
        """
        Reject the cheapest incompatible ask and preserve every price limit.
        """
        # Prepare inputs.
        bids = {
            11: rnbacaau.Bid("buyer", 2, "standard", 1, 0.9, 10),
            12: rnbacaau.Bid("buyer", 2, "standard", 2, 0.9, 5),
        }
        asks = {
            21: rnbacaau.Ask("slow", 2, "standard", 2, 0.95, 1),
            22: rnbacaau.Ask("fast", 2, "standard", 1, 0.95, 8),
        }
        # Run test.
        result = rnmcoau.clear_tier(bids, asks)
        # Check outputs: accepting the second bid would violate ask 22's price.
        expected = rnmcoau.Clearing(9.0, [rnmcoau.OrderFill(11, 22, 2)])
        self.assertEqual(result, expected)
