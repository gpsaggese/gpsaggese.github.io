"""Check the identification claim made by the mechanism diagrams."""

import unittest

from dowhy import CausalModel

from dowhy_oil_utils import build_mechanism_graph, make_synthetic_panel


class MechanismIdentificationTest(unittest.TestCase):
    def identify(self, *, hidden_common_cause):
        panel, _, _ = make_synthetic_panel(n_months=120, seed=610)
        # Only treatment and outcome are observed in the empirical model.
        # The conceptual channel nodes are not measured adjustment variables.
        model = CausalModel(
            data=panel[["shock_sd", "portfolio_return_pct"]],
            treatment="shock_sd",
            outcome="portfolio_return_pct",
            graph=build_mechanism_graph(hidden_common_cause=hidden_common_cause),
        )
        return model.identify_effect(proceed_when_unidentifiable=False)

    def test_total_effect_is_identified_under_baseline_exogeneity(self):
        identified = self.identify(hidden_common_cause=False)
        self.assertIsNotNone(identified.estimands.get("backdoor"))
        self.assertEqual(identified.get_backdoor_variables(), [])

    def test_unobserved_common_cause_blocks_backdoor_identification(self):
        identified = self.identify(hidden_common_cause=True)
        self.assertIsNone(identified.estimands.get("backdoor"))


if __name__ == "__main__":
    unittest.main()
