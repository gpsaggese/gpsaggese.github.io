"""Synthetic DoWhy demonstration with a known effect and measured confounding.

Every row generated here is synthetic. This example teaches the API; it is not
evidence about oil shocks or airline stocks.
"""

from __future__ import annotations

import numpy as np
import networkx as nx
import pandas as pd
from dowhy import CausalModel


TRUE_EFFECT = 2.0


def make_data(n: int = 4_000, seed: int = 610) -> pd.DataFrame:
    """Generate Z -> T, Z -> Y, T -> Y data with a known unit effect."""
    rng = np.random.default_rng(seed)
    confounder = rng.normal(size=n)
    treatment = 0.8 * confounder + rng.normal(size=n)
    outcome = TRUE_EFFECT * treatment + 1.5 * confounder + rng.normal(size=n)
    return pd.DataFrame(
        {
            "confounder": confounder,
            "treatment": treatment,
            "outcome": outcome,
        }
    )


def build_graph() -> nx.DiGraph:
    """Return the assumed measured-confounding graph Z -> T, Z -> Y, T -> Y."""
    return nx.DiGraph(
        [
            ("confounder", "treatment"),
            ("confounder", "outcome"),
            ("treatment", "outcome"),
        ]
    )


def run_demo(n: int = 4_000, seed: int = 610) -> dict[str, float | int | str]:
    """Estimate the synthetic effect with DoWhy and a matching OLS calculation."""
    data = make_data(n=n, seed=seed)
    model = CausalModel(
        data=data,
        treatment="treatment",
        outcome="outcome",
        graph=build_graph(),
        proceed_when_unidentifiable=False,
    )
    estimand = model.identify_effect()
    estimate = model.estimate_effect(
        estimand,
        method_name="backdoor.linear_regression",
        control_value=0,
        treatment_value=1,
    )

    naive = float(np.linalg.lstsq(
        np.column_stack([np.ones(n), data["treatment"]]),
        data["outcome"],
        rcond=None,
    )[0][1])
    design = np.column_stack(
        [np.ones(n), data["treatment"], data["confounder"]]
    )
    adjusted = float(np.linalg.lstsq(design, data["outcome"], rcond=None)[0][1])
    return {
        "rows": n,
        "true_unit_effect": TRUE_EFFECT,
        "naive_unadjusted_slope": naive,
        "dowhy_backdoor_linear_regression": float(estimate.value),
        "matching_adjusted_ols_slope": adjusted,
        "estimand": "one-unit increase in continuous treatment",
    }


if __name__ == "__main__":
    import json

    print(json.dumps(run_demo(), indent=2))
