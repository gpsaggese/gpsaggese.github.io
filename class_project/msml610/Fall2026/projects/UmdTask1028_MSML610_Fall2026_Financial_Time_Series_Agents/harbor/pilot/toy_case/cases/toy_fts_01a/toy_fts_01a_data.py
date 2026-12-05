"""
Data builder of the toy case: one geometric Brownian motion price path.

Import as:

import toy_fts_01a_data as tofda
"""

from typing import Dict

import fin_ts_agents_datagen as fitadata
import numpy as np
import pandas as pd


def build_variant(
    spec, variant, rng: np.random.Generator
) -> Dict[str, pd.DataFrame]:
    """
    Return the input frames of one variant, by file name.
    """
    _ = spec
    n_sessions = variant.params["n_sessions"]
    dates = fitadata.make_calendar("2026-01-05", n_sessions, [])
    prices = fitadata.simulate_gbm_prices(rng, n_sessions, 100.0, 0.08, 0.2)
    frames = {"prices.csv": pd.DataFrame({"date": dates, "close": prices})}
    return frames
