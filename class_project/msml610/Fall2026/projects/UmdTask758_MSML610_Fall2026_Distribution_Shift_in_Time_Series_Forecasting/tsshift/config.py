"""
All the parameters of the study.

The thresholds of the hypotheses are the ones written in `progress.md` on Dec 2.
`T0_DATE_SPRING`, `SCALED`, and `N_BOOT_FLIPS` were added on Dec 3.

Import as:

import tsshift.config as tconfig
"""

import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
CACHE_DIR = RESULTS_DIR / "cache"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"

SEED = 0

# Windows, in observations.
CONTEXT = 128
HORIZON = 30
HORIZONS = (1, 7, 14, 30)
MAIN_HORIZON = 7
# Observations between the end of the training data and the shift. They give the
# in-distribution error and calibrate the alarms.
CLEAN = 400
TRANSITION = 28
SETTLED = 100

# The shift date of the real data is after the release of all the models.
T0_DATE = "2025-10-15"
# Control: the same study on data that the models may have been trained on.
T0_DATE_OLD = "2023-10-15"
# Control: another season. It is before the release of TimesFM 2.5.
T0_DATE_SPRING = "2025-03-15"
DATES = {"main": T0_DATE, "old": T0_DATE_OLD, "spring": T0_DATE_SPRING}

PERIOD = {"synthetic": 7, "energy": 7, "finance": 5, "weather": 7}
# Period of the pattern that the temporal shift reverses.
TEMPORAL_PERIOD = {"synthetic": 7, "energy": 7, "finance": 5, "weather": 365}
REAL_DATASETS = ("energy", "finance", "weather")
DATASETS = ("synthetic",) + REAL_DATASETS

SEVERITIES = (0.25, 0.5, 1.0)
SERIES_SHIFTS = ("covariate", "concept", "temporal")
LABEL_SEVERITIES = (0.25, 0.5, 1.0)
SHIFTS = SERIES_SHIFTS + ("label",)

CLASSICAL = ("arima", "prophet", "esn")
FOUNDATION = ("chronos_bolt", "timesfm", "moirai")
# Ablation: classical models that normalize each window.
SCALED = ("arima_scaled", "esn_scaled")
MODELS = ("snaive",) + CLASSICAL + FOUNDATION

# Synthetic data.
N_SYNTH_SHIFT = 20
SYNTH_LENGTH = 2100
SYNTH_T0 = 1800

# Detection.
REFERENCE = 90
MONITOR = 60
RECENT = 20
TARGET_FPR = 0.05
DETECTORS = ("ks", "wasserstein", "adwin", "ddm")

# Decision thresholds of the hypotheses.
Q1_MIN_W = 0.7
Q2_EQUIVALENCE = 0.10
Q3_MAX_MISS = 0.20
Q4_MAX_ERROR_LOSS = 0.05
Q4_MIN_RETRAIN_SAVING = 0.30
N_BOOT = 2000
# The Bonferroni correction of the flips needs a quantile of 0.04%.
N_BOOT_FLIPS = 50000

# Retraining.
RETRAIN_WINDOW = 180
RETRAIN_EVERY = 30
RETRAIN_DELAY = 14

BALANCING_AUTHORITIES = (
    "PJM",
    "MISO",
    "ERCO",
    "CISO",
    "NYIS",
    "ISNE",
    "SWPP",
    "BPAT",
    "DUK",
    "FPL",
    "SOCO",
    "TVA",
)
TICKERS = (
    "SPY",
    "QQQ",
    "IWM",
    "EFA",
    "EEM",
    "TLT",
    "GLD",
    "USO",
    "XLE",
    "XLF",
    "AAPL",
    "JPM",
)
STATIONS = {
    "DCA": "USW00013743",
    "NYC": "USW00094728",
    "ORD": "USW00094846",
    "LAX": "USW00023174",
    "MIA": "USW00012839",
    "DEN": "USW00003017",
    "SEA": "USW00024233",
    "PHX": "USW00023183",
    "ATL": "USW00013874",
    "BOS": "USW00014739",
    "MSP": "USW00014922",
    "IAH": "USW00012960",
}
