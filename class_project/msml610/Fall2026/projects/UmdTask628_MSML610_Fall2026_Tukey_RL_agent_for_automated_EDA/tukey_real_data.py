"""
Real data for Milestone 4: the Sachs et al. (2005) cells and the diabetes data.

- Sachs: 11 phosphoproteins and phospholipids measured in single T cells
  (Zenodo 10.5281/zenodo.7681811, CC BY 4.0). `cd3cd28.csv` (853 cells,
  CD3 and CD28 stimulation) is the evaluation file; `cd3cd28_icam2.csv` (902
  cells, ICAM-2 added) is used only for label-free calibration. The two
  available reference graphs differ: bnlearn's 17-arc DAG (Sachs et al.'s
  own reconstruction) and the record's 20-edge `GroundTruth.csv` (origin not
  documented), which contains the 2-cycle PIP3 <-> PKA. Neither is a verified
  ground truth (Mooij and Heskes 2013; Mooij et al. 2020), so the evaluation
  reports agreement with each and claims nothing more; only the final
  evaluation loads them
- Diabetes (Efron et al. 2004, bundled with scikit-learn): 442 patients, 10
  baseline variables and disease progression one year later (`y`); there is
  no reference graph, so the evaluation uses label-free metrics and the domain
  constraints of `diabetes_violations()`

The preprocessing is fixed in advance: Sachs values are log-transformed
(Mooij et al. 2020, footnote 31) after a floor at the detector limit 1, below
which the measurements are already censored (Mooij and Heskes 2013); every
dataset is split by a seeded row permutation and standardized with training
statistics, as the synthetic instances are.

Import as:

import tukey_real_data as treal
"""

import hashlib
import logging
import os
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import sklearn.datasets as skdata

import helpers.hdbg as hdbg

_LOG = logging.getLogger(__name__)

_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
# Column order of every Sachs file.
SACHS_VARIABLES = (
    "Raf",
    "Mek",
    "Plcg",
    "PIP2",
    "PIP3",
    "Erk",
    "Akt",
    "PKA",
    "PKC",
    "P38",
    "Jnk",
)
# SHA-256 of the committed files, checked on every load.
_SHA256 = {
    "sachs/cd3cd28.csv": (
        "07087f7020995980f998b6683a85bb974b6e129cd4ce3a8cd55633ab79b814d0"
    ),
    "sachs/cd3cd28_icam2.csv": (
        "66f2c413ebd3414c5cbea2d3e6206dec8dace0503f6b48b0f31935e740734f80"
    ),
    "sachs/zenodo_ground_truth.csv": (
        "67b05a985ce34957a9e7b482487600252585196059d446212819e28f2cc3f9cb"
    ),
    "sachs/bnlearn_arcs.csv": (
        "157447d734e40a908f496c059d1216eacb3d626743757374b4afab45c848dd8a"
    ),
}
DIABETES_VARIABLES = (
    "age",
    "sex",
    "bmi",
    "bp",
    "s1",
    "s2",
    "s3",
    "s4",
    "s5",
    "s6",
    "y",
)


def _checked_path(rel_path: str) -> str:
    """
    Return the path of a committed data file after checking its hash.

    :param rel_path: path relative to `data/`
    :return: absolute path
    """
    path = os.path.join(_DATA_DIR, rel_path)
    with open(path, "rb") as file:
        digest = hashlib.sha256(file.read()).hexdigest()
    hdbg.dassert_eq(digest, _SHA256[rel_path], "File '%s' changed", rel_path)
    return path


def load_sachs(condition: str) -> pd.DataFrame:
    """
    Load one Sachs condition on its raw scale.

    :param condition: "cd3cd28" (evaluation) or "cd3cd28_icam2" (calibration)
    :return: one row per cell, columns `SACHS_VARIABLES`
    """
    hdbg.dassert_in(condition, ("cd3cd28", "cd3cd28_icam2"), "Unknown condition")
    df = pd.read_csv(_checked_path(f"sachs/{condition}.csv"))
    hdbg.dassert_eq(
        tuple(df.columns),
        SACHS_VARIABLES,
        "The reference graphs index the variables by this order",
    )
    return df


def preprocess_sachs(values: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    Floor at the detector limit 1 and take the natural log.

    The files are already censored at the limit (their minimum is exactly 1),
    so the floor only guards against other inputs.

    :param values: raw measurements
    :return: transformed values and the fraction of entries at the limit
    """
    at_limit = values <= 1.0
    x = np.log(np.maximum(values, 1.0))
    return x, float(at_limit.mean())


def split_rows(
    x: np.ndarray, seed: int, *, test_frac: float = 0.33
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Split rows with a seeded permutation, then standardize with train stats.

    :param x: data, one row per sample
    :param seed: seed of the permutation
    :param test_frac: fraction of rows held out
    :return: training rows and test rows
    """
    rows = np.random.default_rng(seed).permutation(x.shape[0])
    cut = int(x.shape[0] * (1 - test_frac))
    x_train, x_test = x[rows[:cut]], x[rows[cut:]]
    mean, std = x_train.mean(axis=0), x_train.std(axis=0)
    return (x_train - mean) / std, (x_test - mean) / std


def load_sachs_reference(source: str, *, allow: bool = False) -> np.ndarray:
    """
    Load a Sachs reference graph as an adjacency over `SACHS_VARIABLES`.

    Only the final evaluation passes `allow=True`, so no development or
    calibration step can be steered by a reference.

    :param source: "bnlearn" (17-arc DAG) or "zenodo" (20 edges with the
        2-cycle PIP3 <-> PKA)
    :param allow: True only in the final evaluation
    :return: `B[i, j] = 1` for each reference edge i -> j
    """
    hdbg.dassert(allow, "The Sachs reference is loaded only by the final run")
    file_name = {
        "bnlearn": "bnlearn_arcs.csv",
        "zenodo": "zenodo_ground_truth.csv",
    }
    hdbg.dassert_in(source, file_name, "Unknown Sachs reference")
    edges = pd.read_csv(_checked_path(f"sachs/{file_name[source]}"))
    index = {name: k for k, name in enumerate(SACHS_VARIABLES)}
    B = np.zeros((len(SACHS_VARIABLES), len(SACHS_VARIABLES)), dtype=int)
    for parent, child in zip(edges["from"], edges["to"]):
        B[index[parent], index[child]] = 1
    return B


def load_diabetes_data() -> pd.DataFrame:
    """
    Load the diabetes data on its original scale.

    :return: 442 rows, columns `DIABETES_VARIABLES` (the last is the target)
    """
    data = skdata.load_diabetes(scaled=False)
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df["y"] = data.target
    hdbg.dassert_eq(
        tuple(df.columns),
        DIABETES_VARIABLES,
        "The domain constraints index the variables by this order",
    )
    return df


def diabetes_violations(A: np.ndarray) -> Dict[str, int]:
    """
    Count the diabetes-graph edges that domain knowledge rules out.

    - Into `age` or `sex`: nothing measured here causes them
    - Out of `y`: progression one year later cannot cause baseline values
    - From `s4` (total cholesterol / HDL, computed from `s1` and `s3`) into
      `s1` or `s3`

    Directed edges are definite violations. A pair with both entries set (a
    PDAG's undirected edge, or a bidirected conflict) leaves the direction
    open: it counts once per rule that one of its directions would break, as
    a possible violation, except a pair between `age` and `sex`, which breaks
    the first rule in either direction and is definite.

    :param A: directed adjacency or PDAG over `DIABETES_VARIABLES`
    :return: definite violation counts per rule and in `total`, and the
        possible ones as `possible_<rule>` and `possible_total`
    """
    index = {name: k for k, name in enumerate(DIABETES_VARIABLES)}
    A = np.asarray(A).astype(bool)
    directed = A & ~A.T
    two_way = np.triu(A & A.T, 1)
    two_way = two_way | two_way.T
    age, sex, y = index["age"], index["sex"], index["y"]
    s4, s1, s3 = index["s4"], index["s1"], index["s3"]
    # Either direction of an age - sex pair points into a demographic.
    age_sex = int(two_way[age, sex])
    violations = {
        "into_age_or_sex": int(directed[:, age].sum() + directed[:, sex].sum())
        + age_sex,
        "out_of_y": int(directed[y, :].sum()),
        # Booleans are cast first: numpy adds two booleans as a logical or.
        "s4_into_s1_or_s3": int(directed[s4, s1]) + int(directed[s4, s3]),
    }
    # Pairs touching age or sex, each once (the age - sex pair is definite).
    demographics = np.zeros(A.shape, dtype=bool)
    demographics[:, [age, sex]] = True
    demographics = np.triu(demographics | demographics.T, 1)
    possible = {
        "into_age_or_sex": int((two_way & demographics).sum()) - age_sex,
        "out_of_y": int(two_way[y, :].sum()),
        "s4_into_s1_or_s3": int(two_way[s4, s1]) + int(two_way[s4, s3]),
    }
    violations["total"] = sum(violations.values())
    for rule, count in possible.items():
        violations[f"possible_{rule}"] = count
    violations["possible_total"] = sum(possible.values())
    return violations
