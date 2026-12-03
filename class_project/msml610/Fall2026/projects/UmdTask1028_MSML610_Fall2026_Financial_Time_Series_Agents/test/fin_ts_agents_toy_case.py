"""
A toy FTS-01A case dir for the tests of the executables.

The case has a price path, a hidden variant with more sessions, a pandas
reference, and an independent check with a plain loop.

Import as:

import fin_ts_agents_toy_case as fitatoca
"""

import logging
import os
import pathlib
import subprocess
import sys
from typing import List

_LOG = logging.getLogger(__name__)

_PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SPEC_CODE = """
import fin_ts_agents_types as fitatype

SPEC = fitatype.CaseSpec(
    case_id="FTS-01A",
    family_id="FTS-01",
    title="Toy returns",
    input_files=("prices.csv",),
    outputs=(
        fitatype.OutputSpec(
            file="returns.csv",
            columns={"date": "date", "simple_return": "float"},
            rows="same_as:prices.csv",
            sort_by=("date",),
            nullable=("simple_return",),
            tolerances={"simple_return": fitatype.Tolerance(rtol=1e-9, atol=1e-12)},
        ),
    ),
    visible_params={"n_sessions": 20},
    hidden_variants=(
        fitatype.VariantSpec(
            variant_no=1,
            params={"n_sessions": 30},
            edge_cases=("first_row",),
            structural_change="longer series",
        ),
    ),
    edge_cases=("first_row",),
)
"""

DATA_CODE = """
import pandas as pd

import fin_ts_agents_datagen as fitadata


def build_variant(spec, variant, rng):
    n = variant.params["n_sessions"]
    dates = fitadata.make_calendar("2026-01-05", n, [])
    prices = fitadata.simulate_gbm_prices(rng, n, 100.0, 0.08, 0.2)
    return {"prices.csv": pd.DataFrame({"date": dates, "close": prices})}
"""

REFERENCE_CODE = """
import argparse
import os

import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--input_dir", required=True)
parser.add_argument("--output_dir", required=True)
args = parser.parse_args()
df = pd.read_csv(os.path.join(args.input_dir, "prices.csv"))
df["simple_return"] = df["close"] / df["close"].shift(1) - 1
os.makedirs(args.output_dir, exist_ok=True)
df[["date", "simple_return"]].to_csv(
    os.path.join(args.output_dir, "returns.csv"), index=False, float_format="%.17g"
)
"""

CHECK_CODE = """
import argparse
import csv
import math
import os

parser = argparse.ArgumentParser()
parser.add_argument("--input_dir", required=True)
parser.add_argument("--output_dir", required=True)
args = parser.parse_args()
with open(os.path.join(args.input_dir, "prices.csv")) as file:
    rows = list(csv.DictReader(file))
os.makedirs(args.output_dir, exist_ok=True)
with open(os.path.join(args.output_dir, "returns.csv"), "w") as file:
    file.write("date,simple_return\\n")
    for i, row in enumerate(rows):
        value = ""
        if i > 0:
            curr, prev = float(row["close"]), float(rows[i - 1]["close"])
            value = repr(curr / prev - 1)
        file.write(f"{row['date']},{value}\\n")
"""

# A wrong check: log returns instead of simple returns.
WRONG_CHECK_CODE = CHECK_CODE.replace(
    "repr(curr / prev - 1)", "repr(math.log(curr / prev))"
)


def write_toy_case(root: pathlib.Path, *, check_code: str = CHECK_CODE) -> str:
    """
    Write the toy case dir under `root`.

    :param check_code: code of `fts_01a_check.py`
    :return: the cases dir
    """
    case_dir = root / "cases" / "fts_01a"
    case_dir.mkdir(parents=True)
    files = {
        "fts_01a_spec.py": SPEC_CODE,
        "fts_01a_data.py": DATA_CODE,
        "fts_01a_reference.py": REFERENCE_CODE,
        "fts_01a_check.py": check_code,
    }
    for name, code in files.items():
        (case_dir / name).write_text(code, encoding="utf-8")
    return str(root / "cases")


def run_executable(name: str, args: List[str]) -> subprocess.CompletedProcess:
    """
    Run an executable of the project dir with the given arguments.

    :param name: file name, e.g., `fin_ts_agents_generate_data.py`
    """
    cmd = [sys.executable, os.path.join(_PROJECT_DIR, name), *args]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return result
