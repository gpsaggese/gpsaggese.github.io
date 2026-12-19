"""
Utilities of the 2 notebooks of the project.

- `fin_ts_agents.API.ipynb` (functions `api_cell*`): how the benchmark works,
  on its own modules
- `fin_ts_agents.example.ipynb` (functions `ex_cell*`): the research story and
  the results of Experiment 2
- The functions without a cell prefix serve both notebooks

Every function reads only committed files of this dir and writes only to
temporary dirs. No function runs an agent, a model, Harbor, or a saved agent
submission: the saved submissions are read as text or as data.

Import as:

import fin_ts_agents_utils as utils
"""

import hashlib
import importlib.util
import io
import json
import logging
import os
import platform
import re
import subprocess
import sys
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import PIL.Image
from IPython.display import Image

import helpers.hnotebook as hnotebo

_LOG = logging.getLogger(__name__)

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
_TRIALS_DIR = os.path.join(PROJECT_DIR, "experiments", "exp2_trials")
_RELEASE_DIR = os.path.join(PROJECT_DIR, "experiments", "exp2_release")
_FIGURES_DIR = os.path.join(PROJECT_DIR, "experiments", "exp2_figures")
_REGRADE_DIR = os.path.join(PROJECT_DIR, "experiments", "exp2_regrade")
_CASES_DIR = os.path.join(PROJECT_DIR, "cases")
for _path in (PROJECT_DIR, _TRIALS_DIR, _FIGURES_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import fin_ts_agents_check_format as fitachfo  # noqa: E402
import fin_ts_agents_diagnostics as fitadiag  # noqa: E402
import fin_ts_agents_exp2_results as fitaer  # noqa: E402
import fin_ts_agents_generate_data as fitagda  # noqa: E402
import fin_ts_agents_types as fitatype  # noqa: E402

# The 3 configurations of Experiment 2, in the order of every table.
CONFIGS = ["A5i16", "A7i16", "A8b"]
FRAMEWORKS = {"A5i16": "Goose", "A7i16": "OpenCode", "A8b": "OpenHands"}
# The 8 cases of Experiment 2.
CASES = [
    "FTS-01A",
    "FTS-01B",
    "FTS-02A",
    "FTS-03A",
    "FTS-04A",
    "FTS-05A",
    "FTS-07A",
    "FTS-09A",
]
# The package versions that built the frozen bundles and drew the figures.
FROZEN_VERSIONS = {
    "python": "3.12",
    "numpy": "2.5.5",
    "pandas": "3.1.2",
    "matplotlib": "3.11.2",
}


def init_loggers(notebook_log: logging.Logger) -> None:
    hnotebo.init_loggers(notebook_log, utils_log=_LOG)


# #############################################################################
# Shared helpers
# #############################################################################


def load_json(rel_path: str) -> Any:
    """
    Load a committed JSON file.

    :param rel_path: path relative to the project dir
    :return: the parsed content
    """
    with open(os.path.join(PROJECT_DIR, rel_path), encoding="utf-8") as file:
        return json.load(file)


def _sha256(path: str) -> str:
    with open(path, "rb") as file:
        return hashlib.sha256(file.read()).hexdigest()


def _load_case_module(case_id: str, kind: str) -> Any:
    """
    Import a module of a case dir, e.g., the spec or the reference.

    :param case_id: e.g., `FTS-01A`
    :param kind: `spec`, `reference`, `check`, or `data`
    :return: the module
    """
    name = fitatype.get_case_name(case_id)
    path = os.path.join(_CASES_DIR, name, f"{name}_{kind}.py")
    spec = importlib.util.spec_from_file_location(f"{name}_{kind}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _read_csv(path: str) -> pd.DataFrame:
    # Keep the dates as text, as the references do.
    return pd.read_csv(path, dtype={"date": str})


def _variant_dir(data_dir: str, case_id: str, variant: str) -> str:
    return fitatype.get_variant_dir(data_dir, case_id, variant)


def _frac(entry: Dict[str, Any]) -> str:
    """
    Format a metric as `numerator / eligible`, with the coverage if partial.
    """
    text = f"{entry['numerator']} / {entry['eligible']}"
    if entry.get("eligible") != entry.get("scheduled"):
        text += f" (coverage {entry['eligible']} / {entry['scheduled']})"
    return text


def get_results() -> List[Dict[str, Any]]:
    """
    Return the committed record of each of the 48 trials of Experiment 2.
    """
    return load_json("experiments/exp2_trials/results.json")["trials"]


def get_metrics() -> Dict[str, Any]:
    """
    Return the committed metrics of Experiment 2.
    """
    return load_json("experiments/exp2_trials/metrics.json")


def get_task_table() -> pd.DataFrame:
    """
    Return one row per case of Experiment 2, from the frozen case specs.
    """
    rows = []
    for case_id in CASES:
        spec = _load_case_module(case_id, "spec").SPEC
        outputs = "; ".join(
            f"{o.file} ({', '.join(o.columns)})" for o in spec.outputs
        )
        rows.append(
            {
                "case": case_id,
                "family": f"{spec.family_id} {fitatype.FAMILY_NAMES[spec.family_id]}",
                "title": spec.title,
                "inputs": ", ".join(spec.input_files),
                "outputs": outputs,
                "visible_params": json.dumps(spec.visible_params),
                "hidden_variants": len(spec.hidden_variants),
                "edge_cases": ", ".join(spec.edge_cases),
            }
        )
    return pd.DataFrame(rows).set_index("case")


def get_agent_configs() -> pd.DataFrame:
    """
    Return the 3 frozen agent configurations of Experiment 2.
    """
    rows = []
    for config in CONFIGS:
        rec = load_json(f"experiments/exp2_eligibility/{config}.json")
        settings = rec["model_settings"]
        thinking = settings.get("thinking") or {}
        request = thinking.get("setting") or thinking.get("requested", "")
        limit = re.search(r"\d+", str(settings.get("max_output_tokens", "")))
        rows.append(
            {
                "config": config,
                "framework": rec["framework"],
                "version": rec["agent_version"]["requested"],
                "harbor": rec["harbor_version"],
                "harbor_agent": rec["harbor_agent"],
                "model": f"{rec['model_id']} {rec['quantization']}",
                "context_tokens": settings["context_length"],
                "output_limit": limit.group(0) if limit else "not sent",
                "thinking": request.split(":")[0],
            }
        )
    return pd.DataFrame(rows).set_index("config")


# #############################################################################
# API Cell 1.1: The Benchmark Pipeline
# #############################################################################


def api_cell1_1_get_architecture() -> pd.DataFrame:
    """
    Return the stages of the benchmark and the files that implement them.
    """
    stages = [
        (
            "1. Generate data",
            "fin_ts_agents_generate_data.py, fin_ts_agents_datagen.py",
            "Synthetic prices of each case from a master seed",
        ),
        (
            "2. Specify the task",
            "cases/fts_*/fts_*_spec.py, instruction.md",
            "Inputs, output contract, parameters, tolerances",
        ),
        (
            "3. Expected outputs",
            "cases/fts_*/fts_*_reference.py, fts_*_check.py, fin_ts_agents_make_expected.py",
            "A reference and an independent check that must agree",
        ),
        (
            "4. Build the Harbor task",
            "harbor/fin_ts_agents_build_tasks.py, harbor/task_template_exp2/",
            "Agent container, isolated network, separate verifier",
        ),
        (
            "5. Run an agent",
            "harbor/fin_ts_agents_run_capped.py, experiments/exp2_eligibility/",
            "Goose, OpenCode, or OpenHands on qwen3:8b, 600 s",
        ),
        (
            "6. Verify",
            "cases/fts_*/fts_*_verifier.py, fin_ts_agents_grading.py",
            "Tests T1 to T6 in a networkless container; strict reward",
        ),
        (
            "7. Collect and measure",
            "experiments/exp2_trials/fin_ts_agents_exp2_results.py, fin_ts_agents_diagnostics.py",
            "Results, 13 diagnostic metrics, failure labels",
        ),
        (
            "8. Release and regrade",
            "experiments/exp2_release/",
            "Seed, hashes, submissions, model-free regrade",
        ),
    ]
    rows = []
    for stage, files, role in stages:
        first = files.split(",")[0].strip().replace("fts_*", "fts_01a")
        exists = os.path.exists(os.path.join(PROJECT_DIR, first))
        rows.append(
            {"stage": stage, "files": files, "role": role, "found": exists}
        )
    return pd.DataFrame(rows).set_index("stage")


# #############################################################################
# API Cell 2.1: Environment
# #############################################################################


def api_cell2_1_get_environment() -> pd.DataFrame:
    """
    Compare the versions of this kernel with those of the frozen artifacts.
    """
    current = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "matplotlib": matplotlib.__version__,
    }
    rows = []
    for package, frozen in FROZEN_VERSIONS.items():
        rows.append(
            {
                "package": package,
                "this kernel": current[package],
                "frozen artifacts": frozen,
                "same": current[package].startswith(frozen),
            }
        )
    return pd.DataFrame(rows).set_index("package")


# #############################################################################
# API Cell 3.1: The Benchmark Seed
# #############################################################################


def api_cell3_1_read_release_seed() -> int:
    """
    Return the benchmark-only master seed of Experiment 2.
    """
    path = os.path.join(_RELEASE_DIR, "master_seed.txt")
    with open(path, encoding="utf-8") as file:
        return int(file.read().strip())


# #############################################################################
# API Cell 3.2: Generate the Synthetic Data
# #############################################################################


def api_cell3_2_generate_data(
    output_dir: str, master_seed: int, *, case_ids: Optional[List[str]] = None
) -> pd.DataFrame:
    """
    Generate the inputs of the cases with the project generator.

    :param output_dir: a dir outside the project, e.g., a temporary dir
    :param master_seed: the master seed
    :param case_ids: the cases; all 8 by default
    :return: one row per case and variant, from the data manifest
    """
    case_ids = case_ids or CASES
    # Keep the per-file messages of the generator out of the notebook.
    logging.getLogger(fitagda.__name__).setLevel(logging.WARNING)
    manifest = fitagda.generate(
        output_dir, _CASES_DIR, case_ids, master_seed=master_seed
    )
    rows = []
    for case_id, case in manifest["cases"].items():
        for variant, info in case["variants"].items():
            rows.append(
                {
                    "case": case_id,
                    "variant": variant,
                    "rows": max(
                        (f["rows"] or 0) for f in info["files"].values()
                    ),
                    "edge_cases": ", ".join(info["edge_cases"]),
                    "params": json.dumps(info["params"]),
                }
            )
    _LOG.info("data_version=%s", manifest.get("data_version"))
    return pd.DataFrame(rows).set_index(["case", "variant"])


# #############################################################################
# API Cell 3.3: Compare With the Frozen Bundles
# #############################################################################


def api_cell3_3_compare_with_frozen(data_dir: str) -> pd.DataFrame:
    """
    Compare each generated input file with its hash in the frozen bundles.

    :param data_dir: the output dir of `api_cell3_2_generate_data()`
    :return: one row per file, with the regenerated and the frozen sha256
    """
    frozen = load_json("experiments/exp2_release/task_hashes.json")["task_files"]
    rows = []
    for case_id in CASES:
        task = fitatype.get_task_name(case_id)
        case_dir = os.path.join(data_dir, fitatype.get_case_name(case_id))
        for variant in sorted(os.listdir(case_dir)):
            variant_dir = os.path.join(case_dir, variant)
            for name in sorted(os.listdir(variant_dir)):
                key = f"{task}/tests/{variant}/{name}"
                got = _sha256(os.path.join(variant_dir, name))
                rows.append(
                    {
                        "case": case_id,
                        "variant": variant,
                        "file": name,
                        "sha256": got[:12],
                        "matches frozen": frozen.get(key) == got,
                    }
                )
    return pd.DataFrame(rows)


# #############################################################################
# API Cell 3.4: Example Dataset
# #############################################################################


def api_cell3_4_load_prices(
    data_dir: str, case_id: str, variant: str = "visible"
) -> pd.DataFrame:
    """
    Load the price file of a case variant.
    """
    return _read_csv(
        os.path.join(_variant_dir(data_dir, case_id, variant), "prices.csv")
    )


def api_cell3_4_describe_prices(prices: pd.DataFrame) -> pd.Series:
    """
    Summarize a price series with the FTS-01A reference returns.

    :param prices: the columns `date` and `close`
    :return: counts, dates, price statistics, and return statistics
    """
    reference = _load_case_module("FTS-01A", "reference")
    returns = reference.compute_simple_returns(prices)["simple_return"].dropna()
    return pd.Series(
        {
            "sessions": len(prices),
            "first date": prices["date"].min(),
            "last date": prices["date"].max(),
            "close min": prices["close"].min(),
            "close max": prices["close"].max(),
            "close mean": prices["close"].mean(),
            "daily return mean": returns.mean(),
            "daily return std (sample)": returns.std(ddof=1),
            "annualized volatility": returns.std(ddof=1) * np.sqrt(252),
            "largest daily return": returns.max(),
            "smallest daily return": returns.min(),
        }
    )


# #############################################################################
# API Cell 3.5: Visible and Hidden Variants
# #############################################################################


def api_cell3_5_plot_variants(data_dir: str, case_id: str) -> None:
    """
    Plot the closing prices of every variant of a case.
    """
    case_dir = os.path.join(data_dir, fitatype.get_case_name(case_id))
    # The visible variant first, then the hidden ones.
    variants = sorted(os.listdir(case_dir), key=lambda v: (v != "visible", v))
    fig, axes = plt.subplots(
        1, len(variants), figsize=(5 * len(variants), 3.2), squeeze=False
    )
    for ax, variant in zip(axes[0], variants):
        prices = api_cell3_4_load_prices(data_dir, case_id, variant)
        ax.plot(pd.to_datetime(prices["date"]), prices["close"], lw=1)
        ax.set_title(f"{case_id}, {variant}: {len(prices)} sessions")
        ax.set_xlabel("date")
        ax.set_ylabel("close")
        ax.tick_params(axis="x", labelrotation=30)
    fig.suptitle(f"Synthetic prices of {case_id}: the agent sees only 'visible'")
    fig.tight_layout()
    plt.show()


# #############################################################################
# API Cell 3.6: Deterministic Generation
# #############################################################################


def api_cell3_6_check_determinism(
    data_dir: str, other_dir: str, master_seed: int
) -> Tuple[int, int]:
    """
    Generate the data again into another dir and compare every file.

    :return: the number of files and the number of identical files
    """
    api_cell3_2_generate_data(other_dir, master_seed)
    n_files = n_same = 0
    for root, _, names in os.walk(data_dir):
        for name in names:
            path = os.path.join(root, name)
            other = os.path.join(other_dir, os.path.relpath(path, data_dir))
            n_files += 1
            n_same += os.path.exists(other) and _sha256(path) == _sha256(other)
    return n_files, n_same


# #############################################################################
# API Cell 4.2: An Output Contract
# #############################################################################


def api_cell4_2_get_contract(
    case_id: str,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Return the output contract and the tolerances of a case.
    """
    spec = _load_case_module(case_id, "spec").SPEC
    return fitatype.get_contract(spec), fitatype.get_tolerances(spec)


# #############################################################################
# API Cell 5.1: Simple Returns
# #############################################################################


def api_cell5_1_simple_returns(data_dir: str) -> pd.DataFrame:
    """
    Run the FTS-01A reference on its visible input and check the first return.
    """
    prices = api_cell3_4_load_prices(data_dir, "FTS-01A")
    out = _load_case_module("FTS-01A", "reference").compute_simple_returns(
        prices
    )
    out["by hand: P_t / P_(t-1) - 1"] = (
        prices["close"] / prices["close"].shift(1) - 1
    )
    return out.head(5)


# #############################################################################
# API Cell 5.2: Rolling Annualized Volatility
# #############################################################################


def api_cell5_2_rolling_volatility(data_dir: str) -> pd.DataFrame:
    """
    Run the FTS-03A reference on its visible input and plot the result.
    """
    variant_dir = _variant_dir(data_dir, "FTS-03A", "visible")
    prices = _read_csv(os.path.join(variant_dir, "prices.csv"))
    with open(
        os.path.join(variant_dir, "params.json"), encoding="utf-8"
    ) as file:
        params = json.load(file)
    out = _load_case_module("FTS-03A", "reference").compute_rolling_volatility(
        prices, params["window"], params["periods_per_year"]
    )
    fig, ax = plt.subplots(figsize=(9, 3))
    ax.plot(pd.to_datetime(out["date"]), out["rolling_vol"], lw=1.2)
    ax.set_title(
        f"FTS-03A: {params['window']}-return rolling volatility, annualized with"
        f" sqrt({params['periods_per_year']})"
    )
    ax.set_xlabel("date")
    ax.set_ylabel("annualized volatility")
    fig.tight_layout()
    plt.show()
    first = out["rolling_vol"].first_valid_index()
    _LOG.info(
        "first defined row: %s, the row with %s returns", first, params["window"]
    )
    return out.iloc[first - 2 : first + 3]


# #############################################################################
# API Cell 5.3: Chronological Ridge Evaluation
# #############################################################################


def api_cell5_3_ridge_evaluation(data_dir: str) -> pd.Series:
    """
    Run the FTS-05A reference on its visible input.
    """
    variant_dir = _variant_dir(data_dir, "FTS-05A", "visible")
    dataset = _read_csv(os.path.join(variant_dir, "dataset.csv"))
    with open(
        os.path.join(variant_dir, "params.json"), encoding="utf-8"
    ) as file:
        params = json.load(file)
    _, metrics = _load_case_module("FTS-05A", "reference").evaluate(
        dataset, params["train_fraction"], params["ridge_alpha"]
    )
    return pd.Series(metrics)


# #############################################################################
# API Cell 5.4: Drawdowns and Risk Measures
# #############################################################################


def api_cell5_4_risk_metrics(data_dir: str) -> pd.Series:
    """
    Run the FTS-09A reference on its visible input and plot the drawdowns.
    """
    variant_dir = _variant_dir(data_dir, "FTS-09A", "visible")
    prices = _read_csv(os.path.join(variant_dir, "prices.csv"))
    with open(
        os.path.join(variant_dir, "params.json"), encoding="utf-8"
    ) as file:
        params = json.load(file)
    drawdowns, metrics = _load_case_module(
        "FTS-09A", "reference"
    ).compute_outputs(prices, params)
    fig, axes = plt.subplots(2, 1, figsize=(9, 4.5), sharex=True)
    dates = pd.to_datetime(drawdowns["date"])
    axes[0].plot(dates, drawdowns["wealth"], lw=1.2)
    axes[0].set_ylabel("wealth")
    axes[0].set_title("FTS-09A: wealth index and drawdown from the running peak")
    axes[1].fill_between(dates, drawdowns["drawdown"], 0, alpha=0.4)
    axes[1].set_ylabel("drawdown")
    axes[1].set_xlabel("date")
    fig.tight_layout()
    plt.show()
    return pd.Series(metrics)


# #############################################################################
# API Cell 7.1: Reference, Independent Check, and Negatives
# #############################################################################


def api_cell7_1_run_case_scripts(
    data_dir: str, output_root: str, case_id: str = "FTS-01A"
) -> Dict[str, str]:
    """
    Run the reference, the independent check, and every negative of a case.

    These are trusted project scripts, not agent submissions.

    :param data_dir: the generated data
    :param output_root: a temporary dir for one output dir per script
    :return: the output dir of each script, by name
    """
    name = fitatype.get_case_name(case_id)
    case_dir = os.path.join(_CASES_DIR, name)
    scripts = {
        "reference": os.path.join(case_dir, f"{name}_reference.py"),
        "independent check": os.path.join(case_dir, f"{name}_check.py"),
    }
    neg_dir = os.path.join(case_dir, "negatives")
    for file in sorted(os.listdir(neg_dir)):
        if file.endswith(".py"):
            label = file[len(name) + len("_neg_") : -3]
            scripts[f"negative: {label}"] = os.path.join(neg_dir, file)
    input_dir = _variant_dir(data_dir, case_id, "visible")
    outputs = {}
    for label, script in scripts.items():
        out_dir = os.path.join(
            output_root, label.replace(": ", "_").replace(" ", "_")
        )
        subprocess.run(
            [
                sys.executable,
                script,
                "--input_dir",
                input_dir,
                "--output_dir",
                out_dir,
            ],
            check=True,
            cwd=PROJECT_DIR,
            env=dict(os.environ, PYTHONPATH=PROJECT_DIR),
        )
        outputs[label] = out_dir
    return outputs


# #############################################################################
# API Cell 7.2: The Reference Reproduces the Frozen Expected Output
# #############################################################################


def api_cell7_2_compare_reference_with_frozen(
    outputs: Dict[str, str], case_id: str = "FTS-01A"
) -> pd.DataFrame:
    """
    Compare the reference outputs with the frozen expected outputs.
    """
    frozen = load_json("experiments/exp2_release/task_hashes.json")["task_files"]
    task = fitatype.get_task_name(case_id)
    rows = []
    for name in sorted(os.listdir(outputs["reference"])):
        got = _sha256(os.path.join(outputs["reference"], name))
        key = f"{task}/tests/expected/visible/{name}"
        rows.append(
            {
                "file": name,
                "sha256": got[:12],
                "equals frozen expected": frozen.get(key) == got,
            }
        )
    return pd.DataFrame(rows).set_index("file")


# #############################################################################
# API Cell 7.3: Format and Value Checks
# #############################################################################


def api_cell7_3_validate_outputs(
    data_dir: str, outputs: Dict[str, str], case_id: str = "FTS-01A"
) -> pd.DataFrame:
    """
    Check the format and the values of every script output.

    The expected values are the reference outputs, which equal the frozen
    expected outputs (`api_cell7_2_compare_reference_with_frozen()`).

    :return: one row per script: format problems and value matches
    """
    contract, tolerances = api_cell4_2_get_contract(case_id)
    input_dir = _variant_dir(data_dir, case_id, "visible")
    rows = []
    for label, out_dir in outputs.items():
        problems = fitachfo.check_output_dir(contract, out_dir, input_dir)
        total = fitadiag.compare_outputs(
            out_dir, outputs["reference"], contract, tolerances
        )["total"]
        # A value passes only if it matches, and an expected empty field (an
        # undefined value) must stay empty.
        passed = (
            not problems
            and total["matched"] == total["expected_defined"]
            and total["empty_agreement"] == total["expected_empty"]
            and total["extra_empty"] == 0
        )
        rows.append(
            {
                "solution": label,
                "format problems": len(problems),
                "matched values": total["matched"],
                "expected values": total["expected_defined"],
                "empty fields kept": f"{total['empty_agreement']} / {total['expected_empty']}",
                "format and values pass": passed,
            }
        )
    return pd.DataFrame(rows).set_index("solution")


# #############################################################################
# Shared (API Cell 7.4, Example Cell 10.2): Strict Binary Grading
# #############################################################################


def get_group_table(slots: List[str]) -> pd.DataFrame:
    """
    Recompute the strict reward of trials from their per-test outcomes.

    :param slots: trial names, e.g., `x2.fts03a.A8b.a1`
    :return: per trial, the result of each test group and the reward
    """
    tests = load_json("experiments/exp2_release/evidence/original_tests.json")[
        "slots"
    ]
    rows = []
    for slot in slots:
        records = [
            {"name": n, "group": g, "tag": t, "outcome": o}
            for n, g, t, o in tests[slot]["tests"]
        ]
        groups = fitadiag.get_group_results(records)
        row = {
            "trial": slot,
            **{g: groups[g] for g in sorted(groups) if g.startswith("T")},
        }
        row["tests passed"] = (
            f"{sum(r['outcome'] == 'passed' for r in records)} / {len(records)}"
        )
        row["reward: every test passed"] = int(
            all(r["outcome"] == "passed" for r in records)
        )
        row["recorded reward"] = tests[slot]["reward"]["reward"]
        rows.append(row)
    return pd.DataFrame(rows).set_index("trial")


# #############################################################################
# API Cell 8.1: The 13 Metrics
# #############################################################################


def api_cell8_1_get_metric_definitions() -> pd.DataFrame:
    """
    Return the definition, numerator, denominator, and limits of each metric.
    """
    fields = [
        "definition",
        "numerator",
        "denominator",
        "eligibility",
        "limitations",
    ]
    rows = [
        {"metric": name, **{f: spec[f] for f in fields}}
        for name, spec in fitadiag.METRIC_DEFINITIONS.items()
    ]
    return pd.DataFrame(rows).set_index("metric")


# #############################################################################
# Shared (API Cell 9.1, Example Cell 10.2): A Saved Trial Record
# #############################################################################


def get_trial(slot: str) -> pd.Series:
    """
    Return the main fields of the committed record of one trial.
    """
    trial = next(t for t in get_results() if t["slot"] == slot)
    sub = trial["submission"]
    return pd.Series(
        {
            "framework": trial["framework"],
            "case": trial["case"],
            "attempt": trial["attempt"],
            "reward": trial["reward"],
            "tests passed": f"{trial['tests_passed']} / {trial['tests_total']}",
            "exception": trial["exception_type"],
            "agent time (s)": trial["runtime_s"]["agent_execution"],
            "model requests": trial["model_requests"]["total"],
            "script present": sub["script_present"],
            "outputs present": ", ".join(sub["required_outputs_present"]),
            "re-run on visible input": sub["rerun_on_visible_input"],
            "regrade reward": trial["regrade_reward"],
        }
    )


# #############################################################################
# API Cell 9.2: A Metric With Its Denominator
# #############################################################################


def api_cell9_2_get_metric(metric: str) -> pd.DataFrame:
    """
    Return a metric of every configuration and overall, with its counts.
    """
    metrics = get_metrics()
    groups = dict(metrics["by_config"]["configs"])
    groups["all"] = metrics["overall"]
    rows = []
    for name, group in groups.items():
        entry = group[metric]
        rows.append(
            {
                "group": FRAMEWORKS.get(name, name),
                "numerator": entry["numerator"],
                "eligible": entry["eligible"],
                "scheduled": entry["scheduled"],
                "value": entry["value"],
                "coverage": entry["eligible"] / entry["scheduled"],
            }
        )
    return pd.DataFrame(rows).set_index("group")


# #############################################################################
# API Cell 9.3: A Saved Submission, Read as Text
# #############################################################################


def api_cell9_3_get_submission(slot: str) -> pd.DataFrame:
    """
    Return the files of a saved submission from the release manifest.
    """
    manifest = load_json("experiments/exp2_release/submissions/manifest.json")
    entry = next(s for s in manifest["slots"] if s["slot"] == slot)
    rows = []
    for part in ("solution", "output"):
        for name, meta in entry[f"{part}_files"].items():
            path = os.path.join(_RELEASE_DIR, meta["stored_as"])
            rows.append(
                {
                    "part": part,
                    "file": name,
                    "stored as": os.path.basename(meta["stored_as"]),
                    "bytes": meta["bytes"],
                    "sha256 matches": _sha256(path) == meta["sha256"],
                    "inert text": meta["inert_text"],
                }
            )
    return pd.DataFrame(rows)


def api_cell9_3_read_source(
    slot: str, name: str = "solve.py", n_lines: int = 12
) -> str:
    """
    Return the first lines of a saved source file, read as text, never run.
    """
    manifest = load_json("experiments/exp2_release/submissions/manifest.json")
    entry = next(s for s in manifest["slots"] if s["slot"] == slot)
    path = os.path.join(_RELEASE_DIR, entry["solution_files"][name]["stored_as"])
    with open(path, encoding="utf-8") as file:
        return "".join(file.readlines()[:n_lines])


# #############################################################################
# API Cell 9.4: Links, Exclusions, and Empty Submissions
# #############################################################################


def api_cell9_4_get_special_records() -> pd.DataFrame:
    """
    Return the links, the excluded dirs, and the count of empty submissions.
    """
    manifest = load_json("experiments/exp2_release/submissions/manifest.json")
    rows = []
    for entry in manifest["slots"]:
        for link in entry["links"]:
            rows.append(
                {
                    "trial": entry["slot"],
                    "record": "link, stored as text",
                    "detail": f"{link['path']} -> {link['target']}",
                }
            )
        for excluded in entry["excluded"]:
            rows.append(
                {
                    "trial": entry["slot"],
                    "record": "excluded dir",
                    "detail": f"{excluded['path']}: {excluded['regular_files']} files,"
                    f" {excluded['links']} links",
                }
            )
    n_empty = sum(e["empty"] for e in manifest["slots"])
    rows.append(
        {
            "trial": "all 48",
            "record": "empty submissions",
            "detail": str(n_empty),
        }
    )
    return pd.DataFrame(rows)


# #############################################################################
# Example Cell 2.1: Three Separate Studies
# #############################################################################


def ex_cell2_1_get_phase_summary() -> pd.DataFrame:
    """
    Count the trials and the strict passes of each study, kept apart.
    """
    pilot = load_json("experiments/pilot_goose/results.json")["trials"]
    exp1 = load_json("experiments/followup_trials/results.json")["trials"]
    exp2 = get_results()
    rows = [
        {
            "study": "Preliminary pilot (D67)",
            "tasks": len({t["case_id"] for t in pilot}),
            "frameworks": "Goose",
            "attempts per pair": 1,
            "trials": len(pilot),
            "scored": sum(t.get("reward") is not None for t in pilot),
            "strict passes": sum(t.get("reward") == 1 for t in pilot),
        },
        {
            "study": "Experiment 1 (D69-D75)",
            "tasks": len({t["case"] for t in exp1}),
            "frameworks": ", ".join(sorted({t["framework"] for t in exp1})),
            "attempts per pair": 1,
            "trials": len(exp1),
            "scored": sum(bool(t["scored"]) for t in exp1),
            "strict passes": sum(t["reward"] == 1 for t in exp1),
        },
        {
            "study": "Experiment 2 (D76-D96)",
            "tasks": len({t["case"] for t in exp2}),
            "frameworks": ", ".join(FRAMEWORKS[c] for c in CONFIGS),
            "attempts per pair": max(t["attempt"] for t in exp2),
            "trials": len(exp2),
            "scored": sum(bool(t["scored"]) for t in exp2),
            "strict passes": sum(t["reward"] == 1 for t in exp2),
        },
    ]
    return pd.DataFrame(rows).set_index("study")


# #############################################################################
# Example Cell 3.2: The Trial Order
# #############################################################################


def ex_cell3_2_get_matrix_design() -> pd.DataFrame:
    """
    Summarize the frozen trial order of the 48 slots.
    """
    matrix = load_json("experiments/exp2_protocol/matrix.json")
    slots = pd.DataFrame(matrix["slots"])
    out = slots.groupby("round").agg(
        slots=("slot", "count"),
        attempt=("attempt", "first"),
        first_slot=("slot", "first"),
        last_slot=("slot", "last"),
    )
    _LOG.info("rule: %s", matrix["rule"])
    return out


# #############################################################################
# Example Cell 4.1: Check the Published Numbers
# #############################################################################


def ex_cell4_1_count_published_quantities() -> Dict[str, Any]:
    """
    Count the published quantities of Experiment 2 from the committed records.
    """
    trials = get_results()
    tests = load_json("experiments/exp2_release/evidence/original_tests.json")[
        "slots"
    ]
    complete = [
        t
        for t in trials
        if set(t["submission"]["required_outputs"])
        <= set(t["submission"]["required_outputs_present"])
    ]
    schema_ok = [
        t
        for t in complete
        if all(
            o == "passed"
            for _, g, _, o in tests[t["slot"]]["tests"]
            if g == "T2"
        )
    ]
    numerical = [
        t["numerical_total"]
        for t in trials
        if (t["numerical_total"] or {}).get("comparable")
    ]
    pairs: Dict[Tuple[str, str], List[int]] = {}
    for t in trials:
        pairs.setdefault((t["config"], t["case"]), []).append(t["reward"])
    return {
        "scheduled trials": len(trials),
        "scored trials": sum(bool(t["scored"]) for t in trials),
        "infrastructure retries": sum(t["retries"] for t in trials),
        "strict successes": sum(t["reward"] == 1 for t in trials),
        "agent timeouts": sum(bool(t["agent_timeout"]) for t in trials),
        "submitted scripts": sum(
            t["submission"]["script_present"] for t in trials
        ),
        "scripts running on the visible input": sum(
            t["submission"]["rerun_on_visible_input"] in ("reproduced", "ran")
            for t in trials
        ),
        "complete output artifacts": len(complete),
        "schema-compliant submissions": len(schema_ok),
        "matched numerical values": sum(n["matched"] for n in numerical),
        "comparable numerical values": sum(n["comparable"] for n in numerical),
        "trials with comparable values": len(numerical),
        "regrade agreement": sum(
            t["regrade_reward"] == t["reward"] for t in trials
        ),
        "pairs with the same outcome": sum(
            len(set(r)) == 1 for r in pairs.values()
        ),
        "pairs": len(pairs),
        "pairs where both attempts passed": sum(
            r == [1, 1] for r in pairs.values()
        ),
    }


def ex_cell4_1_check(expected: Dict[str, Any]) -> pd.DataFrame:
    """
    Compare the counted quantities with the published expectations.

    :param expected: the published values, as a check, not as a source
    :return: one row per quantity; raises if any differs
    """
    counted = ex_cell4_1_count_published_quantities()
    rows = [
        {
            "quantity": name,
            "counted from the records": counted[name],
            "published": value,
            "agree": counted[name] == value,
        }
        for name, value in expected.items()
    ]
    out = pd.DataFrame(rows).set_index("quantity")
    if not out["agree"].all():
        raise ValueError(f"Counts differ from the published values:\n{out}")
    return out


# #############################################################################
# Example Cell 5.1: Recompute the 13 Metrics
# #############################################################################


def _build_records() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Rebuild the evaluator record of each trial from committed public files.

    The inputs: `results.json`, the original per-test outcomes, and the
    tool-call outcomes of the release.
    """
    trials = get_results()
    tests = load_json("experiments/exp2_release/evidence/original_tests.json")[
        "slots"
    ]
    events = load_json("experiments/exp2_release/evidence/tool_events.json")[
        "slots"
    ]
    rows, records = [], []
    for t in trials:
        sub = t["submission"]
        ev = events[t["slot"]]
        rows.append(
            {"config": t["config"], "scored": t["scored"], "reward": t["reward"]}
        )
        records.append(
            {
                "trial": t["slot"],
                "config": t["config"],
                "case_id": t["case"],
                "instance": "synthetic",
                "attempt": t["attempt"],
                "scored": t["scored"],
                "reward": t["reward"] if t["scored"] else None,
                "regrade_reward": t["regrade_reward"],
                "regrade_method": t["regrade_method"],
                "agent_timeout": t["agent_timeout"],
                "script_present": sub["script_present"],
                "required_outputs": sub["required_outputs"],
                "outputs_present": sub["required_outputs_present"],
                "rerun": sub["rerun_on_visible_input"],
                "tests": [
                    {"name": n, "group": g, "tag": tag, "outcome": o}
                    for n, g, tag, o in tests[t["slot"]]["tests"]
                ],
                "runtime_s": {
                    "agent": t["runtime_s"]["agent_execution"],
                    "harbor_trial": t["runtime_s"]["harbor_trial"],
                    "launcher": t["runtime_s"]["launcher"],
                },
                "numerical": {"total": t["numerical_total"]},
                "tool_events": None
                if ev is None
                else [{"ok": c == "1"} for c in ev["outcomes"]],
            }
        )
    return rows, records


def ex_cell5_1_recompute_metrics() -> Tuple[Dict[str, Any], pd.DataFrame]:
    """
    Recompute every metric and compare it with the committed `metrics.json`.

    :return: the recomputed metrics, and per table the values that agree
    """
    rows, records = _build_records()
    recomputed = json.loads(
        json.dumps(fitaer.compute_metric_tables(rows, records), default=str)
    )
    committed = get_metrics()
    summary = []
    for table, value in committed.items():
        if table in ("label", "family_names"):
            continue
        if table in ("primary", "consistency_by_config"):
            pairs = [(recomputed[table], value)]
        elif table == "overall":
            pairs = [(recomputed[table].get(m), v) for m, v in value.items()]
        elif table == "by_config":
            pairs = [
                (recomputed[table]["configs"][g].get(m), v)
                for g, group in value["configs"].items()
                for m, v in group.items()
            ]
            pairs += [
                (recomputed[table][k], value[k])
                for k in ("failures", "first_failure_counts")
            ]
        else:
            pairs = [
                (recomputed[table].get(g, {}).get(m), v)
                for g, group in value.items()
                for m, v in group.items()
            ]
        summary.append(
            {
                "table": table,
                "values": len(pairs),
                "agree": sum(a == b for a, b in pairs),
            }
        )
    return recomputed, pd.DataFrame(summary).set_index("table")


# #############################################################################
# Example Cell 5.2: The 13 Metrics per Framework
# #############################################################################


def ex_cell5_2_get_metric_table(metrics: Dict[str, Any]) -> pd.DataFrame:
    """
    Format the 13 metrics per framework and overall, with their denominators.
    """
    groups = {FRAMEWORKS[c]: metrics["by_config"]["configs"][c] for c in CONFIGS}
    groups["All"] = metrics["overall"]
    rows = []
    for name in fitadiag.METRIC_DEFINITIONS:
        row = {"metric": name}
        for gname, group in groups.items():
            entry = group[name]
            if name == "numerical_accuracy":
                acc = entry["accuracy"]
                row[gname] = (
                    f"{entry['matched']:,} / {entry['comparable']:,}"
                    f" = {acc:.3f}, coverage {entry['coverage']:.3f},"
                    f" {entry['trials_assessable']} trials"
                    if acc is not None
                    else "unavailable"
                )
            elif name == "runtime":
                agent = entry["agent"]["all"]
                row[gname] = (
                    f"median {agent['median']:.1f} s (Q1 {agent['q1']:.1f},"
                    f" Q3 {agent['q3']:.1f})"
                )
            elif name == "consistency_rate":
                agree = entry["both_pass"] + entry["both_fail"]
                row[gname] = (
                    f"{agree} / {entry['pairs']} pairs agree; both passed"
                    f" {entry['both_pass']}, both failed {entry['both_fail']}"
                )
            elif entry.get("eligible"):
                row[gname] = _frac(entry)
            else:
                row[gname] = f"unavailable: 0 eligible of {entry['scheduled']}"
        rows.append(row)
    return pd.DataFrame(rows).set_index("metric")


# #############################################################################
# Example Cell 6.1: Framework Level
# #############################################################################


def ex_cell6_1_framework_table(metrics: Dict[str, Any]) -> pd.DataFrame:
    """
    Return the primary outcome and the main reliability counts per framework.
    """
    trials = get_results()
    rows = []
    for config in CONFIGS:
        ts = [t for t in trials if t["config"] == config]
        rows.append(
            {
                "framework": FRAMEWORKS[config],
                "strict passes / scheduled": f"{metrics['primary'][config]['passes']} / {len(ts)}",
                "agent timeouts": sum(bool(t["agent_timeout"]) for t in ts),
                "non-zero agent exits": sum(
                    t["exception_type"] == "NonZeroAgentExitCodeError"
                    for t in ts
                ),
                "scripts submitted": sum(
                    t["submission"]["script_present"] for t in ts
                ),
                "median model requests": float(
                    np.median([t["model_requests"]["total"] for t in ts])
                ),
            }
        )
    return pd.DataFrame(rows).set_index("framework")


# #############################################################################
# Example Cell 6.2: Task Level
# #############################################################################


def ex_cell6_2_task_table() -> pd.DataFrame:
    """
    Return, per task and framework, the reward and tests of both attempts.
    """
    marks = {
        "AgentTimeoutError": ", timeout",
        "NonZeroAgentExitCodeError": ", exit",
    }
    trials = get_results()
    rows = []
    for case in CASES:
        row = {"case": case}
        for config in CONFIGS:
            for attempt in (1, 2):
                t = next(
                    x
                    for x in trials
                    if x["case"] == case
                    and x["config"] == config
                    and x["attempt"] == attempt
                )
                row[f"{FRAMEWORKS[config]} a{attempt}"] = (
                    f"{t['reward']} ({t['tests_passed']}/{t['tests_total']}"
                    f"{marks.get(t['exception_type'], '')})"
                )
        row["passes"] = sum(
            t["reward"] == 1 for t in trials if t["case"] == case
        )
        rows.append(row)
    return pd.DataFrame(rows).set_index("case")


# #############################################################################
# Example Cell 6.3: Family Level
# #############################################################################


def ex_cell6_3_family_table(metrics: Dict[str, Any]) -> pd.DataFrame:
    """
    Return the strict passes per task family and framework (`R25`).
    """
    rows = []
    for family, name in metrics["family_names"].items():
        row = {"family": f"{family} {name}"}
        for config in CONFIGS:
            entry = metrics["by_config_family"][f"{config}|{family}"][
                "verified_task_success_rate"
            ]
            row[FRAMEWORKS[config]] = (
                f"{entry['numerator']} / {entry['eligible']}"
            )
        entry = metrics["by_family"][family]["verified_task_success_rate"]
        row["All"] = f"{entry['numerator']} / {entry['eligible']}"
        rows.append(row)
    return pd.DataFrame(rows).set_index("family")


# #############################################################################
# Example Cell 6.4: Attempt Level
# #############################################################################


def ex_cell6_4_attempt_table(metrics: Dict[str, Any]) -> pd.DataFrame:
    """
    Return the main metrics of attempt 1 and attempt 2.
    """
    names = [
        "verified_task_success_rate",
        "code_generation_rate",
        "artifact_completion_rate",
        "timeout_rate",
    ]
    rows = []
    for attempt, group in metrics["by_attempt"].items():
        rows.append({"attempt": attempt, **{n: _frac(group[n]) for n in names}})
    return pd.DataFrame(rows).set_index("attempt")


# #############################################################################
# Example Cell 7.1: Consistency of the 2 Attempts
# #############################################################################


def ex_cell7_1_consistency_table(metrics: Dict[str, Any]) -> pd.DataFrame:
    """
    Return the outcome classes of the attempt pairs per framework and overall.
    """
    groups = {
        FRAMEWORKS[c]: metrics["consistency_by_config"][c] for c in CONFIGS
    }
    groups["All"] = metrics["overall"]["consistency_rate"]
    rows = []
    for name, entry in groups.items():
        rows.append(
            {
                "group": name,
                "pairs": entry["pairs"],
                "both passed": entry["both_pass"],
                "both failed": entry["both_fail"],
                "mixed": entry["mixed"],
                "same outcome": entry["both_pass"] + entry["both_fail"],
                "same first failure (of both failed)": entry[
                    "failure_category_agreement"
                ],
            }
        )
    return pd.DataFrame(rows).set_index("group")


# #############################################################################
# Shared (Example Cells 8.1 to 8.4): First Failure and All Labels
# #############################################################################


def get_failure_table(
    metrics: Dict[str, Any], *, by: str, all_labels: bool
) -> pd.DataFrame:
    """
    Count the failure labels per framework or per task.

    :param by: `framework` or `case`
    :param all_labels: count every applicable label (they overlap) instead of
        the first failure (one per trial)
    :return: a count table; with `all_labels`, a trial adds to several rows
    """
    failures = metrics["by_config"]["failures"]
    trials = get_results()
    rows = []
    for t in trials:
        entry = failures[t["slot"]]
        key = FRAMEWORKS[t["config"]] if by == "framework" else t["case"]
        labels = entry["labels"] if all_labels else [entry["first"] or "passed"]
        for label in labels:
            rows.append({by: key, "label": label})
    df = pd.DataFrame(rows)
    return pd.crosstab(df["label"], df[by])


# #############################################################################
# Example Cell 9.1: Regenerate the 7 Figures
# #############################################################################


def ex_cell9_1_render_figures(output_dir: str) -> pd.DataFrame:
    """
    Draw the 7 figures with the committed figure script into a temporary dir.

    The script runs in its own Python process, as from the command line, so
    that the matplotlib settings of the notebook cannot change the figures.

    :return: per figure, the new PNG and whether it equals the committed one
    """
    code = (
        "import sys, fin_ts_agents_exp2_figures as figures;"
        " print('\\n'.join(figures.render_figures(sys.argv[1])))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code, output_dir],
        check=True,
        capture_output=True,
        text=True,
        cwd=_FIGURES_DIR,
        env=dict(os.environ, MPLBACKEND="Agg", PYTHONPATH=PROJECT_DIR),
    )
    paths = result.stdout.split()
    rows = []
    for path in paths:
        name = os.path.basename(path)
        committed = os.path.join(_FIGURES_DIR, name)
        rows.append(
            {
                "figure": name[:-4],
                "png": path,
                "pixel-identical to committed": np.array_equal(
                    mpimg.imread(path), mpimg.imread(committed)
                ),
                "byte-identical to committed": _sha256(path)
                == _sha256(committed),
            }
        )
    return pd.DataFrame(rows).set_index("figure")


def show_figure(path: str, *, width: int = 900) -> Image:
    """
    Return a PNG figure for display, as a 256-color copy.

    The figure files keep every color; the displayed copy uses a palette, which
    keeps the full resolution of these charts and keeps the notebook small.

    :param path: the PNG file
    :param width: the displayed width, in pixels
    :return: the image to display
    """
    with PIL.Image.open(path) as img:
        small = img.convert("RGB").quantize(colors=256)
        buffer = io.BytesIO()
        small.save(buffer, format="PNG", optimize=True)
    return Image(data=buffer.getvalue(), width=width)


# #############################################################################
# Example Cell 10.1: Timeout Sensitivity
# #############################################################################


def ex_cell10_1_timeout_sensitivity() -> pd.DataFrame:
    """
    Count the strict passes under the frozen rule and with timeouts as failures.

    The original rewards are never changed: this only recounts them.
    """
    trials = get_results()
    rules = {
        "frozen protocol (reported)": lambda t: t["reward"] == 1,
        "a timed-out trial counts as a failure": lambda t: (
            t["reward"] == 1 and not t["agent_timeout"]
        ),
    }
    rows = []
    for rule, passes in rules.items():
        row = {"rule": rule}
        for config in CONFIGS:
            ts = [t for t in trials if t["config"] == config]
            row[FRAMEWORKS[config]] = f"{sum(passes(t) for t in ts)} / {len(ts)}"
        row["All"] = f"{sum(passes(t) for t in trials)} / {len(trials)}"
        pairs: Dict[Tuple[str, str], List[bool]] = {}
        for t in trials:
            pairs.setdefault((t["config"], t["case"]), []).append(passes(t))
        row["pairs both failed / mixed / both passed"] = (
            f"{sum(not any(p) for p in pairs.values())} /"
            f" {sum(any(p) and not all(p) for p in pairs.values())} /"
            f" {sum(all(p) for p in pairs.values())}"
        )
        rows.append(row)
    return pd.DataFrame(rows).set_index("rule")


# #############################################################################
# Example Cell 11.1: Regrade Agreement
# #############################################################################


def ex_cell11_1_regrade_summary() -> pd.DataFrame:
    """
    Summarize the model-free regrade of the 48 saved submissions.
    """
    frozen = load_json("experiments/exp2_regrade/results.json")
    links = load_json("experiments/exp2_regrade/links_results.json")["slots"]
    ok = [s for s in frozen["slots"] if not s.get("error")]
    rows = [
        {
            "method": "frozen regrade (protocol section 9)",
            "regraded": len(ok),
            "same reward": sum(s["same_reward"] for s in ok),
            "same outcome on every test": sum(
                s["same_test_identities"] and not s["outcome_differences"]
                for s in ok
            ),
        },
        {
            "method": "D96 regrade (links recreated in the container)",
            "regraded": len(links),
            "same reward": sum(s["same_reward"] for s in links),
            "same outcome on every test": sum(
                s["same_test_identities"] and not s["outcome_differences"]
                for s in links
            ),
        },
    ]
    out = pd.DataFrame(rows).set_index("method")
    out.loc["total"] = out.sum()
    return out
