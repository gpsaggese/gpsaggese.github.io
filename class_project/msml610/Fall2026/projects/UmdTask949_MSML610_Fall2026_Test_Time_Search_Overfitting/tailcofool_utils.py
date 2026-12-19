"""
Utility functions for the two notebooks of the `tailcofool` project.

- `tailcofool.API.ipynb` calls the `api_cell*` functions
- `tailcofool.example.ipynb` calls the `ex_cell*` functions
- The two notebooks share this file, so each function name starts with the
  notebook and then has the number of the cell that calls it

Import as:

import tailcofool_utils as utils
"""

import inspect
import logging
import os
from typing import Callable, Dict, List, Optional, Tuple

import ipywidgets
import matplotlib.container as mcontainer
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tailcofool.metrics.bon as tmbon
import tailcofool.metrics.cofool as tmcofool
import tailcofool.metrics.ranks as tmranks
from IPython.display import clear_output

import helpers.hdbg as hdbg
import helpers.hintrospection as hintros
import helpers.hnotebook as hnotebo
import helpers.hprint as hprint
import helpers.hsystem as hsystem
import helpers.htutorial as htutori

_LOG = logging.getLogger(__name__)


def init_loggers(notebook_log: logging.Logger) -> None:
    """
    Wire the notebook logger into the utils logger.

    :param notebook_log: logger owned by the notebook
    """
    hnotebo.init_loggers(notebook_log, utils_log=_LOG)


def print_obj_info(func: Callable) -> None:
    """
    Show the signature and the summary of a function, with a link to its code.

    `hintros.print_obj_info()` asks Git for the repo of the file to build the
    link. Git cannot always read the repo from inside the container, e.g., when
    the repo is a Git worktree, whose metadata is outside the mounted dir. In
    that case show the same information without the link, so that the notebook
    runs in both cases.

    :param func: function to describe
    """
    file_dir = os.path.dirname(os.path.abspath(str(inspect.getsourcefile(func))))
    cmd = f"cd {file_dir} && git rev-parse --show-toplevel > /dev/null 2>&1"
    rc = hsystem.system(cmd, abort_on_error=False)
    if rc == 0:
        hintros.print_obj_info(func)
    else:
        print(hintros.get_function_info_as_str(func))
        print("(no link to the code: Git cannot read the repo from here)")


# #############################################################################
# Constants
# #############################################################################


# Dir with the summary tables written by `tailcofool.experiments.summary`.
SUMMARY_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "results_summary"
)

# Summary tables read by the example notebook.
SUMMARY_TABLES = [
    "h0_herding",
    "h1_pairs",
    "h2_contrasts",
    "h3_heldout",
    "h3_panels",
    "h4_selection",
    "h4_subset",
    "pairs_endorsement",
    "pairs_endorsement_detail",
    "pairs_prediction",
    "pairs_shuffle",
    "pairs_shuffle_detail",
]

# The 8 files of the Weaver release, in the order used in the tables.
FILE_LABELS = {
    "weaver_math500_8b": "MATH-500 8B",
    "weaver_math500_70b": "MATH-500 70B",
    "weaver_gpqa_8b": "GPQA 8B",
    "weaver_gpqa_70b": "GPQA 70B",
    "weaver_mmlu_8b": "MMLU 8B",
    "weaver_mmlu_70b": "MMLU 70B",
    "weaver_mmlu_pro_8b": "MMLU-Pro 8B",
    "weaver_mmlu_pro_70b": "MMLU-Pro 70B",
}

# Kinds of pairs: an outcome model scores the final answer, a process model
# scores the steps of the solution.
KIND_LABELS = {
    "orm-orm": "outcome and outcome",
    "orm-prm": "outcome and process",
    "prm-orm": "process and outcome",
    "prm-prm": "process and process",
}

# Sample count of the headline numbers.
BUDGET_N = 25

# File with the results of the GPU experiment, when it is available.
GPU_RESULTS_FILE = "gpu_deep_tail.csv"
# File with the hand grades of the wrong answers sampled for the label audit.
GPU_AUDIT_FILE = "gpu_deep_tail_audit.csv"
# Labels of the 2 ways to rank the wrong answers of a problem.
GPU_RANK_LABELS = {"none": "whole problem", "length bands": "length bands"}

# File with the blocked draws of the pairs and panels of verifiers.
BLOCKED_FILE = "blocked_draws.csv"
# Panels of the GPU run, from the smallest to the largest.
BLOCKED_GPU_PANELS = {
    "reward models": "blocked (%)",
    "reward models and judges": "with the judge (%)",
    "every score of a candidate": "with every score (%)",
}


# #############################################################################
# Helper functions
# #############################################################################


def _get_figsize(
    figsize: Optional[Tuple[float, float]],
) -> Tuple[float, float]:
    """
    Return the figure size to use.

    :param figsize: size passed by the caller
        - Default: `None` (uses `plt.rcParams["figure.figsize"]`)
    :return: figure size as (width, height)
    """
    if figsize is None:
        figsize = tuple(plt.rcParams["figure.figsize"])
    return figsize


def _keep_main_files(df: pd.DataFrame) -> pd.DataFrame:
    """
    Keep the rows of the 8 main files and add a readable file label.

    :param df: table with a column `file`
    :return: rows of the 8 files in the standard order, with a column `dataset`
    """
    hdbg.dassert_in("file", df.columns, "The table must have a column 'file'")
    df = df[df["file"].isin(list(FILE_LABELS))].copy()
    df["dataset"] = pd.Categorical(
        df["file"].map(FILE_LABELS),
        categories=list(FILE_LABELS.values()),
        ordered=True,
    )
    df = df.sort_values("dataset", kind="stable")
    return df


def _format_interval(
    value: float,
    low: float,
    high: float,
    *,
    scale: float = 1.0,
    decimals: int = 1,
) -> str:
    """
    Format an estimate with its interval, e.g., `+4.5 [+3.5, +5.4]`.

    :param value: point estimate
    :param low: lower end of the interval
    :param high: upper end of the interval
    :param scale: factor applied to the three numbers, e.g., 100 for percent
        - Default: 1.0
    :param decimals: number of decimals to print
        - Default: 1
    :return: formatted string with signs
    """
    # Add zero after rounding to avoid printing a negative zero.
    numbers = [round(scale * x, decimals) + 0.0 for x in (value, low, high)]
    template = f"%+.{decimals}f [%+.{decimals}f, %+.{decimals}f]"
    text = template % tuple(numbers)
    return text


def _get_table(tables: Dict[str, pd.DataFrame], name: str) -> pd.DataFrame:
    """
    Get one summary table by name.

    :param tables: summary tables from `ex_cell1_1_load_summary()`
    :param name: name of the table, e.g., `h1_pairs`
    :return: the table
    """
    hdbg.dassert_in(name, tables, "The summary table was not loaded")
    table = tables[name]
    return table


# #############################################################################
# Classroom demonstrations shared by the two notebooks
# #############################################################################


def _classroom_view(
    control: ipywidgets.Widget,
    box: ipywidgets.Widget,
    lesson: Callable,
    figsize: Optional[Tuple[float, float]],
) -> ipywidgets.VBox:
    """
    Show a table and a short explanation together on every control change.

    :param control: widget with the current choice
    :param box: the control, including any step buttons
    :param lesson: return the table, highlighted row, and explanation
    :param figsize: size of the two panels in inches
    :return: notebook controls and their single live output area
    """
    output = ipywidgets.Output()

    def update_plot(change=None) -> None:
        with output:
            clear_output(wait=True)
            frame, winner, message = lesson(control.value)
            wrong = frame.attrs.get("wrong", False)
            _, (grid, note) = plt.subplots(
                1, 2, figsize=_get_figsize(figsize), width_ratios=[2.1, 1]
            )
            grid.set_axis_off()
            note.set_axis_off()
            grid.set_title(frame.columns.name, weight="bold", pad=10)
            table = grid.table(
                cellText=frame.values,
                colLabels=frame.columns,
                cellLoc="center",
                bbox=[0, 0.03, 1, 0.93],
            )
            table.auto_set_font_size(False)
            table.set_fontsize(11)
            for (row, col), cell in table.get_celld().items():
                cell.set_edgecolor("white")
                if row == 0:
                    cell.set_facecolor("#183553")
                    cell.set_text_props(color="white", weight="bold")
                elif row - 1 == winner:
                    cell.set_facecolor("#ffe3cf" if wrong else "#c5eee6")
                    cell.set_text_props(
                        color="#8c351b" if wrong else "#064d46", weight="bold"
                    )
                else:
                    cell.set_facecolor("#eef3f8" if row % 2 else "#f7f9fc")
                    cell.set_text_props(color="#19324c")
                    if (
                        winner is None
                        and frame.columns[col] in ("A", "B", "C")
                        and frame.iloc[row - 1, col] == 1
                    ):
                        cell.set_facecolor("#ffe3cf")
                        cell.set_text_props(color="#8c351b", weight="bold")
            note.set_title("Comments", weight="bold", pad=10)
            htutori.add_fitted_text_box(
                note, message, box_xy=(0.06, 0.87), max_fontsize=11
            )
            plt.tight_layout()
            plt.show()
            plt.close(grid.figure)

    control.observe(update_plot, names="value")
    update_plot()
    return ipywidgets.VBox([box, output])


def _choice_view(
    options: List[str],
    lesson: Callable,
    figsize: Optional[Tuple[float, float]],
) -> ipywidgets.VBox:
    """
    Make all choices visible before the reader tries an example.

    :param options: names of the choices, starting with the initial view
    :param lesson: calculation to repeat on a change
    :param figsize: size of the figure
    :return: choice buttons and result
    """
    choices = ipywidgets.ToggleButtons(options=options)
    return _classroom_view(choices, choices, lesson, figsize)


# #############################################################################
# API notebook, Cell 1.1: Synthetic scores
# #############################################################################


def api_cell1_1_make_scores(
    *,
    n_problems: int = 200,
    n_candidates: int = 100,
    accuracy: float = 0.4,
    seed: int = 949,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Build synthetic scores of 5 verifiers with known error structures.

    Every verifier scores a candidate as its correctness plus noise:
    - `base`: Gaussian noise
    - `shared_noise`: noise correlated 0.8 with the noise of `base`
    - `independent`: its own Gaussian noise
    - `trap_a` and `trap_b`: independent Gaussian noise, plus the same large
      bonus on the same 8% of the wrong answers (a shared blind spot)

    :param n_problems: number of problems
    :param n_candidates: number of candidate answers per problem
    :param accuracy: probability that a candidate is correct
    :param seed: seed of the random generator
    :return: tuple with
        - scores, shape (n_problems, n_candidates, 5)
        - correctness, boolean, shape (n_problems, n_candidates)
        - names of the 5 verifiers
    """
    _LOG.debug(hprint.to_str("n_problems n_candidates accuracy seed"))
    hdbg.dassert_lt(0.0, accuracy, "The accuracy must be in (0, 1)")
    hdbg.dassert_lt(accuracy, 1.0, "The accuracy must be in (0, 1)")
    rng = np.random.default_rng(seed)
    shape = (n_problems, n_candidates)
    correct = rng.random(shape) < accuracy
    # Noise shared by `base` and `shared_noise`.
    shared = rng.normal(size=shape)
    # Wrong answers that fool both trap verifiers.
    trap = (rng.random(shape) < 0.08) & ~correct
    scores = {
        "base": correct + shared,
        "shared_noise": correct + 0.8 * shared + 0.6 * rng.normal(size=shape),
        "independent": correct + rng.normal(size=shape),
        "trap_a": correct + rng.normal(size=shape) + 2.5 * trap,
        "trap_b": correct + rng.normal(size=shape) + 2.5 * trap,
    }
    names = list(scores)
    scores_arr = np.stack([scores[name] for name in names], axis=2)
    return scores_arr, correct, names


# #############################################################################
# API notebook, Cell 1.3: Search budget
# #############################################################################


def api_cell1_3_try_budget(
    scores: np.ndarray,
    correct: np.ndarray,
    *,
    figsize: Optional[Tuple[float, float]] = None,
) -> ipywidgets.VBox:
    """
    Compare two teachers with the best possible selection at the chosen N.

    :param scores: synthetic scores in Cell 1.1 order
    :param correct: answer key from Cell 1.1
    :param figsize: size of the figure
    :return: budget slider and exact subset averages
    """
    limit = scores.shape[1]
    slider, box = htutori.build_widget_control(
        "N", "Attempts", 1, limit, 1, min(8, limit), is_float=False
    )

    def lesson(n: int) -> tuple:
        available = tmbon.pass_at_n(correct, [n]).mean()
        base, trap = [
            tmbon.bon_accuracy(scores[:, :, k], correct, [n]).mean()
            for k in (0, 3)
        ]
        table = pd.DataFrame(
            {
                "Selection": ["Answer key", "Base", "Trap A"],
                "Correct": [f"{p:.1%}" for p in (available, base, trap)],
            }
        )
        table.columns.name = "Simulation / chance of a correct pick"
        message = (
            f"Attempts = {n}\n\n"
            f"Trap A overlooks a\nright answer in "
            f"{max(0, available - trap):.1%}\nof all draws."
        )
        return table, 2, message

    return _classroom_view(slider, box, lesson, figsize)


# #############################################################################
# API notebook, Cell 1.4: Best-of-N curves
# #############################################################################


def api_cell1_4_plot_bon_curves(
    acc_df: pd.DataFrame,
    *,
    oracle_col: str = "pass@N",
    figsize: Optional[Tuple[float, float]] = None,
) -> None:
    """
    Plot the best-of-N accuracy of each verifier against the sample count.

    :param acc_df: accuracy per sample count (index) and verifier (columns)
    :param oracle_col: column with the oracle curve, drawn dotted
        - Default: `pass@N`
    :param figsize: figure size as (width, height)
        - Default: `None` (uses `plt.rcParams["figure.figsize"]`)
    """
    hdbg.dassert_in(
        oracle_col, acc_df.columns, "The oracle curve is missing from the table"
    )
    figsize = _get_figsize(figsize)
    _, ax = plt.subplots(figsize=figsize)
    # Draw the empirical curves solid and the oracle dotted.
    verifiers = acc_df.drop(columns=[oracle_col])
    sns.lineplot(data=verifiers, ax=ax, dashes=False, markers=True)
    ax.plot(
        acc_df.index,
        acc_df[oracle_col],
        linestyle=":",
        color="gray",
        alpha=0.7,
        label=oracle_col + " (oracle)",
    )
    # Mark the sample count where each curve peaks.
    for name in verifiers.columns:
        n_best = verifiers[name].idxmax()
        ax.scatter([n_best], [verifiers.loc[n_best, name]], s=160, marker="*")
    ax.set_xscale("log", base=2)
    ax.set_xticks(list(acc_df.index))
    ax.set_xticklabels([str(n) for n in acc_df.index])
    ax.set_xlabel("sample count N")
    ax.set_ylabel("accuracy of the best-of-N pick")
    ax.set_title("Best-of-N accuracy (stars mark the peak of each verifier)")
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    plt.show()


# #############################################################################
# API notebook, Cell 3.3: Shuffle inside a class
# #############################################################################


def api_cell3_3_shuffle_within_class(
    values: np.ndarray, correct: np.ndarray, rng: np.random.Generator
) -> Dict[str, np.ndarray]:
    """
    Shuffle the scores of one verifier among the answers with the same label.

    The draw is the one of the pair experiment, `permutations()` and
    `modified()` in `tailcofool.experiments.step2_pairs`. That module is not
    imported here, because it selects a non-interactive plotting backend when
    it is imported, which would hide the figures of the notebooks.

    :param values: scores or percentiles of one verifier, shape (problems,
        candidates)
    :param correct: correctness of the candidates, boolean, same shape
    :param rng: random generator
    :return: shuffled copies of `values` by name
        - `wrong only`: shuffled among the wrong answers of each problem
        - `correct only`: shuffled among the correct answers of each problem
        - `both classes`: shuffled inside each of the 2 classes
    """
    hdbg.dassert_eq(
        values.shape, correct.shape, "Values and labels must have the same shape"
    )
    # Position of each candidate when the wrong answers are listed first.
    order = np.argsort(correct, axis=1, kind="stable")
    slots = np.argsort(order, axis=1)
    # Random order of the candidates that also lists the wrong answers first.
    random_order = np.argsort(correct + rng.random(correct.shape), axis=1)
    # Each candidate receives the value of a random candidate of its class.
    perm = np.take_along_axis(random_order, slots, axis=1)
    moved = np.take_along_axis(values, perm, axis=1)
    shuffled = {
        "wrong only": np.where(correct, values, moved),
        "correct only": np.where(correct, moved, values),
        "both classes": moved,
    }
    return shuffled


# #############################################################################
# API notebook, Cell 3.4: Effect of the shuffles on an ensemble
# #############################################################################


def api_cell3_4_shuffle_effects(
    score_a: np.ndarray,
    score_b: np.ndarray,
    correct: np.ndarray,
    *,
    n: int = BUDGET_N,
    n_reps: int = 20,
    seed: int = 0,
) -> Dict[str, float]:
    """
    Measure how breaking the agreement of two verifiers changes their ensemble.

    The ensemble is the mean of the two within-problem percentiles. The scores
    of the second verifier are shuffled among the wrong answers, among the
    correct answers, or inside both classes. A shuffle inside a class keeps
    the best-of-N accuracy of each verifier alone unchanged.

    :param score_a: scores of the first verifier, shape (problems, candidates)
    :param score_b: scores of the second verifier, same shape
    :param correct: correctness of the candidates, boolean, same shape
    :param n: sample count of the best-of-N selection
    :param n_reps: number of random shuffles to average
    :param seed: seed of the random generator
    :return: accuracy of the ensemble in percent (`original`), and its change
        in percentage points after each shuffle (`wrong`, `correct`, `both`)
    """
    _LOG.debug(hprint.to_str("n n_reps seed"))
    hdbg.dassert_eq(
        score_a.shape,
        score_b.shape,
        "The two verifiers must score the same pool",
    )
    hdbg.dassert_eq(
        score_a.shape,
        correct.shape,
        "Scores and labels must have the same shape",
    )
    rng = np.random.default_rng(seed)
    # Use percentiles so that the two verifiers have the same scale.
    pct = tmranks.percentiles(np.stack([score_a, score_b], axis=2))
    pct_a, pct_b = pct[:, :, 0], pct[:, :, 1]
    original = tmbon.bon_accuracy((pct_a + pct_b) / 2, correct, [n]).mean()
    # Average the change of accuracy over the random shuffles.
    names = {
        "wrong only": "wrong",
        "correct only": "correct",
        "both classes": "both",
    }
    changes = dict.fromkeys(names.values(), 0.0)
    for _ in range(n_reps):
        shuffled = api_cell3_3_shuffle_within_class(pct_b, correct, rng)
        for label, moved in shuffled.items():
            acc = tmbon.bon_accuracy((pct_a + moved) / 2, correct, [n]).mean()
            changes[names[label]] += 100.0 * float(acc - original) / n_reps
    effects = {"original": 100.0 * float(original)} | changes
    return effects


# #############################################################################
# Example notebook, Cell 1.1: Five answers
# #############################################################################


def ex_cell1_1_pick_partner(
    *, figsize: Optional[Tuple[float, float]] = None
) -> ipywidgets.VBox:
    """
    Try both teammates on the five rankings from the blog.

    :param figsize: size of the figure
    :return: pair controls and the lowest rank sum
    """

    def lesson(pair: str) -> tuple:
        table = pd.DataFrame(
            {
                "Answer": [1, 2, 3, 4, 5],
                "Correct?": ["Yes", "Yes", "No", "No", "No"],
                "A": [2, 3, 1, 4, 5],
                "B": [3, 2, 1, 5, 4],
                "C": [2, 3, 5, 1, 4],
            }
        )
        table.columns.name = "Classroom puzzle / lowest total wins"
        if pair == "Rankings":
            table["Total"] = "-"
            return (
                table,
                None,
                (
                    "1 means favorite.\n\nWhich teacher would\nyou pair with A?\n"
                    "Try B or C."
                ),
            )
        table["Total"] = table["A"] + table[pair[-1]]
        row = table["Total"].idxmin()
        table.attrs["wrong"] = table.loc[row, "Correct?"] == "No"
        reason = (
            "Both put the same\nmistake first."
            if pair == "A + B"
            else "Their shared second\nchoice wins."
        )
        message = (
            f"{pair} pick answer {row + 1}.\n"
            f"Correct? {table.loc[row, 'Correct?']}\n\n{reason}"
        )
        return table, row, message

    return _choice_view(["Rankings", "A + B", "A + C"], lesson, figsize)


# #############################################################################
# Example notebook, Cell 1.1: Summary tables
# #############################################################################


def ex_cell1_1_load_summary(
    *, summary_dir: str = SUMMARY_DIR
) -> Dict[str, pd.DataFrame]:
    """
    Load the summary tables of the experiments.

    The tables are written by `python -m tailcofool.experiments.summary` from
    the outputs of the experiment scripts.

    :param summary_dir: dir with the CSV files
        - Default: `SUMMARY_DIR`
    :return: tables by name, e.g., `h1_pairs`
    """
    _LOG.debug(hprint.to_str("summary_dir"))
    hdbg.dassert_dir_exists(summary_dir, "The summary dir is missing")
    tables = {}
    for name in SUMMARY_TABLES:
        path = os.path.join(summary_dir, name + ".csv")
        hdbg.dassert_file_exists(path, "A summary table is missing")
        tables[name] = pd.read_csv(path)
    _LOG.debug("Loaded %d tables from '%s'", len(tables), summary_dir)
    return tables


def ex_cell1_1_describe_summary(tables: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    List the summary tables with their sizes.

    :param tables: summary tables from `ex_cell1_1_load_summary()`
    :return: one row per table with its number of rows and columns
    """
    rows = [
        {"table": name, "rows": len(table), "columns": table.shape[1]}
        for name, table in tables.items()
    ]
    summary = pd.DataFrame(rows)
    return summary


# #############################################################################
# Example notebook, Cell 1.2: The setting
# #############################################################################


def ex_cell1_2_setting_table(tables: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Show what selection can gain on each file, in percent.

    :param tables: summary tables from `ex_cell1_1_load_summary()`
    :return: one row per file with the accuracy of
        - the first sample
        - the majority vote over the 100 candidates
        - the best single verifier at N = 25, chosen by cross-fitting
        - an oracle that picks a correct answer when the 25 samples have one
    """
    h0 = _keep_main_files(_get_table(tables, "h0_herding"))
    # Pick the sample count that defines each column.
    columns = {
        "first sample": "acc_25",
        "majority vote over all candidates": "acc_100",
        "best single verifier (cross-fitted)": "acc_25",
        "pass@N (oracle)": "acc_25",
    }
    setting = {}
    for method, column in columns.items():
        rows = h0[h0["method"] == method].set_index("dataset")
        setting[method] = 100.0 * rows[column]
    setting_df = pd.DataFrame(setting).round(1)
    setting_df.columns = [
        "first sample",
        "majority vote (N=100)",
        "best single verifier (N=25)",
        "oracle (N=25)",
    ]
    return setting_df


# #############################################################################
# Example notebook, Cell 1.3: Endorsement of the mistakes of one selector
# #############################################################################


def ex_cell1_3_plot_endorsement(
    tables: Dict[str, pd.DataFrame],
    selector: str,
    *,
    tie: str = "strict",
    figsize: Optional[Tuple[float, float]] = None,
) -> None:
    """
    Plot how often each verifier endorses the mistakes picked by a selector.

    A mistake is endorsed when the evaluator scores it above every correct
    answer among the 25 samples. The control is a random wrong answer from the
    same samples.

    :param tables: summary tables from `ex_cell1_1_load_summary()`
    :param selector: verifier that makes the best-of-25 pick, e.g., `Skywork`
    :param tie: how ties of the evaluator count
        - `strict`: a tie is not an endorsement
        - `inclusive`: a tie is an endorsement
    :param figsize: figure size as (width, height)
        - Default: `None` (uses `plt.rcParams["figure.figsize"]`)
    """
    detail = _get_table(tables, "pairs_endorsement_detail")
    hdbg.dassert_in(
        selector,
        set(detail["selector"]),
        "The selector must be one of the verifiers of the file",
    )
    rows = detail[(detail["selector"] == selector) & (detail["tie"] == tie)]
    rows = rows.sort_values("selected", ascending=False)
    # Say in the label if the evaluator is a process model.
    is_process = rows["kind"].str.endswith("prm")
    label = rows["evaluator"] + np.where(is_process, " (process)", "")
    rates = pd.DataFrame(
        {
            "evaluator": label.to_numpy(),
            "mistake picked by " + selector: 100.0 * rows["selected"].to_numpy(),
            "random wrong answer": 100.0 * rows["random"].to_numpy(),
        }
    )
    # Draw the two rates side by side for each evaluator.
    figsize = _get_figsize(figsize)
    _, ax = plt.subplots(figsize=figsize)
    long = rates.melt(
        id_vars="evaluator", var_name="candidate", value_name="rate"
    )
    sns.barplot(
        data=long,
        x="evaluator",
        y="rate",
        hue="candidate",
        palette=["#b03a2e", "#d5d8dc"],
        ax=ax,
    )
    # Write the rate on top of each bar.
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f", fontsize=9)
    ax.set_xlabel("evaluator")
    ax.set_ylabel("scored above every correct answer (%)")
    ax.tick_params(axis="x", rotation=45)
    file_label = FILE_LABELS[rows["file"].iloc[0]]
    event_rate = 100.0 * rows["event_rate"].iloc[0]
    ax.set_title(
        f"{file_label}, N = {BUDGET_N}: {selector} picks a wrong answer although"
        f" a correct one was sampled in {event_rate:.0f}% of the draws"
    )
    plt.show()


# #############################################################################
# Example notebook, Cell 1.4: Endorsement by kind of pair
# #############################################################################


def ex_cell1_4_endorsement_by_kind(
    tables: Dict[str, pd.DataFrame], *, tie: str = "strict"
) -> pd.DataFrame:
    """
    Average the endorsement rates over all the pairs of each kind and file.

    :param tables: summary tables from `ex_cell1_1_load_summary()`
    :param tie: how ties of the evaluator count, `strict` or `inclusive`
    :return: one row per kind of pair (selector first, evaluator second), with
        the mean over the 8 files, in percent, of
        - `picked mistake`: rate for the mistake picked by the selector
        - `random wrong`: rate for a random wrong answer
        - `gap`: difference of the two in percentage points
        - `files with gap > 0`: number of files with a positive gap
    """
    groups = _keep_main_files(_get_table(tables, "pairs_endorsement"))
    groups = groups[(groups["n"] == BUDGET_N) & (groups["tie"] == tie)]
    by_kind = groups.groupby("kind")
    endorsement = pd.DataFrame(
        {
            "picked mistake": 100.0 * by_kind["selected"].mean(),
            "random wrong": 100.0 * by_kind["random"].mean(),
            "gap": by_kind["gap_pp"].mean(),
            "files with gap > 0": by_kind["gap_pp"].apply(
                lambda x: (x > 0).sum()
            ),
        }
    )
    endorsement.index = [
        "selector " + KIND_LABELS[kind].replace(" and ", ", evaluator ")
        for kind in endorsement.index
    ]
    endorsement = endorsement.round(1)
    return endorsement


# #############################################################################
# Example notebook, Cell 2.1: Lift against correlation
# #############################################################################


def ex_cell2_1_plot_lift_vs_correlation(
    tables: Dict[str, pd.DataFrame],
    *,
    q: float = 0.9,
    figsize: Optional[Tuple[float, float]] = None,
) -> None:
    """
    Plot the tail co-fooling lift of every pair against its correlation.

    The dotted line is the lift of a Gaussian copula with the same correlation,
    at the nominal tail level.

    :param tables: summary tables from `ex_cell1_1_load_summary()`
    :param q: tail level, e.g., 0.9 for the top 10% of the wrong answers
    :param figsize: figure size as (width, height)
        - Default: `None` (uses `plt.rcParams["figure.figsize"]`)
    """
    pairs = _keep_main_files(_get_table(tables, "h1_pairs"))
    hdbg.dassert_in(q, set(pairs["q"]), "The tail level is not in the table")
    pairs = pairs[(pairs["q"] == q) & pairs["reliable"]].copy()
    pairs["pair"] = pairs["kind"].map(KIND_LABELS)
    pairs["generator"] = np.where(
        pairs["file"].str.endswith("_8b"), "Llama 3.1 8B", "Llama 3.1 70B"
    )
    figsize = _get_figsize(figsize)
    _, axes = plt.subplots(1, 2, figsize=figsize, sharey=True)
    # Lift of a Gaussian copula as a function of the correlation.
    rho_grid = np.linspace(pairs["rho_z"].min(), pairs["rho_z"].max(), 80)
    gauss_lift = tmcofool.gaussian_lambda(rho_grid, q) / (1.0 - q)
    for ax, (generator, rows) in zip(
        axes, pairs.groupby("generator", sort=False)
    ):
        sns.scatterplot(
            data=rows,
            x="rho_z",
            y="lift_ind",
            hue="pair",
            hue_order=[
                KIND_LABELS[kind] for kind in ("orm-orm", "orm-prm", "prm-prm")
            ],
            alpha=0.6,
            ax=ax,
        )
        ax.plot(
            rho_grid,
            gauss_lift,
            linestyle=":",
            color="gray",
            alpha=0.8,
            label="Gaussian copula",
        )
        ax.axhline(1.0, color="black", linewidth=0.8)
        ax.set_yscale("log")
        ax.set_xlabel("correlation on the wrong answers")
        ax.set_ylabel("lift over independence, top %d%%" % round(100 * (1 - q)))
        # A log scale cannot show a lift of 0: say how many pairs are missing.
        n_zero = int((rows["lift_ind"] <= 0).sum())
        title = f"{generator}: {len(rows)} pairs in 4 benchmarks"
        if n_zero > 0:
            title += f" ({n_zero} with lift 0 not drawn)"
        ax.set_title(title)
        ax.legend(loc="upper left")
    plt.show()


# #############################################################################
# Example notebook, Cell 2.2: Lift by kind of pair
# #############################################################################


def ex_cell2_2_lift_by_kind(
    tables: Dict[str, pd.DataFrame], *, q: float = 0.9
) -> pd.DataFrame:
    """
    Compute the median lift of the pairs of each kind in each file.

    :param tables: summary tables from `ex_cell1_1_load_summary()`
    :param q: tail level, e.g., 0.9 for the top 10% of the wrong answers
    :return: median lift over independence, one row per file and one column
        per kind of pair
    """
    pairs = _keep_main_files(_get_table(tables, "h1_pairs"))
    pairs = pairs[(pairs["q"] == q) & pairs["reliable"]]
    lift = pairs.pivot_table(
        index="dataset",
        columns="kind",
        values="lift_ind",
        aggfunc="median",
        observed=True,
    )
    lift = lift.rename(columns=KIND_LABELS).round(2)
    lift.columns.name = None
    return lift


# #############################################################################
# Example notebook, Cell 3.1: Sticky notes
# #############################################################################


def ex_cell3_1_swap_notes(
    *, figsize: Optional[Tuple[float, float]] = None
) -> ipywidgets.VBox:
    """
    Move the second teacher's scores only between answers of the same class.

    :param figsize: size of the figure
    :return: swap controls and the result of each move
    """

    def lesson(move: str) -> tuple:
        table = pd.DataFrame(
            {
                "Answer": ["Right 1", "Right 2", "Wrong 1", "Wrong 2"],
                "A": [8, 1, 9, 2],
                "B before": [8, 2, 9, 3],
            }
        )
        table.columns.name = "Sticky notes / highest total wins"
        # Each class contains exactly two answers, so a swap is unambiguous.
        order = [0, 1, 2, 3]
        if move in ("Correct only", "Both"):
            order[:2] = [1, 0]
        if move in ("Wrong only", "Both"):
            order[2:] = [3, 2]
        table["B now"] = table["B before"].to_numpy()[order]
        table["Total"] = table["A"] + table["B now"]
        row = table["Total"].idxmax()
        table.attrs["wrong"] = row >= 2
        message = (
            f"{table.loc[row, 'Answer']} wins with "
            f"{table.loc[row, 'Total']}.\n\n"
            f"A picks {table.loc[table['A'].idxmax(), 'Answer']}.\n"
            f"B picks {table.loc[table['B now'].idxmax(), 'Answer']}."
        )
        return table, row, message

    return _choice_view(
        ["Original", "Wrong only", "Correct only", "Both"], lesson, figsize
    )


# #############################################################################
# Example notebook, Cell 3.1: Within-class shuffles
# #############################################################################


def ex_cell3_1_plot_shuffle_effects(
    tables: Dict[str, pd.DataFrame],
    *,
    kind: str = "orm-orm",
    figsize: Optional[Tuple[float, float]] = None,
) -> None:
    """
    Plot the change of ensemble accuracy after the within-class shuffles.

    :param tables: summary tables from `ex_cell1_1_load_summary()`
    :param kind: kind of pair, e.g., `orm-orm`
    :param figsize: figure size as (width, height)
        - Default: `None` (uses `plt.rcParams["figure.figsize"]`)
    """
    groups = _keep_main_files(_get_table(tables, "pairs_shuffle"))
    hdbg.dassert_in(kind, set(groups["kind"]), "The kind of pair is not valid")
    groups = groups[(groups["kind"] == kind) & (groups["n"] == BUDGET_N)]
    groups = groups.set_index("dataset")
    labels = {
        "wrong": "shuffle among wrong answers",
        "correct": "shuffle among correct answers",
        "both": "shuffle inside both classes",
    }
    effects = groups[list(labels)].rename(columns=labels)
    # Half-widths of the intervals, in the layout that `plot.bar()` expects.
    errors = np.array(
        [
            [
                (groups[name] - groups[name + "_lo"]).to_numpy(),
                (groups[name + "_hi"] - groups[name]).to_numpy(),
            ]
            for name in labels
        ]
    )
    figsize = _get_figsize(figsize)
    _, ax = plt.subplots(figsize=figsize)
    effects.plot.bar(
        ax=ax, yerr=errors, color=["#1e8449", "#b03a2e", "#7f8c8d"], capsize=2
    )
    # Write the change next to each bar, skipping the error-bar containers.
    for container in ax.containers:
        if isinstance(container, mcontainer.BarContainer):
            labels = [
                "%+.1f" % (round(x, 1) + 0.0) for x in container.datavalues
            ]
            ax.bar_label(container, labels=labels, fontsize=8, padding=4)
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xlabel("")
    ax.set_ylabel("change of accuracy (points)")
    ax.tick_params(axis="x", rotation=30)
    n_pairs = int(groups["pairs"].sum())
    ax.set_title(
        f"Rank mean of 2 {KIND_LABELS[kind].split(' and ')[0]} models,"
        f" N = {BUDGET_N}: mean over {n_pairs} pairs"
    )
    plt.show()


# #############################################################################
# Example notebook, Cell 3.2: The same shuffles on Gaussian scores
# #############################################################################


def ex_cell3_2_simulate_gaussian_shuffle(
    rhos: List[float],
    *,
    n_problems: int = 300,
    n_candidates: int = 100,
    accuracy: float = 0.5,
    seed: int = 949,
) -> pd.DataFrame:
    """
    Apply the within-class shuffles to two verifiers with Gaussian noise.

    Each verifier scores a candidate as its correctness plus Gaussian noise.
    The two noises have the same correlation among the wrong and among the
    correct answers, so the pair has no tail dependence beyond its correlation.

    :param rhos: correlations of the two noises to simulate
    :param n_problems: number of problems
    :param n_candidates: number of candidate answers per problem
    :param accuracy: probability that a candidate is correct
    :param seed: seed of the random generator
    :return: one row per correlation, with the accuracy of the ensemble in
        percent and its change in percentage points after each shuffle
    """
    _LOG.debug(hprint.to_str("rhos n_problems n_candidates accuracy seed"))
    rows = []
    for rho in rhos:
        hdbg.dassert_lte(abs(rho), 1.0, "A correlation must be in [-1, 1]")
        rng = np.random.default_rng(seed)
        shape = (n_problems, n_candidates)
        correct = rng.random(shape) < accuracy
        noise_a = rng.normal(size=shape)
        noise_b = rho * noise_a + np.sqrt(1.0 - rho**2) * rng.normal(size=shape)
        effects = api_cell3_4_shuffle_effects(
            correct + noise_a, correct + noise_b, correct
        )
        rows.append({"correlation": rho} | effects)
    simulated = pd.DataFrame(rows).set_index("correlation").round(2)
    return simulated


# #############################################################################
# Example notebook, Cell 3.3: The Gaussian-copula control
# #############################################################################


def ex_cell3_3_gaussian_control(
    tables: Dict[str, pd.DataFrame], *, q: float = 0.9
) -> pd.DataFrame:
    """
    Split the co-fooling of each kind of pair into correlation and excess.

    `lambda` is the share of the top wrong answers of one verifier that are
    also top wrong answers of the other. The benchmark is the same share under
    a Gaussian copula with the calibrated correlation of the pair.

    :param tables: summary tables from `ex_cell1_1_load_summary()`
    :param q: tail level, e.g., 0.9 for the top 10% of the wrong answers
    :return: one row per kind of pair, with means over the reliable pairs of
        the 8 files
        - `pairs`: number of pairs
        - `correlation`: correlation on the wrong answers
        - `lift`: lift over independence
        - `lambda` and `lambda Gaussian`: observed share and calibrated
          benchmark
        - `excess`: difference of the two
        - `interval above 0 (%)` and `interval below 0 (%)`: share of pairs
          whose 95% interval of the excess excludes zero on each side
    """
    pairs = _keep_main_files(_get_table(tables, "h1_pairs"))
    hdbg.dassert_in(q, set(pairs["q"]), "The tail level is not in the table")
    pairs = pairs[(pairs["q"] == q) & pairs["reliable"]].copy()
    pairs["above"] = pairs["excess_cal_lo"] > 0
    pairs["below"] = pairs["excess_cal_hi"] < 0
    by_kind = pairs.groupby("kind")
    control = pd.DataFrame(
        {
            "pairs": by_kind.size(),
            "correlation": by_kind["rho_z"].mean().round(2),
            "lift": by_kind["lift_ind"].mean().round(2),
            "lambda": by_kind["lam"].mean().round(3),
            "lambda Gaussian": by_kind["lam_gauss_cal"].mean().round(3),
            "excess": by_kind["excess_cal"].mean().round(3),
            "interval above 0 (%)": (100.0 * by_kind["above"].mean()).round(0),
            "interval below 0 (%)": (100.0 * by_kind["below"].mean()).round(0),
        }
    )
    control.index = [KIND_LABELS[kind] for kind in control.index]
    return control


# #############################################################################
# Example notebook, Cell 4.1: Herding check
# #############################################################################


def ex_cell4_1_herding_table(tables: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Compare the ensembles with the best single verifier at N = 25.

    The best single verifier is chosen by cross-fitting from the same pool of
    verifiers that the larger ensemble uses, with one score per verifier.

    :param tables: summary tables from `ex_cell1_1_load_summary()`
    :return: one row per file with the accuracy in percent of the best single
        verifier and of the two rank-mean ensembles, and the gain of the larger
        ensemble over the best single verifier in points with its 95% interval
    """
    h0 = _keep_main_files(_get_table(tables, "h0_herding"))
    methods = {
        "best single verifier (cross-fitted)": "best single",
        "rank mean of outcome models": "outcome models",
        "rank mean of outcome and process models": "outcome and process models",
    }
    herding = {}
    for method, label in methods.items():
        rows = h0[h0["method"] == method].set_index("dataset")
        herding[label] = (100.0 * rows["acc_25"]).round(1)
    herding_df = pd.DataFrame(herding)
    # The table stores single minus ensemble: flip it to read it as a gain.
    rows = h0[h0["method"] == "rank mean of outcome and process models"]
    rows = rows.set_index("dataset")
    herding_df["ensemble minus best single"] = [
        _format_interval(-value, -high, -low, scale=100.0, decimals=2)
        for value, low, high in zip(
            rows["single_minus_method"],
            rows["single_minus_method_lo"],
            rows["single_minus_method_hi"],
        )
    ]
    return herding_df


# #############################################################################
# Example notebook, Cell 4.5: Predicting the gain of a pair
# #############################################################################


def ex_cell4_5_prediction_table(tables: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Show the held-out error of the forecasts of the gain of a pair.

    :param tables: summary tables from `ex_cell1_1_load_summary()`
    :return: mean absolute error in points, one row per file and a last row
        with the mean over the files, for
        - `controls`: regression on quality, mechanism, lineage, correlation
        - `+ wrong tail`: the same plus the overlap of the wrong tails
        - `+ both tails`: the same plus the overlap of the correct tails
        - `measured on labels`: the gain measured on the calibration problems
    """
    prediction = _keep_main_files(_get_table(tables, "pairs_prediction"))
    prediction = prediction.set_index("dataset")
    columns = {
        "base": "controls",
        "wrong": "+ wrong tail",
        "both": "+ both tails",
        "direct": "measured on labels",
    }
    errors = prediction[list(columns)].rename(columns=columns)
    errors.index = errors.index.astype(str)
    errors.loc["mean of the files"] = errors.mean()
    errors = errors.round(3)
    return errors


# #############################################################################
# Example notebook, Cell 4.6: Blocked draws
# #############################################################################


def ex_cell4_6_try_weights(
    *, figsize: Optional[Tuple[float, float]] = None
) -> ipywidgets.VBox:
    """
    Change the weight of A in a draw with a dominated correct answer.

    :param figsize: size of the figure
    :return: weight slider and combined grades
    """
    slider, box = htutori.build_widget_control(
        "A (%)", "Weight of A", 0, 100, 1, 50, is_float=False
    )

    def lesson(weight: int) -> tuple:
        table = pd.DataFrame(
            {
                "Answer": ["Right", "Wrong 1", "Wrong 2"],
                "A": [7, 9, 4],
                "B": [8, 9, 6],
            }
        )
        table.columns.name = "Blocked draw / highest weighted grade wins"
        grade = (weight * table["A"] + (100 - weight) * table["B"]) / 100
        table["Grade"] = grade.map("{:.2f}".format)
        row = grade.idxmax()
        table.attrs["wrong"] = row != 0
        message = (
            f"A gets {weight}% of the vote.\nB gets {100 - weight}%.\n\n"
            f"{table.loc[row, 'Answer']} leads the\nright answer by "
            f"{grade[row] - grade[0]:.2f}."
        )
        return table, row, message

    return _classroom_view(slider, box, lesson, figsize)


# #############################################################################
# Example notebook, Cell 4.6: Draws that no weighting of a pair can rescue
# #############################################################################


def ex_cell4_6_load_blocked_draws(
    *, summary_dir: str = SUMMARY_DIR
) -> pd.DataFrame:
    """
    Load the table of the blocked draws.

    The table is written by `python -m
    tailcofool.experiments.blocked_draws`. A draw of N samples is blocked for
    a panel of verifiers when it has a correct answer and each correct answer
    scores below some wrong answer on every verifier of the panel.

    :param summary_dir: dir with the CSV file
        - Default: `SUMMARY_DIR`
    :return: one row per source, population, panel, and number of samples,
        with the shares in percent of the draws
    """
    path = os.path.join(summary_dir, BLOCKED_FILE)
    hdbg.dassert_file_exists(path, "The table of the blocked draws is missing")
    blocked = pd.read_csv(path)
    return blocked


def _get_blocked_rows(
    blocked: pd.DataFrame, panel: str, n: int, *, weaver: bool = True
) -> pd.DataFrame:
    """
    Select the rows of one panel and one number of samples.

    :param blocked: table from `ex_cell4_6_load_blocked_draws()`
    :param panel: name of the panel, e.g., `orm-orm pairs`
    :param n: number of samples of a draw
    :param weaver: keep the 8 released files, or the run of the harness
        - Default: `True`
    :return: rows for all the candidates, one per file or one for the run
    """
    released = blocked["source"].isin(list(FILE_LABELS))
    mask = (blocked["panel"] == panel) & (blocked["n"] == n)
    mask &= (blocked["population"] == "all") & (released == weaver)
    rows = blocked[mask]
    hdbg.dassert_lt(0, len(rows), "No row for panel='%s' n=%s", panel, n)
    if weaver:
        rows = _keep_main_files(rows.rename(columns={"source": "file"}))
    return rows


def ex_cell4_6_blocked_by_kind(
    blocked: pd.DataFrame, *, n: int = BUDGET_N
) -> pd.DataFrame:
    """
    Compare the blocked draws of the pairs with those of independent pairs.

    :param blocked: table from `ex_cell4_6_load_blocked_draws()`
    :param n: number of samples of a draw
        - Default: `BUDGET_N`
    :return: one row per kind of pair, as means over the 8 files of
        - `blocked (%)`: share of blocked draws
        - `if independent (%)`: the same after the scores of one verifier are
          shuffled inside the wrong and inside the correct answers
        - `added (points)`: the difference
        - `files above 0`: files where the interval of the difference is
          above 0
    """
    rows = []
    for kind in ("orm-orm", "orm-prm", "prm-prm"):
        files = _get_blocked_rows(blocked, kind + " pairs", n)
        rows.append(
            {
                "pair": KIND_LABELS[kind],
                "pairs": int(files["panels"].sum()),
                "blocked (%)": files["blocked"].mean(),
                "if independent (%)": files["blocked_indep"].mean(),
                "added (points)": files["excess"].mean(),
                "files above 0": "%d of %d"
                % ((files["excess_lo"] > 0).sum(), len(files)),
            }
        )
    table = pd.DataFrame(rows).set_index("pair").round(1)
    return table


# #############################################################################
# Example notebook, Cell 5.1: How deep a tail the pool can resolve
# #############################################################################


def ex_cell5_1_tail_resolution(n_wrong: List[int]) -> pd.DataFrame:
    """
    Show how deep a tail a number of wrong answers per problem can resolve.

    :param n_wrong: numbers of wrong answers per problem to compare
    :return: one row per number of wrong answers, with
        - `deepest level`: highest tail level that has a wrong answer above it
        - `in the top 10%`, `in the top 1%`, `in the top 0.1%`: wrong answers
          of one problem beyond each level
    """
    hdbg.dassert_lt(0, len(n_wrong), "At least one count is needed")
    counts = pd.Series(n_wrong, dtype=float)
    resolution = pd.DataFrame(
        {
            "deepest level": tmranks.max_resolvable_q(counts.to_numpy()).round(
                4
            ),
            "in the top 10%": 0.1 * counts.to_numpy(),
            "in the top 1%": 0.01 * counts.to_numpy(),
            "in the top 0.1%": 0.001 * counts.to_numpy(),
        },
        index=pd.Index(n_wrong, name="wrong answers per problem"),
    )
    return resolution


# #############################################################################
# Example notebook, Cell 5.2: Deep-tail GPU experiment
# #############################################################################


def _get_gpu_rows(
    results: pd.DataFrame, readout: str, *, control: Optional[str] = None
) -> pd.DataFrame:
    """
    Get the rows of one read-out of the GPU results.

    :param results: table from `ex_cell5_2_load_gpu_results()`
    :param readout: name of the read-out, e.g., `lift`
    :param control: value of the column `control` to keep, e.g.,
        `length bands`
        - Default: all the rows of the read-out
    :return: the rows, in the order of the table
    """
    hdbg.dassert_in(
        "readout", results.columns, "The GPU results are not available"
    )
    rows = results[results["readout"] == readout]
    if control is not None:
        rows = rows[rows["control"] == control]
    hdbg.dassert_lt(0, len(rows), "The read-out is not in the GPU results")
    return rows


def ex_cell5_2_load_gpu_results(
    *, summary_dir: str = SUMMARY_DIR
) -> pd.DataFrame:
    """
    Load the results of the deep-tail GPU experiment, or its plan.

    :param summary_dir: dir where the results file is saved
        - Default: `SUMMARY_DIR`
    :return: the results table when `GPU_RESULTS_FILE` is in the dir, otherwise
        a table that describes the planned experiment with status `pending`
    """
    path = os.path.join(summary_dir, GPU_RESULTS_FILE)
    if os.path.exists(path):
        _LOG.debug("Loading the GPU results from '%s'", path)
        results = pd.read_csv(path)
    else:
        _LOG.debug("No GPU results in '%s': showing the plan", path)
        plan = {
            "status": "pending: not run yet",
            "pipeline": "harness/harness.py",
            "smoke test": "20 problems x 16 candidates",
            "full run": "sized after the smoke test",
            "reason": "100 candidates resolve only the top 10% tail",
            "read-outs": "lift, excess, endorsement in deeper tails",
            "results file": os.path.join("results_summary", GPU_RESULTS_FILE),
        }
        results = pd.DataFrame({"deep-tail GPU experiment": pd.Series(plan)})
    return results


def ex_cell5_2_describe_gpu_results(results: pd.DataFrame) -> pd.DataFrame:
    """
    List the read-outs of the GPU results.

    :param results: table from `ex_cell5_2_load_gpu_results()`
    :return: one row per read-out, with the candidates it uses and its number
        of rows, or the plan as it is when the experiment has not run
    """
    summary = results
    if "readout" in results.columns:
        groups = results.groupby("readout", sort=False)
        summary = pd.DataFrame(
            {
                "candidates": groups["population"].first(),
                "rows": groups.size(),
            }
        )
        summary.index.name = "read-out"
    return summary


# #############################################################################
# Example notebook, Cell 5.3: Label audit of the GPU run
# #############################################################################


def ex_cell5_3_gpu_audit_table(
    *, summary_dir: str = SUMMARY_DIR
) -> pd.DataFrame:
    """
    Count the hand grades of the wrong answers sampled for the label audit.

    :param summary_dir: dir where the file of the grades is saved
        - Default: `SUMMARY_DIR`
    :return: one row per group of sampled answers, with the number of answers
        of each grade
        - `top 5% of both reward models`: wrong answers that both outcome
          reward models rank in their top 5% of the problem
        - `other wrong answers`: a random sample of the rest
    """
    path = os.path.join(summary_dir, GPU_AUDIT_FILE)
    hdbg.dassert_file_exists(path, "The file of the audit grades is missing")
    audit = pd.read_csv(path)
    # A grade is `no`, `yes` or `borderline: <reason>`.
    audit["graded correct"] = audit["correct_by_hand"].str.split(":").str[0]
    labels = {
        "top": "top 5% of both reward models",
        "other": "other wrong answers",
    }
    audit["sampled from"] = pd.Categorical(
        audit["group"].map(labels), categories=list(labels.values())
    )
    counts = pd.crosstab(audit["sampled from"], audit["graded correct"])
    counts = counts.reindex(columns=["no", "borderline", "yes"], fill_value=0)
    counts["answers"] = counts.sum(axis=1)
    return counts


# #############################################################################
# Example notebook, Cell 5.4: Tail overlap of the GPU run
# #############################################################################


def ex_cell5_4_gpu_tail_table(results: pd.DataFrame) -> pd.DataFrame:
    """
    Show the shared top wrong answers of the 2 reward models at each level.

    :param results: table from `ex_cell5_2_load_gpu_results()`
    :return: one row per way to rank the wrong answers and tail level with an
        estimate, with
        - `overlap (%)`: share of the top wrong answers of one reward model
          that are also top wrong answers of the other
        - `independent (%)`: the same share for independent verifiers
        - `lift` and `lift interval`: ratio of the 2, with its 95% interval
        - `Gaussian (%)`: the same share under the calibrated Gaussian copula
        - `excess (points)`: overlap minus Gaussian, with its 95% interval
        - `reliable`: the level has enough wrong answers above it
    """
    keys = ["control", "level"]
    lift = _get_gpu_rows(results, "lift")
    excess = _get_gpu_rows(results, "calibrated excess")
    rows = lift.merge(excess, on=keys, suffixes=("_lift", "_excess"))
    rows = rows[rows["estimate_lift"].notna()]
    table = pd.DataFrame(
        {
            "ranks inside": rows["control"].map(GPU_RANK_LABELS),
            "top share": rows["level"].str.replace("top ", ""),
            "overlap (%)": rows["observed_lift"].round(1),
            "independent (%)": rows["reference_lift"].round(1),
            "lift": rows["estimate_lift"].round(1),
            "lift interval": [
                "%.1f to %.1f" % values
                for values in zip(rows["lo_lift"], rows["hi_lift"])
            ],
            "Gaussian (%)": rows["reference_excess"].round(1),
            "excess (points)": [
                _format_interval(*values)
                for values in zip(
                    rows["estimate_excess"], rows["lo_excess"], rows["hi_excess"]
                )
            ],
            "reliable": rows["reliable_lift"],
        }
    ).set_index(["ranks inside", "top share"])
    return table


# #############################################################################
# Example notebook, Cell 5.5: Endorsement of mistakes in the GPU run
# #############################################################################


def ex_cell5_5_gpu_endorsement_table(results: pd.DataFrame) -> pd.DataFrame:
    """
    Show how often one reward model endorses the selected mistake of the other.

    :param results: table from `ex_cell5_2_load_gpu_results()`
    :return: one row per number of samples, with the share of endorsed answers
        - `selected mistake (%)`: the wrong answer picked by the selector
        - `other wrong answers (%)`: the other wrong answers of the samples
        - `same length band (%)`: those in the length band of the pick
        - `gap (points)`: selected mistake minus same length band, with its
          95% interval
    """
    others = _get_gpu_rows(results, "endorsement", control="other wrong answers")
    band = _get_gpu_rows(
        results, "endorsement", control="other wrong answers of the length band"
    )
    rows = others.merge(band, on="level", suffixes=("_others", "_band"))
    table = pd.DataFrame(
        {
            "samples": rows["level"].str.replace("N=", "").astype(int),
            "selected mistake (%)": rows["observed_band"].round(1),
            "other wrong answers (%)": rows["reference_others"].round(1),
            "same length band (%)": rows["reference_band"].round(1),
            "gap (points)": [
                _format_interval(*values)
                for values in zip(
                    rows["estimate_band"], rows["lo_band"], rows["hi_band"]
                )
            ],
        }
    ).set_index("samples")
    return table


# #############################################################################
# Example notebook, Cell 5.6: Within-class shuffles in the GPU run
# #############################################################################


def ex_cell5_6_gpu_shuffle_table(results: pd.DataFrame) -> pd.DataFrame:
    """
    Show the change of accuracy of the 2 reward models after each shuffle.

    :param results: table from `ex_cell5_2_load_gpu_results()`
    :return: one row per number of samples, with
        - `accuracy (%)`: best-of-N accuracy of the rank mean of the 2 models
        - `wrong answers shuffled` and `correct answers shuffled`: change of
          that accuracy in points, with its 95% interval
    """
    wrong = _get_gpu_rows(results, "shuffle", control="wrong answers shuffled")
    correct = _get_gpu_rows(
        results, "shuffle", control="correct answers shuffled"
    )
    rows = wrong.merge(correct, on="level", suffixes=("_wrong", "_correct"))
    table = pd.DataFrame(
        {
            "samples": rows["level"].str.replace("N=", "").astype(int),
            "accuracy (%)": rows["reference_wrong"].round(1),
        }
    )
    for name in ("wrong", "correct"):
        table[f"{name} answers shuffled"] = [
            _format_interval(*values)
            for values in zip(
                rows[f"estimate_{name}"], rows[f"lo_{name}"], rows[f"hi_{name}"]
            )
        ]
    table = table.set_index("samples")
    return table


# #############################################################################
# Example notebook, Cell 5.8: Expected results of the GPU run
# #############################################################################


def ex_cell5_8_gpu_expectations_table(results: pd.DataFrame) -> pd.DataFrame:
    """
    Compare the results expected before the GPU run with its results.

    An expectation holds when the 95% interval of the result is on the expected
    side of the value of no effect.

    :param results: table from `ex_cell5_2_load_gpu_results()`
    :return: one row per check, with
        - `read-out`, `on`, `level`: the result that is checked
        - `expected`: side of the value of no effect, which is 1 for a ratio
          and 0 for a difference in points
        - `result`: estimate with its 95% interval
        - `holds`: `yes`, `no`, or `level not reliable` when the level has too
          few wrong answers above it
    """
    samples = _get_gpu_rows(results, "endorsement")["level"]
    largest = "N=%d" % samples.str.replace("N=", "").astype(int).max()
    budget = "N=%d" % BUDGET_N
    bands = "length bands"
    same_band = "other wrong answers of the length band"
    # Read-out, control, level, value of no effect, and expected side.
    checks = [
        ("lift", bands, "top 10%", 1.0, "above"),
        ("lift", bands, "top 5%", 1.0, "above"),
        ("calibrated excess", bands, "top 10%", 0.0, "above"),
        ("endorsement", same_band, budget, 0.0, "above"),
        ("endorsement", same_band, largest, 0.0, "above"),
        ("shuffle", "wrong answers shuffled", budget, 0.0, "above"),
        ("shuffle", "correct answers shuffled", budget, 0.0, "below"),
    ]
    rows = []
    for readout, control, level, null, side in checks:
        found = _get_gpu_rows(results, readout, control=control)
        found = found[found["level"] == level]
        hdbg.dassert_eq(
            len(found), 1, "Expected one row for '%s' at '%s'", readout, level
        )
        row = found.iloc[0]
        if not row["reliable"]:
            holds = "level not reliable"
        elif side == "above":
            holds = "yes" if row["lo"] > null else "no"
        else:
            holds = "yes" if row["hi"] < null else "no"
        result = "%.1f [%.1f, %.1f]" % (row["estimate"], row["lo"], row["hi"])
        rows.append(
            {
                "read-out": readout,
                "on": control,
                "level": level,
                "expected": "%s %g" % (side, null),
                "result": result,
                "holds": holds,
            }
        )
    table = pd.DataFrame(rows)
    return table


# #############################################################################
# Example notebook, Cell 5.9: Blocked draws of the GPU run
# #############################################################################


def ex_cell5_9_gpu_blocked_table(blocked: pd.DataFrame) -> pd.DataFrame:
    """
    Show the blocked draws of the reward models of the GPU run.

    :param blocked: table from `ex_cell4_6_load_blocked_draws()`
    :return: one row per number of samples, in percent of the draws, with
        - `correct answer present (%)`: draws with a correct answer
        - `blocked (%)` and its interval for the 2 reward models, and the
          share for the larger panels of the run
        - `if independent (%)`: the share for the 2 reward models after the
          scores of one are shuffled inside each class
        - `rank mean (%)`, `vote (%)`, `weighted vote (%)`: accuracy of the
          rank mean of the 2 reward models, of the most frequent answer of
          the draw, and of the vote weighted by the ranks
    """
    released = blocked["source"].isin(list(FILE_LABELS))
    run = blocked[~released & (blocked["population"] == "all")]
    hdbg.dassert_lt(0, len(run), "The table has no run of the harness")
    panels = {panel: rows.set_index("n") for panel, rows in run.groupby("panel")}
    pair = panels[next(iter(BLOCKED_GPU_PANELS))]
    table = pd.DataFrame({"correct answer present (%)": pair["oracle"].round(1)})
    for panel, column in BLOCKED_GPU_PANELS.items():
        if panel in panels:
            table[column] = panels[panel]["blocked"].round(1)
    interval = [
        "%.1f to %.1f" % (low, high)
        for low, high in zip(pair["blocked_lo"], pair["blocked_hi"])
    ]
    table.insert(2, "interval", interval)
    table.insert(3, "if independent (%)", pair["blocked_indep"].round(1))
    table["rank mean (%)"] = pair["rank_mean"].round(1)
    table["vote (%)"] = pair["vote"].round(1)
    table["weighted vote (%)"] = pair["weighted_vote"].round(1)
    table.index.name = "samples"
    return table


# #############################################################################
# Example notebook, Cells 5.10 to 5.12: Process verifier and replication
# #############################################################################


def ex_cell5_10_process_controls(
    *, summary_dir: str = SUMMARY_DIR
) -> pd.DataFrame:
    """
    Compare the process model with the random control on the first run.

    :param summary_dir: directory of the saved results
    :return: accuracy at 25 samples and the planned checks across both budgets
    """
    path = os.path.join(summary_dir, "gpu_process_model_controls.csv")
    controls = pd.read_csv(path).pivot(
        index="third", columns=["quantity", "level"], values="estimate"
    )
    keys = [
        ("accuracy of the third score alone", "N=25"),
        ("contrasts held", "of 8"),
        ("bounds held", "of 7"),
        ("C0 competence", "N=25 and 64"),
    ]
    table = controls.loc[["process model", "random"], keys].copy()
    table.columns = ["alone at 25 (%)", "contrasts / 8", "bounds / 7", "C0"]
    table.index.name = None
    table["C0"] = table["C0"].map({1: "pass", 0: "fail"})
    return table.astype({"contrasts / 8": int, "bounds / 7": int}).round(1)


# #############################################################################
# Example notebook, Cell 5.11: Two readings of one teacher
# #############################################################################


def ex_cell5_11_try_readings(
    *, figsize: Optional[Tuple[float, float]] = None
) -> ipywidgets.VBox:
    """
    Compare two ways to summarize the very same illustrative step grades.

    :param figsize: size of the figure
    :return: grading controls and the selected solution
    """

    def lesson(method: str) -> tuple:
        table = pd.DataFrame(
            {
                "Solution": ["A", "B"],
                "Setup": [9, 4],
                "Rule": [9, 5],
                "Work": [8, 4],
                "Final": [7, 10],
            }
        )
        table.columns.name = "Illustration / higher grade wins"
        steps = table.iloc[:, 1:]
        grade = steps.mean(axis=1) if method == "Mean" else steps["Final"]
        table["Grade"] = grade.map("{:.2f}".format)
        row = grade.idxmax()
        message = (
            f"{method} picks {table.loc[row, 'Solution']}.\n\n"
            f"Winning grade = {grade[row]:.2f}\n"
            "Same four scores\nfor each solution."
        )
        return table, row, message

    return _choice_view(["Mean", "Last step"], lesson, figsize)


def ex_cell5_11_readout_table(*, summary_dir: str = SUMMARY_DIR) -> pd.DataFrame:
    """
    Compute the gain from adding the 8B verifier on the new problems.

    :param summary_dir: directory containing the fresh run in `fresh/`
    :return: both readings at full precision for the paired comparison
    """
    fresh = os.path.join(summary_dir, "fresh")
    overlap = pd.read_csv(os.path.join(fresh, "gpu_readout_overlap.csv"))
    path = os.path.join(fresh, "gpu_process_followup_accuracy.csv")
    scores = pd.read_csv(path)
    scores = scores.loc[scores["n"] == BUDGET_N]
    accuracy = scores.set_index("selector")["accuracy"]
    table = pd.DataFrame(index=["mean", "last"])
    lift = overlap.set_index("reading")["lift"]
    table["lift (both partners)"] = lift.loc[table.index]
    table["alone (%)"] = accuracy.loc[table.index]
    table["with 8B (%)"] = [accuracy[name + " + 8B"] for name in table.index]
    table["gain (pp)"] = table["with 8B (%)"] - table["alone (%)"]
    if table.isna().any().any():
        raise ValueError("Missing lift or accuracy in the replication tables")
    return table


def ex_cell5_12_gain_comparison(
    readings: pd.DataFrame, *, summary_dir: str = SUMMARY_DIR
) -> pd.DataFrame:
    """
    Compare the two gains and the two paired accuracies before rounding.

    :param readings: full-precision output of `ex_cell5_11_readout_table()`
    :param summary_dir: directory containing the fresh run in `fresh/`
    :return: mean minus last step in points with paired bootstrap intervals
    """
    path = os.path.join(summary_dir, "fresh", "gpu_process_followup.csv")
    saved = pd.read_csv(path)
    saved = saved.loc[saved["n"] == BUDGET_N].set_index("comparison")
    comparisons = {
        "Difference in gains": (
            "gain (pp)",
            "gain from adding 8B: mean minus last",
        ),
        "Final accuracy gap": ("with 8B (%)", "pair with 8B: mean minus last"),
    }
    rows = {}
    for label, (column, key) in comparisons.items():
        diff = readings.loc["mean", column] - readings.loc["last", column]
        result = saved.loc[key]
        # Allow for the precision of the exported accuracy table.
        if not np.isclose(diff, result["diff"], atol=0.001, rtol=0):
            raise ValueError(f"{label} disagrees with the saved 8B comparison")
        rows[label] = _format_interval(
            diff, result["lo"], result["hi"], decimals=2
        )
    return pd.DataFrame({"mean minus last (pp) [95% interval]": rows})
