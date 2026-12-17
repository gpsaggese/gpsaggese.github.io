"""
Helpers for the thoroughness notebooks.

`thoroughness.API.ipynb` shows how to use the library and
`thoroughness.example.ipynb` reproduces the experiments. Both call these
functions so their cells stay short. Everything here runs offline: the result
rows of the experiments are in `saved_results/`, and one cached model answer is
in `saved_results/demo_cache/`.

Import as:

import thoroughness_utils as thouti
"""

import logging
import os
import pathlib
from typing import Dict, List, Optional, Sequence, Tuple

import analysis_lib as analib
import inject_lib as injlib
import llm_client as llmcli
import pandas as pd
import validity_lib as vallib

import helpers.hnotebook as hnotebo

_LOG = logging.getLogger(__name__)

# Folder of this file, so the notebooks work from any working directory.
_HERE = pathlib.Path(__file__).resolve().parent
# Result rows of the experiments, committed so the notebooks need no key.
SAVED_DIR = _HERE / "saved_results"
# One cached answer, so the API notebook can show a model call offline.
DEMO_CACHE_DIR = SAVED_DIR / "demo_cache"
# The request whose answer is in `DEMO_CACHE_DIR`.
DEMO = {
    "provider": "anthropic",
    "model": "claude-haiku-5-5",
    "rule": "bare_except",
    "n": 5,
    "n_lines": 200,
    "seed": 0,
    "max_tokens": 16000,
}
# Where the notebooks write their figures (git-ignored, like `results/`).
FIGURE_DIR = _HERE / "results" / "notebook_figures"
# Result files of each experiment, in `SAVED_DIR`.
EXPERIMENT_FILES: Dict[str, List[str]] = {
    "E1": ["e1_bare.jsonl", "e1_docparams.jsonl", "e1_docparams_5k.jsonl"],
    "E2": ["e2_rotate.jsonl"],
    "E3": [
        "e3_bare_low.jsonl",
        "e3_bare_high.jsonl",
        "e3_docparams_low.jsonl",
        "e3_docparams_high.jsonl",
    ],
    "E4": ["e4_bare.jsonl", "e4_docparams.jsonl"],
}
# File patterns of the other packages' experiments, picked up when present.
TEAM_PATTERNS: Dict[str, str] = {"A1": "a1_*.jsonl", "B1": "b1_*.jsonl"}


def init_loggers(notebook_log: logging.Logger) -> None:
    """
    Send the log messages of the notebook and of this module to the notebook.

    :param notebook_log: the notebook's logger
    """
    hnotebo.init_loggers(notebook_log, utils_log=_LOG)


# #############################################################################
# Saved results
# #############################################################################


def saved_files(experiment: str, saved_dir: Optional[str] = None) -> List[str]:
    """
    Return the paths of an experiment's saved result files.

    E1 to E4 have fixed files. A1 and B1 files match a pattern, so they can be
    added without changing code. Missing files are left out.

    :param experiment: a key of `EXPERIMENT_FILES` or `TEAM_PATTERNS`
    :param saved_dir: the folder to look in, `SAVED_DIR` by default
    :return: existing paths, sorted
    """
    folder = pathlib.Path(saved_dir or SAVED_DIR)
    if experiment in EXPERIMENT_FILES:
        paths = [folder / name for name in EXPERIMENT_FILES[experiment]]
        return [str(path) for path in paths if path.exists()]
    if experiment in TEAM_PATTERNS:
        pattern = TEAM_PATTERNS[experiment]
        return sorted(str(path) for path in folder.glob(pattern))
    known = list(EXPERIMENT_FILES) + list(TEAM_PATTERNS)
    raise ValueError(f"Unknown experiment '{experiment}', expected {known}")


def load_experiments(
    *experiments: str, saved_dir: Optional[str] = None
) -> pd.DataFrame:
    """
    Return the answered rows of one or more experiments.

    E2, E3 and E4 compare against the E1 rows of the same documents, so load
    "E1" together with them.

    :param experiments: keys of `EXPERIMENT_FILES` or `TEAM_PATTERNS`
    :param saved_dir: the folder to look in, `SAVED_DIR` by default
    :return: rows as returned by `analysis_lib.load_results()`
    :raises FileNotFoundError: if none of the experiments has a file
    """
    paths = [p for e in experiments for p in saved_files(e, saved_dir)]
    if not paths:
        raise FileNotFoundError(f"No saved result files for {experiments}")
    return analib.load_results(*paths)


def list_saved(saved_dir: Optional[str] = None) -> pd.DataFrame:
    """
    Return one row per saved result file.

    The list price counts every answer in the file once, whenever it was paid
    for, so it is what the file's answers cost at list prices.

    :param saved_dir: the folder to look in, `SAVED_DIR` by default
    :return: experiment, file, answered rows, and list price in $
    """
    rows = []
    for experiment in list(EXPERIMENT_FILES) + list(TEAM_PATTERNS):
        for path in saved_files(experiment, saved_dir):
            df = pd.read_json(path, lines=True)
            df = df[df["status"] == "ok"]
            costs = [analib.row_cost(row) for _, row in df.iterrows()]
            known = [cost for cost in costs if cost is not None]
            rows.append(
                {
                    "experiment": experiment,
                    "file": os.path.basename(path),
                    "rows": len(df),
                    "list price ($)": round(sum(known), 2) if known else None,
                }
            )
    return pd.DataFrame(rows)


def figure_path(name: str) -> str:
    """
    Return the path for a notebook figure, creating its folder.

    :param name: the file name, e.g. "e1_recall_vs_length.png"
    :return: the path in `FIGURE_DIR`
    """
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    return str(FIGURE_DIR / name)


# #############################################################################
# Documents
# #############################################################################


def show_lines(
    text: str,
    center: int,
    *,
    before: int = 3,
    after: int = 3,
    marks: Sequence[int] = (),
) -> str:
    """
    Return the lines around `center` with their numbers.

    :param text: the document
    :param center: a 1-based line
    :param before: lines to show before `center`
    :param after: lines to show after `center`
    :param marks: lines to flag with ">>", e.g. the injected sites
    :return: one line per document line, "  <number>  <text>"
    """
    lines = text.split("\n")
    first = max(1, center - before)
    last = min(len(lines), center + after)
    marked = set(marks)
    out = []
    for number in range(first, last + 1):
        flag = ">>" if number in marked else "  "
        out.append(f"{flag} {number:6d}  {lines[number - 1]}")
    return "\n".join(out)


def sites_table(doc: injlib.Document) -> pd.DataFrame:
    """
    Return one row per injected site of a document.

    :param doc: a benchmark document
    :return: line, kind ("natural", "synthetic" or "added_param") and
        position (line / document lines)
    """
    return pd.DataFrame(
        [
            {
                "line": site.line,
                "kind": site.kind,
                "position": round(site.line / doc.n_lines, 3),
            }
            for site in doc.sites
        ],
        columns=["line", "kind", "position"],
    )


def demo_client() -> llmcli.LLMClient:
    """
    Return a client that answers only from the saved demo cache.

    It never calls an API: a request that is not in the cache raises.
    """
    return llmcli.LLMClient(cache_dir=str(DEMO_CACHE_DIR), offline=True)


# #############################################################################
# Analysis helpers
# #############################################################################


def recall_by_half(
    df: pd.DataFrame, by: Sequence[str] = ("task",)
) -> pd.DataFrame:
    """
    Return recall in the first and the second half of the documents.

    A site is in the first half when its line is at most half the document's
    lines.

    :param df: rows from `load_experiments()`
    :param by: columns to group by
    :return: one row per group with the sites, recall and misses per half
    """
    rows = []
    for key, group in df.groupby(list(by), sort=False):
        counts = {"first": [0, 0], "second": [0, 0]}
        for _, row in group.iterrows():
            middle = row["doc_lines"] / 2
            sites = [(line, True) for line in row["hit_lines"]]
            sites += [(line, False) for line in row["missed_lines"]]
            for line, hit in sites:
                half = "first" if line <= middle else "second"
                counts[half][0] += int(hit)
                counts[half][1] += 1
        out: Dict[str, object] = dict(zip(by, key))
        for half, (hits, total) in counts.items():
            out[f"sites, {half} half"] = total
            out[f"recall, {half} half"] = (
                round(hits / total, 3) if total else None
            )
            out[f"misses, {half} half"] = total - hits
        rows.append(out)
    return pd.DataFrame(rows)


def calibration_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return a first look at the self-reports of experiment B1, per cell.

    For each cell: how often the reported count equals the length of the
    model's own list, how often it says it checked every line, its recall
    when it says so, and the gap between its confidence / 100 and its recall.

    :param df: rows from `run_lib.py --self_report`
    :return: one row per (model, task, N, L)
    :raises ValueError: if no row has a self-report
    """
    if "self_report" not in df:
        raise ValueError("No self-report rows (run_lib.py --self_report)")
    # Rows merged from several files can hold True or 1.0 here.
    flags = pd.to_numeric(df["self_report"], errors="coerce").fillna(0) == 1
    if not flags.any():
        raise ValueError("No self-report rows (run_lib.py --self_report)")
    rows = []
    for (model, task, n, n_lines), cell in df[flags].groupby(
        ["model", "task", "n", "L"]
    ):
        counted = cell.dropna(subset=["sr_count", "n_listed"])
        said = cell.dropna(subset=["sr_checked_all"])
        said_all = said["sr_checked_all"].astype(bool)
        said_yes = said[said_all]
        sure = cell.dropna(subset=["sr_confidence"])
        gap = sure["sr_confidence"] / 100 - sure["recall"]
        rows.append(
            {
                "model": model,
                "task": task,
                "n": n,
                "L": n_lines,
                "docs": len(cell),
                "recall": round(cell["recall"].mean(), 3),
                "count = own list": _share(
                    counted["sr_count"] == counted["n_listed"]
                ),
                "says checked all": _share(said_all),
                "recall when it says so": _mean(said_yes["recall"], 3),
                "mean confidence": _mean(sure["sr_confidence"], 1),
                "confidence / 100 - recall": _mean(gap, 3),
            }
        )
    return pd.DataFrame(rows)


def _share(flags: pd.Series) -> Optional[float]:
    """
    Return the share of True values, or None for an empty series.
    """
    return round(float(flags.mean()), 3) if len(flags) else None


def _mean(values: pd.Series, digits: int) -> Optional[float]:
    """
    Return the rounded mean, or None for an empty series.
    """
    return round(float(values.mean()), digits) if len(values) else None


def validity_scores(
    rule: str, b2_dir: Optional[str] = None
) -> Optional[Tuple[pd.DataFrame, pd.DataFrame]]:
    """
    Return the B2 accuracy and agreement tables of one rule, if labeled.

    Reads `key_<rule>.csv` and every `labels_<rule>_<rater>.csv` in `b2_dir`.

    :param rule: "bare_except" or "docstring_params"
    :param b2_dir: the folder with the files, `SAVED_DIR / "b2"` by default
    :return: (accuracy per rater and kind, agreement per rater pair), or None
        when the key or the labels are not there yet
    """
    folder = pathlib.Path(b2_dir or SAVED_DIR / "b2")
    key_path = folder / f"key_{rule}.csv"
    prefix = f"labels_{rule}_"
    label_paths = sorted(folder.glob(f"{prefix}*.csv"))
    if not key_path.exists() or not label_paths:
        return None
    key = vallib.read_key(str(key_path))
    labels = {
        path.stem[len(prefix) :]: vallib.read_labels(str(path))
        for path in label_paths
    }
    accuracy, agreement = vallib.score_sheet(key, labels)
    return pd.DataFrame(accuracy), pd.DataFrame(agreement)
