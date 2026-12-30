#!/usr/bin/env python
"""
Estimate how many equivalent tasks $10 buys for each model (#1254).

Use the table that `download_aa_models.py` saves from Artificial Analysis (AA),
https://artificialanalysis.ai:

    tasks per budget       = budget / cost per task
    quality-adjusted tasks = tasks per budget * Intelligence Index / 100

The index is a weighted score, not the share of tasks answered correctly, so the
result is a proxy. AA's tasks are much larger than a Noesis task (`D19`): use the
result to compare models, not as a contract unit.

# Usage Example

- Rank the models in the latest table:
> aa_tasks_per_budget.py

- Rank the models in a given table with another minimum index:
> aa_tasks_per_budget.py --input models.csv --min_index 50

Import as:

import research.Noesis.scripts.aa_tasks_per_budget as rnsatpbu
"""

import argparse
import csv
import glob
import itertools
import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import helpers.hdbg as hdbg
import helpers.hparser as hparser
import helpers.hprint as hprint

import research.Noesis.scripts.download_aa_models as rnsdaamo

_LOG = logging.getLogger(__name__)

# A full Noesis task (`D19`), used to rank the models by token price alone.
_INPUT_TOKENS = 1000
_OUTPUT_TOKENS = 256
_NUMERIC_COLUMNS = [
    "intelligence_index",
    "cost_per_task",
    "price_1m_input_tokens",
    "price_1m_output_tokens",
]


# #############################################################################
# Input
# #############################################################################


def _to_float(value: str) -> Optional[float]:
    return float(value) if value else None


def load_models(path: str) -> List[Dict[str, Any]]:
    """
    Read a table written by `download_aa_models.py`.

    :param path: CSV file with one row per model
    :return: rows with numbers as floats and empty cells as `None`
    """
    with open(path, encoding="utf-8", newline="") as file:
        rows: List[Dict[str, Any]] = list(csv.DictReader(file))
    hdbg.dassert_lt(0, len(rows), "No models in '%s'", path)
    for row in rows:
        for name in _NUMERIC_COLUMNS:
            row[name] = _to_float(row[name])
    return rows


# #############################################################################
# Measure
# #############################################################################


def compute_row(
    model: Dict[str, Any], *, budget: float = 10.0
) -> Optional[Dict[str, Any]]:
    """
    Compute the measure for one model.

    :param model: one row of `load_models()`
    :param budget: dollars to spend
    :return: the measure, or `None` if AA lacks the data for the model
    """
    index = model["intelligence_index"]
    cost = model["cost_per_task"]
    price_in = model["price_1m_input_tokens"]
    price_out = model["price_1m_output_tokens"]
    # A zero cost is a free endpoint: tasks per dollar has no meaning.
    if index is None or not cost or price_in is None or price_out is None:
        return None
    n_tasks = budget / cost
    row = {
        "slug": model["slug"],
        "index": index,
        "cost_per_task": cost,
        "token_cost": (_INPUT_TOKENS * price_in + _OUTPUT_TOKENS * price_out)
        / 1e6,
        "tasks": n_tasks,
        "adjusted": n_tasks * index / 100,
    }
    return row


def compute_rows(
    models: List[Dict[str, Any]],
    *,
    budget: float = 10.0,
    min_index: float = 40.0,
) -> Tuple[List[Dict[str, Any]], List[str], List[str]]:
    """
    Rank the models by quality-adjusted tasks.

    :return: ranked rows, slugs without data, slugs below the minimum index
    """
    rows = []
    no_data = []
    too_low = []
    for model in models:
        row = compute_row(model, budget=budget)
        if row is None:
            no_data.append(model["slug"])
        elif row["index"] < min_index:
            too_low.append(model["slug"])
        else:
            rows.append(row)
    rows.sort(key=lambda row: -row["adjusted"])
    return rows, no_data, too_low


def count_disagreements(rows: List[Dict[str, Any]]) -> Tuple[int, int]:
    """
    Count the pairs of models where cheaper tokens buy fewer adjusted tasks.

    :return: disagreeing pairs and pairs compared, without the ties
    """
    n_disagree = 0
    n_pairs = 0
    for row1, row2 in itertools.combinations(rows, 2):
        token_diff = row1["token_cost"] - row2["token_cost"]
        task_diff = row1["adjusted"] - row2["adjusted"]
        if token_diff == 0 or task_diff == 0:
            continue
        n_pairs += 1
        # The better model should have the cheaper tokens, i.e., opposite signs.
        n_disagree += (token_diff > 0) == (task_diff > 0)
    return n_disagree, n_pairs


def format_report(
    models: List[Dict[str, Any]],
    *,
    budget: float = 10.0,
    min_index: float = 40.0,
    slugs: Optional[List[str]] = None,
) -> str:
    """
    Format the ranking as a Markdown table.

    :param models: output of `load_models()`
    :param slugs: models to rank; `None` means all
    """
    first = models[0]
    if slugs:
        by_slug = {model["slug"]: model for model in models}
        missing = [slug for slug in slugs if slug not in by_slug]
        hdbg.dassert_eq(missing, [], "Models not in the table")
        models = [by_slug[slug] for slug in dict.fromkeys(slugs)]
    rows, no_data, too_low = compute_rows(
        models, budget=budget, min_index=min_index
    )
    by_price = sorted(rows, key=lambda row: row["token_cost"])
    price_rank = {row["slug"]: i for i, row in enumerate(by_price, 1)}
    source = (
        f"Source: Artificial Analysis ({first['source']}), "
        f"{first['fetched_at']}, "
        f"Intelligence Index v{first['intelligence_index_version']}"
    )
    lines = [
        source,
        f"Budget ${budget:g}, minimum index {min_index:g}",
        "",
        (
            "| Rank | Model | Index | Cost per task | Tasks | Adjusted tasks "
            "| Rank by token price |"
        ),
        "|---|---|---|---|---|---|---|",
    ]
    for i, row in enumerate(rows, 1):
        lines.append(
            f"| {i} | {row['slug']} | {row['index']:.1f} "
            f"| ${row['cost_per_task']:.4f} | {row['tasks']:.2f} "
            f"| {row['adjusted']:.2f} | {price_rank[row['slug']]} |"
        )
    lines.append("")
    n_disagree, n_pairs = count_disagreements(rows)
    if n_pairs:
        lines.append(
            f"Cheaper tokens are the worse value in {n_disagree} of {n_pairs} "
            f"pairs ({n_disagree / n_pairs:.0%})"
        )
    lines.append(
        f"Ranked {len(rows)}, no data {len(no_data)}, "
        f"below minimum {len(too_low)}"
    )
    if slugs and no_data:
        lines.append(f"No data: {', '.join(no_data)}")
    return "\n".join(lines)


# #############################################################################
# Script
# #############################################################################


def _parse() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=hparser.CustomHelpFormatter
    )
    parser.add_argument(
        "--input", help="CSV table; default is the latest in `data/aa/`"
    )
    parser.add_argument(
        "--budget", type=float, default=10.0, help="Dollars to spend"
    )
    parser.add_argument(
        "--min_index", type=float, default=40.0, help="Minimum index to rank"
    )
    parser.add_argument("--models", help="Comma-separated AA slugs to rank")
    hparser.add_verbosity_arg(parser)
    return parser


def _main(parser: argparse.ArgumentParser) -> None:
    args = parser.parse_args()
    hdbg.init_logger(verbosity=args.log_level, use_exec_path=True)
    _LOG.debug(hprint.to_str("args"))
    hdbg.dassert_lt(0, args.budget, "Budget must be positive")
    path = args.input
    if not path:
        paths = sorted(glob.glob(os.path.join(rnsdaamo.AA_DIR, "models_*.csv")))
        hdbg.dassert_lt(0, len(paths), "No table: run download_aa_models.py")
        path = paths[-1]
    _LOG.info("Table '%s'", path)
    slugs = [s.strip() for s in args.models.split(",")] if args.models else None
    models = load_models(path)
    report = format_report(
        models, budget=args.budget, min_index=args.min_index, slugs=slugs
    )
    print(report)


if __name__ == "__main__":
    _main(_parse())
