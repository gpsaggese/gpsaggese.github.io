#!/usr/bin/env python
"""
Estimate how many equivalent tasks $10 buys for each model (#1254).

Use the free API of Artificial Analysis (AA), https://artificialanalysis.ai:

    tasks per budget       = budget / cost per task
    quality-adjusted tasks = tasks per budget * Intelligence Index / 100

The index is a weighted score, not the share of tasks answered correctly, so the
result is a proxy. AA's tasks are much larger than a Noesis task (`D19`): use the
result to compare models, not as a contract unit.

# Usage Example

- Download AA's model list (needs `AA_API_KEY`, no spend) and rank the models:
> aa_tasks_per_budget.py --fetch

- Rank the models in the latest snapshot with another minimum index:
> aa_tasks_per_budget.py --min_index 50

Snapshots go to `data/aa/`, which git ignores: AA's free tier is for internal use
only.

Import as:

import research.Noesis.scripts.aa_tasks_per_budget as rnsatpbu
"""

import argparse
import datetime
import glob
import itertools
import json
import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import httpx

import helpers.hdbg as hdbg
import helpers.hio as hio
import helpers.hparser as hparser
import helpers.hprint as hprint
import research.Noesis.common.noesis_settings as rnonoset

_LOG = logging.getLogger(__name__)

_URL = "https://artificialanalysis.ai/api/v2/language/models/free"
_MAX_PAGES = 20
# A full Noesis task (`D19`), used to rank the models by token price alone.
_INPUT_TOKENS = 1000
_OUTPUT_TOKENS = 256
SNAPSHOT_DIR = os.path.join(rnonoset.NOESIS_DIR, "data", "aa")


# #############################################################################
# Snapshots
# #############################################################################


def load_api_key() -> str:
    """
    Read `AA_API_KEY` from the environment or from `research/Noesis/.env`.
    """
    dotenv = rnonoset.read_dotenv(os.path.join(rnonoset.NOESIS_DIR, ".env"))
    key = os.environ.get("AA_API_KEY") or dotenv.get("AA_API_KEY", "")
    hdbg.dassert_ne(key, "", "Set AA_API_KEY")
    return key


def fetch_snapshot(client: httpx.Client, key: str) -> Dict[str, Any]:
    """
    Download every page of AA's model list.

    :param client: HTTP client
    :param key: AA API key
    :return: the models with their source, time, and index version
    """
    models: List[Dict[str, Any]] = []
    versions = set()
    has_more = True
    page = 0
    while has_more:
        page += 1
        hdbg.dassert_lte(page, _MAX_PAGES, "Too many pages")
        response = client.get(
            _URL, params={"page": page}, headers={"x-api-key": key}
        )
        response.raise_for_status()
        body = response.json()
        models.extend(body["data"])
        versions.add(body["intelligence_index_version"])
        has_more = body["pagination"]["has_more"]
    # Scores from different index versions are not comparable.
    hdbg.dassert_eq(len(versions), 1, "Index version changed: '%s'", versions)
    now = datetime.datetime.now(datetime.timezone.utc)
    snapshot = {
        "source": "https://artificialanalysis.ai",
        "fetched_at": now.isoformat(timespec="seconds"),
        "intelligence_index_version": versions.pop(),
        "data": models,
    }
    return snapshot


def save_snapshot(snapshot: Dict[str, Any], dir_name: str) -> str:
    """
    Write the snapshot and keep the dir out of git.

    :return: path of the file
    """
    hio.create_dir(dir_name, incremental=True)
    hio.to_file(os.path.join(dir_name, ".gitignore"), "*\n")
    stamp = snapshot["fetched_at"][:19].replace(":", "").replace("-", "")
    path = os.path.join(dir_name, f"models_{stamp}.json")
    hio.to_file(path, json.dumps(snapshot, indent=1))
    return path


# #############################################################################
# Measure
# #############################################################################


def compute_row(
    model: Dict[str, Any], *, budget: float = 10.0
) -> Optional[Dict[str, Any]]:
    """
    Compute the measure for one model.

    :param model: one entry of AA's model list
    :param budget: dollars to spend
    :return: the measure, or `None` if AA lacks the data for the model
    """
    evaluations = model.get("evaluations") or {}
    index = evaluations.get("artificial_analysis_intelligence_index")
    index_cost = model.get("artificial_analysis_intelligence_index_cost") or {}
    cost = (index_cost.get("cost_per_task") or {}).get("total_cost")
    pricing = model.get("pricing") or {}
    price_in = pricing.get("price_1m_input_tokens")
    price_out = pricing.get("price_1m_output_tokens")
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
    snapshot: Dict[str, Any],
    *,
    budget: float = 10.0,
    min_index: float = 40.0,
    slugs: Optional[List[str]] = None,
) -> str:
    """
    Format the ranking as a Markdown table.

    :param snapshot: output of `fetch_snapshot()`
    :param slugs: models to rank; `None` means all
    """
    models = snapshot["data"]
    if slugs:
        by_slug = {model["slug"]: model for model in models}
        missing = [slug for slug in slugs if slug not in by_slug]
        hdbg.dassert_eq(missing, [], "Models not in the snapshot")
        models = [by_slug[slug] for slug in dict.fromkeys(slugs)]
    rows, no_data, too_low = compute_rows(
        models, budget=budget, min_index=min_index
    )
    by_price = sorted(rows, key=lambda row: row["token_cost"])
    price_rank = {row["slug"]: i for i, row in enumerate(by_price, 1)}
    version = snapshot["intelligence_index_version"]
    lines = [
        f"Source: Artificial Analysis ({snapshot['source']}), "
        f"{snapshot['fetched_at']}, Intelligence Index v{version}",
        f"Budget ${budget:g}, minimum index {min_index:g}",
        "",
        "| Rank | Model | Index | Cost per task | Tasks | Adjusted tasks "
        "| Rank by token price |",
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
        "--fetch", action="store_true", help="Download a new snapshot"
    )
    parser.add_argument("--dir", default=SNAPSHOT_DIR, help="Snapshot dir")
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
    if args.fetch:
        key = load_api_key()
        with httpx.Client(timeout=30) as client:
            path = save_snapshot(fetch_snapshot(client, key), args.dir)
    else:
        paths = sorted(glob.glob(os.path.join(args.dir, "models_*.json")))
        hdbg.dassert_lt(0, len(paths), "No snapshot: run with --fetch")
        path = paths[-1]
    _LOG.info("Snapshot '%s'", path)
    slugs = [s.strip() for s in args.models.split(",")] if args.models else None
    snapshot = json.loads(hio.from_file(path))
    report = format_report(
        snapshot, budget=args.budget, min_index=args.min_index, slugs=slugs
    )
    print(report)


if __name__ == "__main__":
    _main(_parse())
