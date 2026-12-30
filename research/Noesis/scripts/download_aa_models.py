#!/usr/bin/env python
"""
Download the model list of Artificial Analysis (AA) into a CSV table (#1254).

Use the free API of https://artificialanalysis.ai. The table has one row per
model, with empty cells where AA has no data. `aa_tasks_per_budget.py` reads it.

# Usage Example

- Download the list (needs `AA_API_KEY`, no spend):
> download_aa_models.py

Tables go to `data/aa/`, which git ignores: AA's free tier is for internal use
only.

Import as:

import research.Noesis.scripts.download_aa_models as rnsdaamo
"""

import argparse
import csv
import datetime
import io
import logging
import os
from typing import Any, Dict, List

import httpx

import helpers.hdbg as hdbg
import helpers.hio as hio
import helpers.hparser as hparser
import helpers.hprint as hprint

import research.Noesis.common.noesis_settings as rnonoset

_LOG = logging.getLogger(__name__)

_URL = "https://artificialanalysis.ai/api/v2/language/models/free"
_SOURCE = "https://artificialanalysis.ai"
_MAX_PAGES = 20
AA_DIR = os.path.join(rnonoset.NOESIS_DIR, "data", "aa")
COLUMNS = [
    "slug",
    "intelligence_index",
    "cost_per_task",
    "price_1m_input_tokens",
    "price_1m_output_tokens",
    "intelligence_index_version",
    "fetched_at",
    "source",
]


# #############################################################################
# Download
# #############################################################################


def load_api_key() -> str:
    """
    Read `AA_API_KEY` from the environment or from `research/Noesis/.env`.
    """
    dotenv = rnonoset.read_dotenv(os.path.join(rnonoset.NOESIS_DIR, ".env"))
    key = os.environ.get("AA_API_KEY") or dotenv.get("AA_API_KEY", "")
    hdbg.dassert_ne(key, "", "Set AA_API_KEY")
    return key


def _to_row(model: Dict[str, Any]) -> Dict[str, Any]:
    """
    Keep the fields the measure needs from one entry of AA's model list.
    """
    evaluations = model.get("evaluations") or {}
    index_cost = model.get("artificial_analysis_intelligence_index_cost") or {}
    pricing = model.get("pricing") or {}
    row = {
        "slug": model["slug"],
        "intelligence_index": evaluations.get(
            "artificial_analysis_intelligence_index"
        ),
        "cost_per_task": (index_cost.get("cost_per_task") or {}).get(
            "total_cost"
        ),
        "price_1m_input_tokens": pricing.get("price_1m_input_tokens"),
        "price_1m_output_tokens": pricing.get("price_1m_output_tokens"),
    }
    return row


def fetch_models(client: httpx.Client, key: str) -> List[Dict[str, Any]]:
    """
    Download every page of AA's model list.

    :param client: HTTP client
    :param key: AA API key
    :return: one row per model, with the keys in `COLUMNS`
    """
    rows: List[Dict[str, Any]] = []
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
        rows.extend(_to_row(model) for model in body["data"])
        versions.add(body["intelligence_index_version"])
        has_more = body["pagination"]["has_more"]
    # Scores from different index versions are not comparable.
    hdbg.dassert_eq(len(versions), 1, "Index version changed: '%s'", versions)
    now = datetime.datetime.now(datetime.UTC)
    provenance = {
        "intelligence_index_version": versions.pop(),
        "fetched_at": now.isoformat(timespec="seconds"),
        "source": _SOURCE,
    }
    rows = [{**row, **provenance} for row in rows]
    return rows


def save_models(rows: List[Dict[str, Any]], dir_name: str) -> str:
    """
    Write the table as a dated CSV and keep the dir out of git.

    :return: path of the file
    """
    hdbg.dassert_lt(0, len(rows), "No models to save")
    hio.create_dir(dir_name, incremental=True)
    hio.to_file(os.path.join(dir_name, ".gitignore"), "*\n")
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    stamp = rows[0]["fetched_at"][:19].replace(":", "").replace("-", "")
    path = os.path.join(dir_name, f"models_{stamp}.csv")
    hio.to_file(path, buffer.getvalue())
    return path


# #############################################################################
# Script
# #############################################################################


def _parse() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=hparser.CustomHelpFormatter
    )
    parser.add_argument("--dir", default=AA_DIR, help="Output dir")
    hparser.add_verbosity_arg(parser)
    return parser


def _main(parser: argparse.ArgumentParser) -> None:
    args = parser.parse_args()
    hdbg.init_logger(verbosity=args.log_level, use_exec_path=True)
    _LOG.debug(hprint.to_str("args"))
    key = load_api_key()
    with httpx.Client(timeout=30) as client:
        rows = fetch_models(client, key)
    path = save_models(rows, args.dir)
    _LOG.info("Saved %s models to '%s'", len(rows), path)


if __name__ == "__main__":
    _main(_parse())
