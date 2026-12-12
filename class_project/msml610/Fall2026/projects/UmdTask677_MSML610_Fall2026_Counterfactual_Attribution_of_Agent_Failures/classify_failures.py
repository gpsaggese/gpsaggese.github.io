#!/usr/bin/env python3
"""
Attribute every failed test to a reason: an absent artifact, or a real defect.

`run_all_tests.sh` calls this with the junit XML of each milestone's pytest
run. Each failure is matched on its own message, so one test's missing table
cannot be blamed for another test's failure.

Usage:
> classify_failures.py <have_root_tables> <have_m3_tables> <have_stores> <xml>...
  where the three flags are 1 or 0.

Exit status: 0 if every failure is explained by an absent artifact, else 1.
"""

import sys
import xml.etree.ElementTree as ET
from typing import Iterator, Tuple

# A failure message with one of these means the KRvK Syzygy tables are not
# where the module that raised it looks for them.
TABLE_SIGNATURES = ("KRvK tables missing",)
# ... and one of these means a checkpoint store or a paid-run input is absent.
STORE_SIGNATURES = (
    "unable to open database file",
    "inputs/m1_original",
    "blobs/context",
    "m1_runs",
    "/store/",
    "/runs/",
)
# These three fail only as a knock-on: their preflight builds its job list from
# the chess positions, which need the tables, so it yields zero jobs and the
# assertion on the count fails without naming the tables. They count as table
# failures only while the tables really are absent; if the tables are there and
# these still fail, that is a defect and is reported as unexplained.
TABLE_KNOCKONS = (
    "test_scaffold_pilot_preflight_and_dry_run",
    "test_ab_preflight_and_dry_run",
    "test_v2_preflight_and_dry_run",
)


def failures(path: str) -> Iterator[Tuple[str, str, str]]:
    """
    Yield one entry per failed or errored test in a junit XML file.

    :param path: the junit XML written by pytest
    :return: (classname, test name, failure message) per failure
    """
    try:
        root = ET.parse(path).getroot()
    except (ET.ParseError, FileNotFoundError, OSError):
        return
    suites = [root] if root.tag == "testsuite" else root.findall("testsuite")
    for suite in suites:
        for case in suite.findall("testcase"):
            for tag in ("failure", "error"):
                node = case.find(tag)
                if node is None:
                    continue
                message = (node.get("message") or "") + "\n" + (node.text or "")
                yield case.get("classname", ""), case.get("name", ""), message


def main() -> int:
    have_root_tables = sys.argv[1] == "1"
    have_m3_tables = sys.argv[2] == "1"
    have_stores = sys.argv[3] == "1"
    any_table_absent = not (have_root_tables and have_m3_tables)
    tables, stores, unexplained = 0, 0, []
    for path in sys.argv[4:]:
        for classname, name, message in failures(path):
            if any(s in message for s in TABLE_SIGNATURES):
                tables += 1
            elif any(s in message for s in STORE_SIGNATURES) and not have_stores:
                stores += 1
            elif name in TABLE_KNOCKONS and any_table_absent:
                tables += 1
            else:
                first = next(
                    (ln.strip() for ln in message.splitlines() if ln.strip()),
                    "no message",
                )
                unexplained.append(f"{classname}::{name} - {first[:100]}")
    total = tables + stores + len(unexplained)
    print(f"  Of the {total} failures:")
    print(f"    {'need the KRvK Syzygy tables':<44} {tables}")
    print(f"    {'need a checkpoint store from Drive':<44} {stores}")
    print(f"    {'unexplained':<44} {len(unexplained)}")
    if unexplained:
        print()
        print("  Unexplained failures:")
        for line in unexplained:
            print(f"    {line}")
    return 1 if unexplained else 0


if __name__ == "__main__":
    sys.exit(main())
