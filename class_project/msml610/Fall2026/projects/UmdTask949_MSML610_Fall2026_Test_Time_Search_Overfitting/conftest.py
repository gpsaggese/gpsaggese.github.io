"""
Pytest configuration to run the tests of the project from its own dir.

The `pytest.ini` of the project makes this dir the root of the test session,
so the `conftest.py` at the root of the repo is not loaded. This file repeats
the one fixture of that file which `hunitest.TestCase` needs.
"""

from typing import Any

import pytest

import helpers.hunit_test as hunitest


@pytest.fixture(autouse=True)
def populate_capsys(capsys: Any) -> None:
    """
    Give `hunitest` the `capsys` fixture that it uses to print the test timing.

    :param capsys: fixture of `pytest` that captures the output
    """
    hunitest._GLOBAL_CAPSYS = capsys
