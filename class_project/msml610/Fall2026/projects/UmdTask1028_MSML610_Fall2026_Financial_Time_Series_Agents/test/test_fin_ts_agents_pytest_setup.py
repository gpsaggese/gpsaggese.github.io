"""
Check that the project tests run isolated from the course conftest files.

This is pilot `P10` of `docs/02-design.architecture.md`: the course file
`class_project/msml610/conftest.py` makes pytest skip every test below it, so the
collection of these tests already shows that it did not load.

Import as:

import test.test_fin_ts_agents_pytest_setup as ttfapyse
"""

import logging
import os
from typing import List

import pytest

_LOG = logging.getLogger(__name__)

_PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# #############################################################################
# Test_pytest_setup
# #############################################################################


class Test_pytest_setup:
    """
    Check the rootdir and the conftest files of the project test session.
    """

    def test1(self, pytestconfig: pytest.Config) -> None:
        """
        Check that the rootdir is the project dir, so `pytest.ini` of this dir is
        used.
        """
        # Prepare inputs.
        rootdir = os.path.realpath(str(pytestconfig.rootpath))
        # Prepare outputs.
        expected = os.path.realpath(_PROJECT_DIR)
        # Run test.
        inifile = os.path.realpath(str(pytestconfig.inipath))
        # Check outputs.
        assert rootdir == expected
        assert inifile == os.path.join(expected, "pytest.ini")

    def test2(self, pytestconfig: pytest.Config) -> None:
        """
        Check that no conftest file outside the project dir is loaded.
        """
        # Prepare inputs.
        project_dir = os.path.realpath(_PROJECT_DIR)
        plugins = pytestconfig.pluginmanager.get_plugins()
        # Prepare outputs.
        expected: List[str] = []
        # Run test.
        conftest_files = [
            os.path.realpath(plugin.__file__)
            for plugin in plugins
            if str(getattr(plugin, "__file__", "")).endswith("conftest.py")
        ]
        outside = [
            path
            for path in conftest_files
            if not path.startswith(project_dir + os.sep)
        ]
        _LOG.debug("conftest_files=%s", conftest_files)
        # Check outputs.
        assert outside == expected
