"""
Run each notebook of the DuckDB project inside Docker.

Import as:

import class_project.data605.Fall2026.projects.UmdTask1001_DATA605_Fall2026_DuckDB_Rolling_Risk_of_500_Stocks.test.test_docker_all as cdfpdtda
"""

import logging

import pytest

import helpers.hdocker_tests as hdoctest

_LOG = logging.getLogger(__name__)


# #############################################################################
# Test_docker
# #############################################################################


class Test_docker(hdoctest.DockerTestCase):
    """
    Run all Docker tests for the DuckDB project.
    """

    _test_file = __file__

    @pytest.mark.slow
    def test1(self) -> None:
        """
        Test that `duckdb.API.ipynb` runs without error inside Docker.
        """
        # Prepare inputs.
        notebook_name = "duckdb.API.ipynb"
        # Run test.
        self.run_notebook(notebook_name, use_docker_cmd=True, generate_html=False)

    @pytest.mark.slow
    def test2(self) -> None:
        """
        Test that `duckdb.example.ipynb` runs without error inside Docker.
        """
        # Prepare inputs.
        notebook_name = "duckdb.example.ipynb"
        # Run test.
        self.run_notebook(notebook_name, use_docker_cmd=True, generate_html=False)

    @pytest.mark.slow
    def test3(self) -> None:
        """
        Test that the unit tests of `duckdb_utils.py` pass inside Docker.
        """
        self.run_unit_tests(["test_duckdb_utils.py"])
