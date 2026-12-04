"""
Run the notebooks of the Polars project inside Docker.

Import as:

import test.test_docker_polars as ttdopol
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
    Run the notebooks of the Polars project inside Docker.
    """

    _test_file = __file__

    @pytest.mark.slow
    def test1(self) -> None:
        """
        Test that `polars.API.ipynb` runs without error inside Docker.
        """
        # Prepare inputs.
        notebook_name = "polars.API.ipynb"
        # Run test.
        self.run_notebook(
            notebook_name, use_docker_cmd=True, generate_html=False
        )

    @pytest.mark.superslow
    def test2(self) -> None:
        """
        Test that `polars.example.ipynb` runs without error inside Docker.

        It downloads a month of trades on the first run.
        """
        # Prepare inputs.
        notebook_name = "polars.example.ipynb"
        # Run test.
        self.run_notebook(
            notebook_name, use_docker_cmd=True, generate_html=False
        )
