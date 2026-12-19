"""
Import as:

import class_project.msml610.Fall2026.projects.UmdTask1028_MSML610_Fall2026_Financial_Time_Series_Agents.test.test_docker_template as tcmfptdt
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
    Run all Docker tests for this project.
    """

    _test_file = __file__

    @pytest.mark.slow
    def test1(self) -> None:
        """
        Test that `fin_ts_agents.example.ipynb` runs without error inside Docker.
        """
        # Prepare inputs.
        notebook_name = "fin_ts_agents.example.ipynb"
        # Run test.
        self.run_notebook(
            notebook_name, use_docker_cmd=True, generate_html=False
        )

    @pytest.mark.slow
    def test2(self) -> None:
        """
        Test that `fin_ts_agents.API.ipynb` runs without error inside Docker.
        """
        # Prepare inputs.
        notebook_name = "fin_ts_agents.API.ipynb"
        # Run test.
        self.run_notebook(
            notebook_name, use_docker_cmd=True, generate_html=False
        )
