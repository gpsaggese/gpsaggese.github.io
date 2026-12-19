"""
Import as:

import class_project.data605.Fall2026.projects.UmdTask959_DATA605_Fall2026_NetworkX_Link_Prediction_in_a_Stock_Correlation_Network.test.test_docker_all as ttdoal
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
    Run all Docker tests for the NetworkX project.
    """

    _test_file = __file__

    @pytest.mark.slow
    def test1(self) -> None:
        """
        Test that `networkx.example.ipynb` runs without error inside Docker.
        """
        # Prepare inputs.
        notebook_name = "networkx.example.ipynb"
        # Run test.
        self.run_notebook(
            notebook_name, use_docker_cmd=True, generate_html=False
        )

    @pytest.mark.slow
    def test2(self) -> None:
        """
        Test that `networkx.API.ipynb` runs without error inside Docker.
        """
        # Prepare inputs.
        notebook_name = "networkx.API.ipynb"
        # Run test.
        self.run_notebook(
            notebook_name, use_docker_cmd=True, generate_html=False
        )
