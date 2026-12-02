"""
Run each notebook of the project inside Docker using `docker_cmd.sh`.

Import as:

import test.test_docker_all as ttedoall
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
    Run all Docker tests for the thoroughness benchmark project.
    """

    _test_file = __file__

    @pytest.mark.slow
    def test1(self) -> None:
        """
        Test that `thoroughness.example.ipynb` runs without error inside Docker.
        """
        # Prepare inputs.
        notebook_name = "thoroughness.example.ipynb"
        # Run test.
        self.run_notebook(
            notebook_name, use_docker_cmd=True, generate_html=False
        )

    @pytest.mark.slow
    def test2(self) -> None:
        """
        Test that `thoroughness.API.ipynb` runs without error inside Docker.
        """
        # Prepare inputs.
        notebook_name = "thoroughness.API.ipynb"
        # Run test.
        self.run_notebook(
            notebook_name, use_docker_cmd=True, generate_html=False
        )
