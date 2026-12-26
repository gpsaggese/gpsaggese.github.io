"""
Import as:

import test.test_docker_tailcofool as ttdotail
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
    Run the two notebooks of the project inside its Docker container.
    """

    _test_file = __file__

    @pytest.mark.slow
    def test1(self) -> None:
        """
        Test that `tailcofool.example.ipynb` runs without error inside Docker.
        """
        # Prepare inputs.
        notebook_name = "tailcofool.example.ipynb"
        # Run test.
        self.run_notebook(
            notebook_name, use_docker_cmd=True, generate_html=False
        )

    @pytest.mark.slow
    def test2(self) -> None:
        """
        Test that `tailcofool.API.ipynb` runs without error inside Docker.
        """
        # Prepare inputs.
        notebook_name = "tailcofool.API.ipynb"
        # Run test.
        self.run_notebook(
            notebook_name, use_docker_cmd=True, generate_html=False
        )
