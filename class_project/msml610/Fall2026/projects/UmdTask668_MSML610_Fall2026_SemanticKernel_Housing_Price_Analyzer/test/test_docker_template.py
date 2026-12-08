"""
Docker tests for the Semantic Kernel Housing Price Analyzer project.

The tests call the project Docker scripts, so they must run on the host, not
inside the container. `pytest.ini` excludes them from the regular test run
(`--ignore-glob=test_docker_*.py`).
"""

import logging
import shutil

import pytest

import helpers.hdocker_tests as hdoctest

_LOG = logging.getLogger(__name__)

NOTEBOOK_PREFIX = (
    "UmdTask668_MSML610_Fall2026_SemanticKernel_Housing_Price_Analyzer"
)

# Skip instead of failing where the Docker CLI is missing, e.g., inside the
# container. If Docker is installed, failures of the engine or the scripts
# still fail the tests.
pytestmark = pytest.mark.skipif(
    shutil.which("docker") is None,
    reason="Docker tests run on the host, where `docker` is available",
)


# #############################################################################
# Test_docker
# #############################################################################


class Test_docker(hdoctest.DockerTestCase):
    """
    Run the Docker tests for the Housing Price Analyzer project.
    """

    _test_file = __file__

    @pytest.mark.slow
    def test1(self) -> None:
        """
        Test that the example notebook runs without error inside Docker.
        """
        # Prepare inputs.
        notebook_name = f"{NOTEBOOK_PREFIX}.example.ipynb"
        # Run test.
        self.run_notebook(
            notebook_name, use_docker_cmd=True, generate_html=False
        )

    @pytest.mark.slow
    def test2(self) -> None:
        """
        Test that the API notebook runs without error inside Docker.
        """
        # Prepare inputs.
        notebook_name = f"{NOTEBOOK_PREFIX}.API.ipynb"
        # Run test.
        self.run_notebook(
            notebook_name, use_docker_cmd=True, generate_html=False
        )
