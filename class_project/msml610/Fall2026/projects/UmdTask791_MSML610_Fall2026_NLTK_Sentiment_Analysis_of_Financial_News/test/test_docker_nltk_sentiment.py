"""
Run the notebooks of the project inside the Docker container.

Import as:

import test_docker_nltk_sentiment as tdonlsen
"""

import logging

import pytest

import helpers.hdocker_tests as hdoctest

_LOG = logging.getLogger(__name__)

# Common prefix of the notebook names.
_PROJECT_NAME = (
    "UmdTask791_MSML610_Fall2026_NLTK_Sentiment_Analysis_of_Financial_News"
)


# #############################################################################
# Test_docker
# #############################################################################


class Test_docker(hdoctest.DockerTestCase):
    """
    Test that the project notebooks run inside Docker.
    """

    _test_file = __file__

    @pytest.mark.slow
    def test1(self) -> None:
        """
        Test that the example notebook runs without error inside Docker.
        """
        # Prepare inputs.
        notebook_name = f"{_PROJECT_NAME}.example.ipynb"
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
        notebook_name = f"{_PROJECT_NAME}.API.ipynb"
        # Run test.
        self.run_notebook(
            notebook_name, use_docker_cmd=True, generate_html=False
        )
