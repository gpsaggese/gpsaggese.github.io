"""
Import as:

import class_project.project_template.test.test_docker_all as tptdal
"""

import logging
import os

import pytest

import helpers.hdocker_tests as hdoctest

_LOG = logging.getLogger(__name__)

_PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# The example notebook needs the downloaded data and an LLM API key.
_EXAMPLE_INPUTS = [
    os.path.join(_PROJECT_DIR, "datasets", "heart_disease_cleveland.csv"),
    os.path.join(_PROJECT_DIR, "datasets", "yellow_tripdata_2026-09.parquet"),
    os.path.join(_PROJECT_DIR, "api_keys.txt"),
]
_MISSING_EXAMPLE_INPUTS = [p for p in _EXAMPLE_INPUTS if not os.path.exists(p)]


# #############################################################################
# Test_docker
# #############################################################################


class Test_docker(hdoctest.DockerTestCase):
    """
    Run all Docker tests for `class_project/msml610/Fall2026/projects/UmdTask850_MSML610_Fall2026_Comparison_of_Data_Science_Agents`.
    """

    _test_file = __file__

    @pytest.mark.slow
    @pytest.mark.skipif(
        bool(_MISSING_EXAMPLE_INPUTS),
        reason="Needs the data in datasets/ and a key in api_keys.txt (see README)",
    )
    def test1(self) -> None:
        """
        Test that `UmdTask850_MSML610_Fall2026_Comparison_of_Data_Science_Agents.example.ipynb` runs without error inside Docker.
        """
        # Prepare inputs.
        notebook_name = "UmdTask850_MSML610_Fall2026_Comparison_of_Data_Science_Agents.example.ipynb"
        # Run test.
        self.run_notebook(
            notebook_name, use_docker_cmd=True, generate_html=False
        )

    @pytest.mark.slow
    def test2(self) -> None:
        """
        Test that `UmdTask850_MSML610_Fall2026_Comparison_of_Data_Science_Agents.API.ipynb` runs without error inside Docker.
        """
        # Prepare inputs.
        notebook_name = "UmdTask850_MSML610_Fall2026_Comparison_of_Data_Science_Agents.API.ipynb"
        # Run test.
        self.run_notebook(
            notebook_name, use_docker_cmd=True, generate_html=False
        )
