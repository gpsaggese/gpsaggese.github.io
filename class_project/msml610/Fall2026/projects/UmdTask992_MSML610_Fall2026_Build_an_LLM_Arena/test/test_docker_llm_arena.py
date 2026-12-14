"""
Import as:

import class_project.msml610.Fall2026.projects.UmdTask992_MSML610_Fall2026_Build_an_LLM_Arena.test.test_docker_llm_arena as tdllmar
"""

import logging

import pytest

import helpers.hdocker_tests as hdoctest

_LOG = logging.getLogger(__name__)

# The class image has no test runner, so each container installs this one.
_PYTEST_VERSION = "9.2.0"


# #############################################################################
# Test_docker
# #############################################################################


class Test_docker(hdoctest.DockerTestCase):
    """
    Run all Docker tests for the LLM Arena project.
    """

    _test_file = __file__

    @pytest.mark.slow
    def test1(self) -> None:
        """
        Test that `llm_arena.example.ipynb` runs without error inside Docker.
        """
        # Prepare inputs.
        notebook_name = "llm_arena.example.ipynb"
        # Run test.
        self.run_notebook(notebook_name, use_docker_cmd=True, generate_html=False)

    @pytest.mark.slow
    def test2(self) -> None:
        """
        Test that `llm_arena.API.ipynb` runs without error inside Docker.
        """
        # Prepare inputs.
        notebook_name = "llm_arena.API.ipynb"
        # Run test.
        self.run_notebook(notebook_name, use_docker_cmd=True, generate_html=False)

    @pytest.mark.slow
    def test3(self) -> None:
        """
        Test that `llm_arena.results.ipynb` runs without error inside Docker.
        """
        # Prepare inputs.
        notebook_name = "llm_arena.results.ipynb"
        # Run test.
        self.run_notebook(notebook_name, use_docker_cmd=True, generate_html=False)

    @pytest.mark.slow
    def test5(self) -> None:
        """
        Test that `llm_arena.phase_b_reproduce.ipynb` runs without error inside Docker.
        """
        # Prepare inputs.
        notebook_name = "llm_arena.phase_b_reproduce.ipynb"
        # Run test.
        self.run_notebook(notebook_name, use_docker_cmd=True, generate_html=False)

    @pytest.mark.slow
    def test6(self) -> None:
        """
        Test that `llm_arena.phase_b_results.ipynb` runs without error inside Docker.
        """
        # Prepare inputs.
        notebook_name = "llm_arena.phase_b_results.ipynb"
        # Run test.
        self.run_notebook(notebook_name, use_docker_cmd=True, generate_html=False)

    @pytest.mark.slow
    def test4(self) -> None:
        """
        Test that the unit tests pass inside Docker.

        The class image ships no `pytest`, so it is installed in the container
        before the tests run. This is the same command the README gives for
        running the unit tests by hand.
        """
        # Prepare inputs.
        docker_script_dir = self._get_docker_docker_script_dir()
        test_cmd = hdoctest.get_unit_tests_cmd(
            docker_script_dir, ["test_llm_arena_utils.py"]
        )
        shell_cmd = f"pip install --quiet --root-user-action=ignore pytest=={_PYTEST_VERSION} && {test_cmd}"
        # Run test.
        hdoctest.run_docker_cmd(docker_script_dir, shell_cmd=shell_cmd)
