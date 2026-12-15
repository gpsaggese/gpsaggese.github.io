"""Run project notebooks inside Docker via `docker_cmd.sh`."""

import unittest

try:
    import pytest
    import helpers.hdocker_tests as hdoctest
except ImportError:
    pytest = None  # type: ignore[assignment]
    hdoctest = None  # type: ignore[assignment]


if pytest is not None and hdoctest is not None:

    class Test_docker(hdoctest.DockerTestCase):
        _test_file = __file__

        @pytest.mark.slow
        def test1(self) -> None:
            self.run_notebook("forecast_skill.API.ipynb", use_docker_cmd=True, generate_html=False)

        @pytest.mark.slow
        def test2(self) -> None:
            self.run_notebook("forecast_skill.example.ipynb", use_docker_cmd=True, generate_html=False)

else:

    class Test_docker(unittest.TestCase):  # type: ignore[no-redef]
        @unittest.skip("Requires pytest and helpers.hdocker_tests on the Docker host")
        def test1(self) -> None:
            pass
