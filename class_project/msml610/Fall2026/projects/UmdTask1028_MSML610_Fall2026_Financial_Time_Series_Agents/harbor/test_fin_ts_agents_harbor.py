"""
Test the Harbor wrapper `fin_ts_agents_harbor.sh` and the launcher
`pilot/run_harbor_local_probe.py` without running Harbor.

The wrapper runs a fake Harbor executable that prints its arguments and the
telemetry variable.

Import as:

import test_fin_ts_agents_harbor as tfaharb
"""

import importlib.util
import logging
import os
import pathlib
import re
import subprocess
import types
from typing import List, Tuple

import pytest

_LOG = logging.getLogger(__name__)

_HARBOR_DIR = os.path.dirname(os.path.abspath(__file__))
_WRAPPER = os.path.join(_HARBOR_DIR, "fin_ts_agents_harbor.sh")
_PROBE = os.path.join(_HARBOR_DIR, "pilot", "run_harbor_local_probe.py")


def _read_wrapper_lists() -> Tuple[List[str], List[str]]:
    """
    Return the arrays `REFUSED_COMMANDS` and `REFUSED_FLAGS` of the wrapper.
    """
    with open(_WRAPPER, encoding="utf-8") as file:
        text = file.read()
    lists = []
    for name in ("REFUSED_COMMANDS", "REFUSED_FLAGS"):
        match = re.search(rf"^{name}=\(([^)]*)\)$", text, re.MULTILINE)
        assert match, name
        lists.append(match.group(1).split())
    return lists[0], lists[1]


def _load_probe() -> types.ModuleType:
    """
    Load the launcher, which imports Harbor only in `_main()`.
    """
    spec = importlib.util.spec_from_file_location(
        "run_harbor_local_probe", _PROBE
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run_wrapper(
    tmp_path: pathlib.Path, args: List[str]
) -> subprocess.CompletedProcess:
    """
    Run the wrapper with a fake Harbor executable.
    """
    fake_bin = tmp_path / "harbor"
    fake_bin.write_text(
        '#!/bin/bash\necho "HARBOR_TELEMETRY=$HARBOR_TELEMETRY args=$*"\n'
    )
    fake_bin.chmod(0o755)
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(tmp_path),
        "FIN_TS_AGENTS_HARBOR_BIN": str(fake_bin),
        "HARBOR_TELEMETRY": "1",
    }
    result = subprocess.run(
        ["bash", _WRAPPER, *args],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    return result


# #############################################################################
# Test_wrapper
# #############################################################################


class Test_wrapper:
    """
    Check what the wrapper runs and what it refuses.
    """

    def test1(self, tmp_path: pathlib.Path) -> None:
        """
        Check that an allowed command runs with the telemetry off.
        """
        # Run test.
        result = _run_wrapper(tmp_path, ["run", "-p", "tasks", "-n", "1"])
        # Check outputs.
        assert result.returncode == 0, result.stderr
        assert result.stdout == "HARBOR_TELEMETRY=0 args=run -p tasks -n 1\n"

    def test2(self, tmp_path: pathlib.Path) -> None:
        """
        Check that each hosted command is refused, first or later in the
        arguments, and each hosted flag, alone or with a value.
        """
        commands, flags = _read_wrapper_lists()
        cases = []
        for command in commands:
            cases += [[command], ["jobs", command], ["run", "-p", "x", command]]
        for flag in flags:
            cases += [["run", flag], ["run", f"{flag}=x"]]
        for args in cases:
            # Run test.
            result = _run_wrapper(tmp_path, args)
            # Check outputs.
            assert result.returncode == 2, args
            assert result.stdout == "", args
            assert "Refusing" in result.stderr, args

    def test3(self, tmp_path: pathlib.Path) -> None:
        """
        Check that a word that only contains a refused word is allowed.
        """
        result = _run_wrapper(
            tmp_path, ["run", "--job-name", "sync_check", "-p", "tasks/upload"]
        )
        assert result.returncode == 0, result.stderr


# #############################################################################
# Test_probe
# #############################################################################


class Test_probe:
    """
    Check that the launcher refuses the same words as the wrapper.
    """

    def test1(self) -> None:
        """
        Check that both lists are the same.
        """
        probe = _load_probe()
        commands, flags = _read_wrapper_lists()
        assert list(probe.REFUSED_COMMANDS) == commands
        assert list(probe.REFUSED_FLAGS) == flags
        assert os.environ.get("HARBOR_TELEMETRY") == "0"

    def test2(self) -> None:
        """
        Check `check_args()`.
        """
        probe = _load_probe()
        probe.check_args(["run", "-p", "tasks/upload", "--job-name", "x"])
        for args in (["jobs", "upload"], ["run", "--public"], ["--share=1"]):
            with pytest.raises(ValueError, match="Refusing"):
                probe.check_args(args)
