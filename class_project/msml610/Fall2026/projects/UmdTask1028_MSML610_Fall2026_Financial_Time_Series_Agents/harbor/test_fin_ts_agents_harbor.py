"""
Test the Harbor wrapper `fin_ts_agents_harbor.sh` and the launcher
`pilot/run_harbor_local_probe.py` without running Harbor.

The wrapper runs a fake Harbor executable that prints its arguments and the
telemetry variable, or its whole environment.

Import as:

import test_fin_ts_agents_harbor as tfaharb
"""

import importlib.util
import json
import logging
import os
import pathlib
import re
import subprocess
import types
from typing import Dict, List, Tuple

import pytest

_LOG = logging.getLogger(__name__)

_HARBOR_DIR = os.path.dirname(os.path.abspath(__file__))
_WRAPPER = os.path.join(_HARBOR_DIR, "fin_ts_agents_harbor.sh")
_PROBE = os.path.join(_HARBOR_DIR, "pilot", "run_harbor_local_probe.py")


def _read_wrapper_list(name: str) -> List[str]:
    """
    Return a bash array of the wrapper, e.g., `REFUSED_COMMANDS`.
    """
    with open(_WRAPPER, encoding="utf-8") as file:
        text = file.read()
    match = re.search(rf"^{name}=\(([^)]*)\)$", text, re.MULTILINE)
    assert match, name
    values = match.group(1).split()
    return values


def _read_wrapper_lists() -> Tuple[List[str], List[str]]:
    """
    Return the arrays `REFUSED_COMMANDS` and `REFUSED_FLAGS` of the wrapper.
    """
    lists = (
        _read_wrapper_list("REFUSED_COMMANDS"),
        _read_wrapper_list("REFUSED_FLAGS"),
    )
    return lists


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


def _run_wrapper_env(
    tmp_path: pathlib.Path, env: Dict[str, str]
) -> Dict[str, str]:
    """
    Run the wrapper with a fake Harbor executable that prints its environment.

    :param env: the environment of the wrapper, besides the fake executable
    :return: the environment that the fake executable got
    """
    fake_bin = tmp_path / "harbor_env"
    fake_bin.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os\n"
        "print(json.dumps(dict(os.environ)))\n"
    )
    fake_bin.chmod(0o755)
    result = subprocess.run(
        ["bash", _WRAPPER, "run", "-n", "1"],
        check=True,
        capture_output=True,
        text=True,
        env={**env, "FIN_TS_AGENTS_HARBOR_BIN": str(fake_bin)},
    )
    harbor_env = json.loads(result.stdout)
    return harbor_env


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

    def test4(self, tmp_path: pathlib.Path) -> None:
        """
        Check that Harbor gets only the allowed variables of the host, with the
        telemetry off, and none of its tokens or endpoints.
        """
        # Prepare inputs.
        allowed = _read_wrapper_list("ALLOWED_VARS")
        secrets = {
            "ANTHROPIC_BASE_URL": "http://127.0.0.1:1",
            "ANTHROPIC_API_KEY": "secret",
            "CLAUDE_CODE_OAUTH_TOKEN": "secret",
            "OPENAI_API_KEY": "secret",
            "GITHUB_TOKEN": "secret",
            "AWS_SECRET_ACCESS_KEY": "secret",
            "HF_TOKEN": "secret",
            "PYTHONPATH": "/somewhere",
            "LD_PRELOAD": "/somewhere/lib.so",
            "HARBOR_TELEMETRY": "1",
        }
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(tmp_path),
            "DOCKER_HOST": "unix:///tmp/docker.sock",
            **secrets,
        }
        # Run test.
        harbor_env = _run_wrapper_env(tmp_path, env)
        # Check outputs.
        # macOS adds `__CF_USER_TEXT_ENCODING` to every process it starts; bash
        # sets `TERM` and Python `LC_CTYPE` on their own, both allowed.
        names = set(harbor_env) - {"__CF_USER_TEXT_ENCODING"}
        assert names <= set(allowed) | {"HARBOR_TELEMETRY"}
        assert {"PATH", "HOME", "DOCKER_HOST", "HARBOR_TELEMETRY"} <= names
        assert not set(secrets) - {"HARBOR_TELEMETRY"} & names
        assert harbor_env["HARBOR_TELEMETRY"] == "0"
        for name in ("PATH", "HOME", "DOCKER_HOST"):
            assert harbor_env[name] == env[name], name
        assert not set(secrets) - {"HARBOR_TELEMETRY"} & set(allowed)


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
