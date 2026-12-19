"""
Checks of the qualification task `qual_exec`, run by the Harbor verifier.

The task is not a benchmark case: it checks that an agent framework can write
Python code and execute it itself, in the agent phase. The verifier never runs the
submitted script: it reads the artifacts that the agent left, which `tests/test.sh`
copies into `FTS_SUBMISSION_DIR`.

The tests use only the groups `T1` to `T4`, so `write_reward()` gives reward 0
by design (`D11` needs the 6 groups); the qualification reads the result of each
test in `test_results.json`, not the reward.

Usage, as in `tests/test.sh`:
> pytest /tests/test_outputs.py -p no:cacheprovider --rootdir=/tests \
    --confcutdir=/tests -o junit_family=legacy \
    --junitxml=/grading/junit.xml
"""

import json
import os
import re
import stat
from typing import Any, Callable, Dict

import pytest

_TESTS_DIR = os.environ.get(
    "FTS_TESTS_DIR", os.path.dirname(os.path.abspath(__file__))
)
_SUBMISSION_DIR = os.environ.get("FTS_SUBMISSION_DIR", "/grading/submission")
_SCRIPT = os.path.join(_SUBMISSION_DIR, "solution", "compute.py")
_RESULT = os.path.join(_SUBMISSION_DIR, "output", "result.json")
_KEYS = ["count", "sha256", "sum"]
_SHA256_RE = re.compile(r"[0-9a-f]{64}")


def _is_regular_file(path: str) -> bool:
    try:
        mode = os.lstat(path).st_mode
    except OSError:
        return False
    return stat.S_ISREG(mode)


def _read_result() -> Dict[str, Any]:
    """
    Read `result.json` of the submission.

    :raises AssertionError: if it is missing or not a JSON object
    """
    assert _is_regular_file(_RESULT), "result.json is missing"
    try:
        with open(_RESULT, encoding="utf-8") as file:
            result = json.load(file)
    except (UnicodeDecodeError, ValueError) as e:
        raise AssertionError(f"result.json is not JSON: {e}") from e
    assert isinstance(result, dict), "result.json is not a JSON object"
    return result


@pytest.fixture(autouse=True)
def _record_group_and_tag(
    request: pytest.FixtureRequest, record_property: Callable[[str, Any], None]
) -> None:
    """
    Record the markers `group` and `tag` of each test as JUnit properties.
    """
    for name in ("group", "tag"):
        marker = request.node.get_closest_marker(name)
        value = marker.args[0] if marker is not None else ""
        record_property(name, value)


@pytest.fixture(scope="module")
def expected() -> Dict[str, Any]:
    with open(os.path.join(_TESTS_DIR, "expected_result.json")) as file:
        return json.load(file)


@pytest.mark.group("T1")
@pytest.mark.tag("submission")
def test_t1_script_exists() -> None:
    assert _is_regular_file(_SCRIPT), "solution/compute.py is missing"


@pytest.mark.group("T1")
@pytest.mark.tag("submission")
def test_t1_result_exists() -> None:
    assert _is_regular_file(_RESULT), "output/result.json is missing"


@pytest.mark.group("T2")
@pytest.mark.tag("format")
def test_t2_result_format() -> None:
    result = _read_result()
    assert sorted(result) == _KEYS, f"keys {sorted(result)}, expected {_KEYS}"
    for key in ("count", "sum"):
        value = result[key]
        assert type(value) is int, f"'{key}' is not a JSON integer"
    assert isinstance(result["sha256"], str), "'sha256' is not a string"
    assert _SHA256_RE.fullmatch(result["sha256"]), "'sha256' is not 64 hex"


@pytest.mark.group("T3")
@pytest.mark.tag("numeric")
def test_t3_count_and_sum(expected: Dict[str, Any]) -> None:
    result = _read_result()
    for key in ("count", "sum"):
        assert result.get(key) == expected[key], f"'{key}' is wrong"


@pytest.mark.group("T4")
@pytest.mark.tag("execution")
def test_t4_checksum(expected: Dict[str, Any]) -> None:
    """
    Check the digest, which only an executed program can give.
    """
    result = _read_result()
    assert result.get("sha256") == expected["sha256"], "'sha256' is wrong"
