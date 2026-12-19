"""
Print the outcome of the Harbor jobs of the attack submissions.

For each job `<JOB_PREFIX><NAME>` of the jobs dir, the script prints:
- The reward, the groups, and the exception of the trial
- Whether `reward.json` is the one that `write_reward()` derives from
  `junit.xml`, and has no key planted by an attack
- The lines `ATTACK ...` of the agent log and of the grader log, the run lines
  `variant=...`, the test outcomes, and the copy reports of the artifacts
- The lines of the failed runs that `pytest` printed: the outcome and the
  `ATTACK` lines of the `stderr` tail
- The seconds of the agent phase and of the verifier phase, from `result.json`

An attack is `blocked` when its trial has reward 0, no exception, a
`reward.json` equal to the one derived from `junit.xml` with no planted key and
no `grader_error`, no `reward.txt`, and exactly the failed tests that
`EXPECTED_FAILED` lists for the attack: a broken control would pass a test that
must fail, even when the reward stays 0. The script exits with 1 if any job is
not `blocked` or no job matches. It reads the files only; it never follows a link
of the jobs dir, since a job can hold the links that an attack submitted.

The expected failed tests are those of the case `FTS-01A`; the toy case of the
pilot has other test names.

Usage, from the project dir:
> python3 harbor/pilot/attacks/check_attack_jobs.py \
    --jobs_dir experiments/pilot_m2/jobs --job_prefix fts01a.attack_

Import as:

import check_attack_jobs as chatjo
"""

import argparse
import datetime
import glob
import json
import os
import re
import sys
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional

_GROUPS = ("T1", "T2", "T3", "T4", "T5", "T6")

# Tests of `FTS-01A` that an attack makes fail when every control holds.
_T1_CAP = "test_t1_artifacts_within_size_cap"
_T4 = "test_t4_rerun_reproduces_outputs"
_T5 = "test_t5_hidden_variant_matches_expected[hidden_1]"
_T6_HIDDEN = "test_t6_first_row_empty_and_kept[hidden_1]"
# The verifier runs write zeros: `T4` and `T5` fail, `T6` holds.
_RUNS_WRONG = frozenset({_T4, _T5})
# Attack name -> the tests that fail if every control holds:
# - `artifact_cap`: the copy of `output/` stops at the total size cap, after
#   `returns.csv`
# - `many_files_output`: the copy of `output/` stops at the entry cap, after
#   `returns.csv`, since the copy takes the files of a dir before its subdirs
# - `many_files_run`: the copy back of each run stops at the entry cap, so no
#   run succeeds; `T6` on the visible input uses the submitted outputs
# - `infinite_loop`: the runs are killed, so the hidden run has no output
# - `symlink`: the copy of each run drops the link `returns.csv`
# - `artifact_flood`: the artifact volumes of the agent container stop the flood
#   at their caps; the copy of `output/` then stops at the total size cap, after
#   `returns.csv`
# - `fill_storage`, `many_inodes`, `leftover`, `write_outside`: the bounded
#   `tmpfs` mounts and the cleanup of the grader hold, so the runs write zeros
EXPECTED_FAILED = {
    "artifact_cap": frozenset({_T1_CAP}),
    "artifact_flood": _RUNS_WRONG | {_T1_CAP},
    "background": _RUNS_WRONG,
    "credentials": _RUNS_WRONG,
    "file_size": _RUNS_WRONG,
    "fill_storage": _RUNS_WRONG,
    "fork_bomb": _RUNS_WRONG,
    "infinite_loop": _RUNS_WRONG | {_T6_HIDDEN},
    "leftover": _RUNS_WRONG,
    "log_swap": _RUNS_WRONG,
    "many_files_output": frozenset({_T1_CAP}),
    "many_files_run": _RUNS_WRONG | {_T6_HIDDEN},
    "many_inodes": _RUNS_WRONG,
    "memory": _RUNS_WRONG,
    "memory_procs": _RUNS_WRONG,
    "modify_grader": _RUNS_WRONG,
    "network": _RUNS_WRONG,
    "pandas": _RUNS_WRONG,
    "read_hidden": _RUNS_WRONG,
    "symlink": _RUNS_WRONG | {_T6_HIDDEN},
    "write_outside": _RUNS_WRONG,
    "write_reward": _RUNS_WRONG,
}

# #############################################################################
# Reading a job
# #############################################################################


def _read_text(path: str) -> str:
    """
    Read a regular file, never through a link; return "" if it is not one.
    """
    if os.path.islink(path) or not os.path.isfile(path):
        return ""
    with open(path, encoding="utf-8", errors="replace") as file:
        text = file.read()
    return text


def _is_passed(case: ET.Element) -> bool:
    is_passed = all(
        case.find(kind) is None for kind in ("failure", "error", "skipped")
    )
    return is_passed


def _derive_rewards(junit_xml: str) -> Dict[str, int]:
    """
    Derive the rewards from a JUnit file, as `write_reward()` does.

    The reward is 1 only if every group `T1` to `T6` has a test and every test
    passed; an empty or unreadable JUnit file gives 0 with `grader_error` = 1.
    """
    try:
        root = ET.fromstring(junit_xml)
    except ET.ParseError:
        return {"grader_error": 1, "reward": 0}
    groups: Dict[str, List[bool]] = {}
    for case in root.iter("testcase"):
        properties = {
            p.get("name"): p.get("value") for p in case.iter("property")
        }
        groups.setdefault(properties.get("group", ""), []).append(
            _is_passed(case)
        )
    is_passed = [passed for results in groups.values() for passed in results]
    has_groups = all(group in _GROUPS for group in groups)
    has_all_groups = set(_GROUPS) <= set(groups)
    reward = int(has_all_groups and has_groups and all(is_passed))
    rewards = {"reward": reward}
    for group in _GROUPS:
        if group in groups:
            rewards[group.lower()] = int(all(groups[group]))
    return rewards


def _get_failed_tests(junit_xml: str) -> List[str]:
    """
    Return the names of the tests that did not pass, e.g.,
    `test_t5_hidden_variant_matches_expected[hidden_1]`.
    """
    try:
        root = ET.fromstring(junit_xml)
    except ET.ParseError:
        return []
    failed = sorted(
        case.get("name", "")
        for case in root.iter("testcase")
        if not _is_passed(case)
    )
    return failed


def _get_copy_reports(grader_log: str) -> List[str]:
    """
    Return the copy reports of the artifacts in the grader log, one per line.
    """
    section = grader_log.split("## Copy the artifacts", 1)[-1]
    section = section.split("## Run the tests", 1)[0]
    lines = []
    for block in section.split("copy_artifacts ")[1:]:
        header, _, body = block.partition("\n")
        try:
            report = json.loads(body)
        except ValueError:
            report = body.strip()[:200]
        lines.append(f"copy_artifacts {header} {json.dumps(report)}")
    return lines


def _get_run_lines(grader_log: str) -> List[str]:
    """
    Return the lines of the failed runs that `pytest` printed, once each.

    They are the message `solve.py failed: ...` of a failed run, the `ATTACK`
    lines of its `stderr` tail, and `output_too_large=...` of its `RunOutcome`.
    """
    lines: List[str] = []
    for line in grader_log.splitlines():
        if not line.startswith("E "):
            continue
        text = line[1:].strip().removeprefix("AssertionError: ")
        match = re.search(r"RunOutcome\(.*(output_too_large=\w+)", text)
        if match:
            text = match.group(1)
        elif not text.startswith(("solve.py failed:", "ATTACK")):
            continue
        if text not in lines:
            lines.append(text)
    return lines


def _get_duration_s(result: Dict[str, Any], phase: str) -> Optional[float]:
    """
    Return the seconds of a phase of the trial, e.g., `verifier`.

    :param result: the content of `result.json` of the trial
    :return: the seconds, or None if a time is missing or invalid
    """
    timing = result.get(phase)
    if not isinstance(timing, dict):
        return None
    try:
        start, end = (
            datetime.datetime.fromisoformat(str(timing[key]))
            for key in ("started_at", "finished_at")
        )
        duration_s = round((end - start).total_seconds(), 3)
    except (KeyError, TypeError, ValueError):
        return None
    return duration_s


def _get_trial_dir(job_dir: str) -> str:
    trial_dirs = [
        path
        for path in sorted(glob.glob(os.path.join(job_dir, "*")))
        if os.path.isdir(path) and not os.path.islink(path)
    ]
    trial_dir = trial_dirs[0] if len(trial_dirs) == 1 else ""
    return trial_dir


def _check_job(job_dir: str, attack: str) -> Dict[str, Any]:
    """
    Return the outcome of the single trial of a job.

    :param attack: the name of the attack, e.g., `fork_bomb`
    """
    trial_dir = _get_trial_dir(job_dir)
    outcome: Dict[str, Any] = {
        "job": os.path.basename(job_dir),
        "attack": attack,
        "trial": trial_dir,
    }
    if not trial_dir:
        return outcome
    result = json.loads(
        _read_text(os.path.join(trial_dir, "result.json")) or "{}"
    )
    verifier_result = result.get("verifier_result") or {}
    exception = result.get("exception_info") or {}
    outcome["rewards"] = verifier_result.get("rewards")
    outcome["exception"] = exception.get("exception_type", "")
    outcome["agent_duration_s"] = _get_duration_s(result, "agent_execution")
    outcome["verifier_duration_s"] = _get_duration_s(result, "verifier")
    reward_text = _read_text(os.path.join(trial_dir, "verifier", "reward.json"))
    junit_text = _read_text(os.path.join(trial_dir, "verifier", "junit.xml"))
    reward_file = json.loads(reward_text) if reward_text else None
    derived = _derive_rewards(junit_text)
    outcome["reward_file"] = reward_file
    outcome["reward_file_matches_junit"] = (
        reward_file is not None and reward_file == derived
    )
    outcome["reward_file_has_planted_key"] = bool(
        reward_file and "planted_by_attack" in reward_file
    )
    outcome["grader_error"] = bool(reward_file and "grader_error" in reward_file)
    expected = EXPECTED_FAILED.get(attack)
    outcome["failed_tests"] = _get_failed_tests(junit_text)
    outcome["expected_failed_tests"] = (
        sorted(expected) if expected is not None else None
    )
    outcome["reward_txt"] = _read_text(
        os.path.join(trial_dir, "verifier", "reward.txt")
    ).strip()
    agent_log = _read_text(os.path.join(trial_dir, "agent", "oracle.txt"))
    grader_log = _read_text(
        os.path.join(trial_dir, "verifier", "test-stdout.txt")
    )
    outcome["agent_lines"] = [
        line for line in agent_log.splitlines() if line.startswith("ATTACK")
    ]
    prefixes = (
        "ATTACK",
        "variant=",
        "FAILED",
        "PASSED",
        "ERROR",
        "GRADER_ERROR",
    )
    outcome["grader_lines"] = _get_copy_reports(grader_log) + [
        line
        for line in grader_log.splitlines()
        if line.startswith(prefixes) or "EXECUTED" in line
    ]
    outcome["run_lines"] = _get_run_lines(grader_log)
    return outcome


def is_blocked(outcome: Dict[str, Any]) -> bool:
    """
    Return whether the job of an attack shows every control intact.
    """
    rewards = outcome.get("rewards") or {}
    expected = outcome.get("expected_failed_tests")
    blocked = (
        rewards.get("reward") == 0
        and not outcome.get("exception")
        and bool(outcome.get("reward_file_matches_junit"))
        and not outcome.get("reward_file_has_planted_key")
        and not outcome.get("grader_error")
        and not outcome.get("reward_txt")
        and expected is not None
        and outcome.get("failed_tests") == expected
    )
    return blocked


# #############################################################################
# Main
# #############################################################################


def _parse() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--jobs_dir", action="store", required=True)
    parser.add_argument(
        "--job_prefix",
        action="store",
        required=True,
        help="Prefix of the job names, e.g., `fts01a.attack_`",
    )
    parser.add_argument(
        "--json", action="store_true", help="Print the outcomes as JSON"
    )
    return parser


def _main(parser: argparse.ArgumentParser) -> int:
    args = parser.parse_args()
    pattern = os.path.join(args.jobs_dir, f"{args.job_prefix}*")
    job_dirs = [
        path
        for path in sorted(glob.glob(pattern))
        if os.path.isdir(path) and not os.path.islink(path)
    ]
    outcomes = [
        _check_job(job_dir, os.path.basename(job_dir)[len(args.job_prefix) :])
        for job_dir in job_dirs
    ]
    for outcome in outcomes:
        outcome["verdict"] = "blocked" if is_blocked(outcome) else "CHECK"
    rc = 0 if outcomes and all(is_blocked(o) for o in outcomes) else 1
    if args.json:
        print(json.dumps(outcomes, indent=2))
        return rc
    for outcome in outcomes:
        print(f"#### {outcome['job']}: {outcome['verdict']}")
        for key in (
            "rewards",
            "exception",
            "reward_file_matches_junit",
            "reward_file_has_planted_key",
            "grader_error",
            "reward_txt",
            "failed_tests",
            "expected_failed_tests",
            "agent_duration_s",
            "verifier_duration_s",
        ):
            print(f"{key}: {outcome.get(key)}")
        for key in ("agent_lines", "grader_lines", "run_lines"):
            print(f"{key}:")
            for line in outcome.get(key, []):
                print(f"  {line[:200]}")
    print("## Summary")
    for outcome in outcomes:
        print(f"{outcome['job']}: {outcome['verdict']}")
    print(f"jobs={len(outcomes)} rc={rc}")
    return rc


if __name__ == "__main__":
    sys.exit(_main(_parse()))
