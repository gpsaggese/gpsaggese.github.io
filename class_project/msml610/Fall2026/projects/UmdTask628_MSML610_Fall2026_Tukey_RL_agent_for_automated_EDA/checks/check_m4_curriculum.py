#!/usr/bin/env python
"""
Recompute the Milestone 4 curriculum and transfer numbers from the report.

The script reads one file, `results/m4/confirmatory_report.json`, the report
on the 22 sealed suites (`T_m4_*`, 200 graphs each) that were evaluated once,
in October. It loads no set and trains or evaluates nothing. It prints:
- for each of the 19 suites with a score: the curriculum arm's mean score
  minus the no-curriculum arm's, its 95% interval, the arm the interval
  favours (above 0: curriculum; below 0: no curriculum; containing 0:
  neither) and the two arms' mean scores
- how many suites fall in each of the three groups
- for each suite the curriculum is ahead on: whether every curriculum seed
  scores above every no-curriculum seed (`per_seed`)
- on how many of the 19 suites each policy arm scores above the scripted rule
  (`proto_scripted`) and above GES
- the transfer of the Milestone 3 policy (`m3`) to five suites: its mean score
  on the suite minus its mean on `main`
- last, how many of the values recomputed from the same file on Nov 21, 2026
  (`_EXPECTED`) it does not reproduce at three decimals; the exit code is 1
  when that number is not 0

# Usage Example
- From the project folder, in the container:
> ./docker_cmd.sh "cd /git_root/$(git rev-parse --show-prefix) && \
    python checks/check_m4_curriculum.py"
"""

import json
import os
import sys
from typing import Any, Dict, List

# The stored report, found from this file's place in the project folder.
_PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_REPORT_PATH = os.path.join(
    _PROJECT_DIR, "results", "m4", "confirmatory_report.json"
)
# The three policy arms, and the two methods they are compared with.
_ARMS = ("m3", "curriculum", "no_curriculum")
_RULE = "proto_scripted"
_GES = "ges"
# The suites whose transfer is printed for the Milestone 3 policy.
_TRANSFER_SUITES = ("size_10", "size_12", "size_15", "nonlinear", "star_8")
# A value counts as reproduced when it rounds to the expected one at three
# decimals: half a unit of the last digit, plus room for float error.
_TOL = 0.0005 + 1e-9
# The values recomputed from the same file on Nov 21, 2026 (34 in all).
_EXPECTED: Dict[str, Any] = {
    "suites where the curriculum is ahead": 9,
    "suites where neither arm is ahead": 8,
    "suites where no curriculum is ahead": 2,
    "main: difference": 0.024,
    "main: interval low": 0.015,
    "main: interval high": 0.032,
    "chain_8: difference": 0.065,
    "chain_8: interval low": 0.054,
    "chain_8: interval high": 0.077,
    "conf_observed: difference": -0.163,
    "conf_observed: interval low": -0.191,
    "conf_observed: interval high": -0.135,
    "nonlinear: difference": -0.011,
    "nonlinear: interval low": -0.021,
    "nonlinear: interval high": -0.001,
    "main: curriculum seed 1": -0.265,
    "main: curriculum seed 2": -0.262,
    "main: curriculum seed 3": -0.259,
    "main: no-curriculum seed 1": -0.287,
    "main: no-curriculum seed 2": -0.279,
    "main: no-curriculum seed 3": -0.292,
    "ahead suites where every curriculum seed is above": 8,
    "ahead suites where that fails": "size_12",
    "m3: suites above the rule": 17,
    "curriculum: suites above the rule": 17,
    "no_curriculum: suites above the rule": 18,
    "m3: suites above GES": 3,
    "curriculum: suites above GES": 4,
    "no_curriculum: suites above GES": 3,
    "m3 transfer: size_10": -0.019,
    "m3 transfer: size_12": 0.001,
    "m3 transfer: size_15": -0.026,
    "m3 transfer: nonlinear": -0.123,
    "m3 transfer: star_8": 0.267,
}


def _mean(report: Dict[str, Any], suite: str, agent: str) -> float:
    """
    Return an agent's mean score on a suite (the mean over its seeds).

    :param report: the stored report
    :param suite: suite name, e.g. "main"
    :param agent: arm or method name, e.g. "curriculum"
    :return: mean score
    """
    mean: float = report["tables"][suite][agent]["score"]["mean"]
    return mean


def _seeds(report: Dict[str, Any], suite: str, agent: str) -> List[float]:
    """
    Return an arm's mean score on a suite for each trained seed.

    :param report: the stored report
    :param suite: suite name
    :param agent: arm name
    :return: one mean score per seed, in the stored order
    """
    seeds: List[float] = report["tables"][suite][agent]["score"]["per_seed"]
    return seeds


def _verdict(ci: List[float]) -> str:
    """
    Return the arm favoured by an interval of curriculum minus no curriculum.

    :param ci: lower and upper end of the interval
    :return: "curriculum", "no curriculum" or "neither"
    """
    low, high = ci
    if low > 0:
        verdict = "curriculum"
    elif high < 0:
        verdict = "no curriculum"
    else:
        verdict = "neither"
    return verdict


def _curriculum_test(
    report: Dict[str, Any], suites: List[str], actual: Dict[str, Any]
) -> List[str]:
    """
    Print the curriculum test of every scored suite and the three counts.

    :param report: the stored report
    :param suites: the suites with a score, in the report's order
    :param actual: recomputed values, filled in place
    :return: the suites the curriculum is ahead on
    """
    print("\n1. Curriculum minus no curriculum, per suite with a score")
    print(
        f"   {'suite':<15}{'diff':>8}   {'95% interval':<20}{'favours':<15}"
        f"{'curr.':>8}{'no curr.':>10}"
    )
    groups: Dict[str, List[str]] = {
        "curriculum": [],
        "neither": [],
        "no curriculum": [],
    }
    for suite in suites:
        score = report["curriculum_vs_none"][suite]["score"]
        low, high = score["ci"]
        verdict = _verdict(score["ci"])
        groups[verdict].append(suite)
        interval = f"[{low:+.3f}, {high:+.3f}]"
        print(
            f"   {suite:<15}{score['mean']:>+8.3f}   {interval:<20}"
            f"{verdict:<15}{_mean(report, suite, 'curriculum'):>8.3f}"
            f"{_mean(report, suite, 'no_curriculum'):>10.3f}"
        )
        actual[f"{suite}: difference"] = score["mean"]
        actual[f"{suite}: interval low"] = low
        actual[f"{suite}: interval high"] = high
    print(
        f"\n2. Counts: curriculum ahead on {len(groups['curriculum'])},"
        f" neither on {len(groups['neither'])},"
        f" no curriculum ahead on {len(groups['no curriculum'])}"
    )
    actual["suites where the curriculum is ahead"] = len(groups["curriculum"])
    actual["suites where neither arm is ahead"] = len(groups["neither"])
    actual["suites where no curriculum is ahead"] = len(groups["no curriculum"])
    return groups["curriculum"]


def _seed_separation(
    report: Dict[str, Any], ahead: List[str], actual: Dict[str, Any]
) -> None:
    """
    Print, per suite the curriculum is ahead on, whether its seeds separate.

    :param report: the stored report
    :param ahead: the suites the curriculum is ahead on
    :param actual: recomputed values, filled in place
    """
    print(
        "\n3. Curriculum ahead: is every curriculum seed above every"
        " no-curriculum seed?"
    )
    failed = []
    for suite in ahead:
        curr = _seeds(report, suite, "curriculum")
        none = _seeds(report, suite, "no_curriculum")
        separated = min(curr) > max(none)
        if not separated:
            failed.append(suite)
        curr_txt = " ".join(f"{x:.3f}" for x in curr)
        none_txt = " ".join(f"{x:.3f}" for x in none)
        print(
            f"   {suite:<15}curriculum {curr_txt}   no curriculum {none_txt}"
            f"   {'yes' if separated else 'no'}"
        )
    n_separated = len(ahead) - len(failed)
    print(
        f"   Every seed above on {n_separated} of {len(ahead)};"
        f" not on: {', '.join(failed) if failed else 'none'}"
    )
    actual["ahead suites where every curriculum seed is above"] = n_separated
    actual["ahead suites where that fails"] = ", ".join(failed)
    for k, value in enumerate(_seeds(report, "main", "curriculum"), start=1):
        actual[f"main: curriculum seed {k}"] = value
    for k, value in enumerate(_seeds(report, "main", "no_curriculum"), start=1):
        actual[f"main: no-curriculum seed {k}"] = value


def _above_methods(
    report: Dict[str, Any], suites: List[str], actual: Dict[str, Any]
) -> None:
    """
    Print on how many suites each arm's mean is above the rule's and GES's.

    :param report: the stored report
    :param suites: the suites with a score
    :param actual: recomputed values, filled in place
    """
    print(f"\n4. Suites (of {len(suites)}) where a policy arm scores above")
    print(f"   {'arm':<15}{'the rule':>9}{'GES':>6}")
    for arm in _ARMS:
        n_rule = sum(
            _mean(report, s, arm) > _mean(report, s, _RULE) for s in suites
        )
        n_ges = sum(
            _mean(report, s, arm) > _mean(report, s, _GES) for s in suites
        )
        print(f"   {arm:<15}{n_rule:>9}{n_ges:>6}")
        actual[f"{arm}: suites above the rule"] = n_rule
        actual[f"{arm}: suites above GES"] = n_ges


def _transfer(report: Dict[str, Any], actual: Dict[str, Any]) -> None:
    """
    Print the transfer of the Milestone 3 policy to the chosen suites.

    :param report: the stored report
    :param actual: recomputed values, filled in place
    """
    print("\n5. Transfer of the m3 arm (its mean on the suite minus on main)")
    for suite in _TRANSFER_SUITES:
        value = report["transfer"]["m3"][suite]
        print(f"   {suite:<15}{value:>+8.3f}")
        actual[f"m3 transfer: {suite}"] = value


def _compare(actual: Dict[str, Any]) -> List[str]:
    """
    Compare the recomputed values with `_EXPECTED`.

    :param actual: recomputed values, keyed like `_EXPECTED`
    :return: one line per value that is not reproduced
    """
    missed = []
    for key, expected in _EXPECTED.items():
        value = actual.get(key)
        if isinstance(expected, float):
            ok = value is not None and abs(value - expected) <= _TOL
        else:
            ok = value == expected
        if not ok:
            missed.append(f"   {key}: expected {expected}, got {value}")
    return missed


def _main() -> None:
    with open(_REPORT_PATH, encoding="utf-8") as file:
        report = json.load(file)
    # The hidden-confounder suites have no score (they are scored against a
    # PAG), so their curriculum test has no `score` entry.
    suites = [
        suite
        for suite, test in report["curriculum_vs_none"].items()
        if test.get("score")
    ]
    print(f"Report: {os.path.relpath(_REPORT_PATH, _PROJECT_DIR)} (read only)")
    print(
        f"Suites: {len(report['curriculum_vs_none'])}, with a score:"
        f" {len(suites)}"
    )
    actual: Dict[str, Any] = {}
    ahead = _curriculum_test(report, suites, actual)
    _seed_separation(report, ahead, actual)
    _above_methods(report, suites, actual)
    _transfer(report, actual)
    missed = _compare(actual)
    if missed:
        print("\nNot reproduced:")
        print("\n".join(missed))
    print(
        f"\nValues of the Nov 21 check not reproduced: {len(missed)} of"
        f" {len(_EXPECTED)}"
    )
    sys.exit(1 if missed else 0)


if __name__ == "__main__":
    _main()
