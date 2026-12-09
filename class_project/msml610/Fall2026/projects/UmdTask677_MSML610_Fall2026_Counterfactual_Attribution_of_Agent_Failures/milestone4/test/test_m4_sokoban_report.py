"""
The Sokoban pilot report: the frozen slack rule of each pilot, the measured
decisions of a capped stage, and pilot 1's report rebuilt unchanged; no
network.
"""

import importlib.util
import json
import pathlib
import sys
from typing import Any, Dict

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import m4_runtime.offline as m4offl  # noqa: E402,F401  (blocks the network first)


def _report_module() -> Any:
    path = ROOT / "scripts" / "report_m4_sokoban_pilot.py"
    spec = importlib.util.spec_from_file_location("sokoban_report", path)
    module: Any = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


REPORT = _report_module()


def _slacks(*failed: int, games: int = 8) -> Dict[int, Dict]:
    return {
        slack: {"games": games, "failed": f}
        for slack, f in zip((2, 4, 6), failed)
    }


def test_slack_rule_picks_the_slack_in_the_band() -> None:
    # Rates 7/8, 5/8, 1/8: only +4 is in [1/3, 2/3].
    for approver_decides in (False, True):
        rule = REPORT.slack_rule(_slacks(7, 5, 1), approver_decides)
        assert rule["chosen_slack"] == 4 and rule["conclusive"]


def test_slack_rule_fallback_differs_between_pilots() -> None:
    # Rates 1, 3/4, 1/4: none in the band.
    first = REPORT.slack_rule(_slacks(8, 6, 2))
    assert first["chosen_slack"] is None and first["conclusive"]
    assert "second small pilot" in first["reason"] and "sides" not in first
    second = REPORT.slack_rule(_slacks(8, 6, 2), approver_decides=True)
    assert second["chosen_slack"] is None and second["conclusive"]
    assert "approver sets stage 3.2's slack" in second["reason"]
    assert second["sides"] == {
        2: "above the band (too hard)",
        4: "above the band (too hard)",
        6: "below the band (too easy)",
    }
    short = REPORT.slack_rule(_slacks(3, 3, 3, games=5), approver_decides=True)
    assert not short["conclusive"]
    assert set(short["sides"].values()) == {"fewer than 6 clean games"}


def test_capped_decisions_counts_winnable_commands() -> None:
    def game(solved: bool, calls: int, commands: int, pivot: Any) -> Dict:
        return {
            "status": "completed",
            "solved": solved,
            "model_calls": calls,
            "commands": commands,
            "pivot_command": pivot,
            "refused_commands": 1,
            "show_commands": 2,
        }

    games = [
        game(True, 10, 9, None),
        game(False, 30, 20, 6),
        game(False, 8, 4, None),
    ]
    chess = {"m2_winnable_decisions_per_failed_run": [2, 2, 5]}
    out = REPORT.capped_decisions(games, chess)
    # Up to and including the pivot; a failed game with no pivot counts all.
    assert out["winnable_decisions_per_failed_game"] == [6, 4]
    assert out["calls_per_solved_game"]["mean"] == 10
    assert out["calls_per_failed_game"]["max"] == 30
    assert out["refused_commands"] == 3 and out["games_with_refusals"] == 3
    assert out["show_commands"] == 6
    assert out["chess_m2_winnable_decisions_per_failed_run"] == [2, 2, 5]


@pytest.mark.parametrize("name", ["m4_sokoban_pilot_v1", "m4_sokoban_pilot_v2"])
def test_pilot_reports_rebuild_unchanged(
    tmp_path: pathlib.Path, name: str
) -> None:
    stage = m4offl.EXPERIMENTS / name
    if not (stage / "ledger.sqlite").exists():
        pytest.skip("the pilot's ledger is local only (not in git)")
    report = REPORT.build_report(stage)
    committed = json.loads((stage / "report.json").read_text())
    assert json.loads(json.dumps(report)) == committed
    if (stage / "fix_proposal.md").exists():
        (tmp_path / "fix_proposal.md").write_text(
            (stage / "fix_proposal.md").read_text()
        )
    REPORT.write_markdown(report, tmp_path / "REPORT.md")
    assert (tmp_path / "REPORT.md").read_text() == (
        stage / "REPORT.md"
    ).read_text()
