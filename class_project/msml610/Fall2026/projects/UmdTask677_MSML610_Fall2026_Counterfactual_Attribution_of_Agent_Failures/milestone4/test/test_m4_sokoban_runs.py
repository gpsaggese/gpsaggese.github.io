"""
Stage 3.2's manifest and stage 3.3's frozen selection rule; no network.
"""

import importlib.util
import json
import pathlib
import sys
from typing import Any, Dict, List, Optional

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import m4_runtime.offline as m4offl  # noqa: E402,F401  (blocks the network first)
import m4_runtime.generic as m4gene  # noqa: E402

import m4_runtime.policies_m4 as m4poli  # noqa: E402
import m4_runtime.stage as m4stag  # noqa: E402
import sokoban_lite.blame_selection as sokbls  # noqa: E402

PILOT2 = ROOT / "experiments" / "m4_sokoban_pilot_v2"


def _row(
    job_id: str,
    *,
    solved: bool = False,
    pivot: Optional[int] = 3,
    commands: int = 8,
    truncated: int = 0,
    status: str = "completed",
    started: bool = True,
) -> Dict:
    return {
        "job_id": job_id,
        "branch_id": f"br-{job_id}",
        "status": status,
        "solved": solved,
        "truncated_replies": truncated,
        "started_winning": started,
        "pivot_command": pivot,
        "commands": commands,
    }


# #############################################################################
# Stage 3.3's selection rule
# #############################################################################


def test_rule_skips_ineligible_games_in_run_order() -> None:
    rows: List[Dict] = [
        _row("a", solved=True, pivot=None),
        _row("b", truncated=1),
        _row("c", pivot=1),
        _row("d", started=False, pivot=None),
        _row("e", status="error"),
        _row("f", pivot=2),
    ]
    out = sokbls.select(rows, ["a", "b", "c", "d", "e", "f", "g"])
    assert [g["job_id"] for g in out["selected"]] == ["f"]
    assert out["selected"][0]["decisions"] == [1, 2]
    reasons = {s["job_id"]: s["reason"] for s in out["skipped"]}
    assert reasons == {
        "b": "a truncated reply",
        "c": "fewer than 2 winnable decisions",
        "d": "not winnable at the start",
        "e": "not completed",
        "g": "not recorded",
    }
    assert not out["runs"]


def test_rule_takes_the_first_games_and_ends_at_the_pivot() -> None:
    rows = [_row(f"g{i}", pivot=2 + i, commands=20) for i in range(8)]
    # Rows arrive in completion order; the manifest's order decides.
    order = [f"g{i}" for i in range(8)]
    out = sokbls.select(list(reversed(rows)), order)
    assert out["eligible_games"] == 8 and out["runs"]
    assert [g["job_id"] for g in out["selected"]] == order[: sokbls.N_GAMES]
    by_id = {g["job_id"]: g["decisions"] for g in out["selected"]}
    assert by_id["g0"] == [1, 2]
    assert by_id["g3"] == [1, 2, 3, 4, 5]
    # Pivot 7: the last 5 winnable decisions, ending at the pivot.
    assert by_id["g5"] == [3, 4, 5, 6, 7]
    assert out["continuations"] == out["decisions"] * 2 * 10


def test_rule_on_the_second_pilot() -> None:
    results = json.loads((PILOT2 / "results_live.json").read_text())
    report = json.loads((PILOT2 / "report.json").read_text())
    manifest = json.loads((PILOT2 / "experiment_manifest.json").read_text())
    truncated = {g["job_id"]: g["truncated_replies"] for g in report["games"]}
    out = sokbls.select(
        sokbls.game_rows(results, truncated),
        [j["job_id"] for j in manifest["jobs"]],
    )
    assert out["eligible_games"] == 11 and len(out["selected"]) == 6
    assert out["decisions"] == 21 and out["continuations"] == 420
    for game in out["selected"]:
        assert game["decisions"][-1] == game["pivot_command"]


def test_rule_arms_match_the_runner() -> None:
    assert sokbls.ARMS == m4gene.ARMS


# #############################################################################
# Stage 3.2's manifest
# #############################################################################


def _builder() -> Any:
    path = ROOT / "scripts" / "build_m4_sokoban_runs_manifest.py"
    spec = importlib.util.spec_from_file_location("runs_builder", path)
    builder: Any = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    return builder


def _manifest() -> Dict:
    builder = _builder()
    tasks = json.loads((ROOT / builder.TASKS).read_text())
    config = m4gene.load_config(ROOT / builder.CONFIG)
    manifest = builder.build_manifest(tasks, config)
    return manifest


def test_runs_manifest_design() -> None:
    manifest = _manifest()
    jobs = manifest["jobs"]
    assert len(jobs) == 30 and len({j["job_id"] for j in jobs}) == 30
    used = set()
    for stage in ("m4_sokoban_pilot_v1", "m4_sokoban_pilot_v2"):
        doc = json.loads(
            (ROOT / "experiments" / stage / "tasks.json").read_text()
        )
        used |= {lev["level_id"] for lev in doc["levels"]}
    assert len(used) == 16
    for job in jobs:
        labels = job["labels"]
        assert labels["level_id"] not in used
        assert 30 <= labels["optimal_moves"] <= 40
        assert labels["slack_moves"] == 6
        assert labels["move_limit"] == labels["optimal_moves"] + 6
        assert labels["step_limit"] == labels["move_limit"] + 6
        assert job["family"] == "sokoban_cap5"
        assert job["policy"] == m4poli.H5_64K.key
    assert manifest["tasks"]["seed"] == 33
    files = manifest["files"]
    assert (
        files["blame_selection_3_3"]["path"] == "sokoban_lite/blame_selection.py"
    )
    rule = manifest["analysis"]["blame_selection_3_3"]
    assert rule["continuations_per_arm"] == 10
    assert rule["arms"] == list(sokbls.ARMS)
    assert manifest["authorization"]["authorized_usd"] is None


def test_runs_preflight_and_dry_run(tmp_path: pathlib.Path) -> None:
    manifest = _manifest()
    manifest["status"] = "FROZEN_AWAITING_CAP"
    manifest["sources_sha256"] = m4stag.sources_sha256()
    m4stag.freeze(tmp_path, manifest)
    pre = m4stag.run_stage(tmp_path, "preflight")
    assert pre["preflight_ok"] == 30 and pre["errors"] == 0
    assert pre["budget"] == {"api_calls": 0}
    dry = m4stag.run_stage(tmp_path, "dryrun", limit=4)
    assert dry["completed"] == 4 and dry["errors"] == 0
    results = json.loads((tmp_path / "results_dryrun.json").read_text())
    commands = [c for r in results for c in r["outcome"]["commands"]]
    assert commands and max(len(c) for c in commands) <= 5
