"""
The stage runner: frozen manifests, crash-safe records, ledger reconciliation,
preflight, dry runs and a mocked live resume; no network, no credentials.
"""

import copy
import importlib.util
import json
import os
import pathlib
import subprocess
import sys
from typing import Any, Dict, List

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import m4_runtime.offline as m4offl  # noqa: E402  (blocks the network first)
import m4_runtime.stage as m4stag  # noqa: E402

import m3_runtime.budget as m3budg  # noqa: E402
import m3_runtime.policies as m3poli  # noqa: E402

# The interpreter running the tests, so the suite works in the Docker
# image and on any machine, not only where a `.venv` was built by hand.
PYTHON = pathlib.Path(sys.executable)
RUNNER = ROOT / "scripts" / "run_m4_stage.py"
# A level a few moves from solved, with a dead square (see test_m4_generic).
TINY = ["######", "#.   #", "#  $ #", "#   @#", "######"]
M2_MANIFEST = m4offl.M2_DIRECT / "experiment_manifest.json"
DECISION = "krk-m4-1_trial0_step003"


def _builder() -> Any:
    path = ROOT / "scripts" / "build_m4_sokoban_pilot_manifest.py"
    spec = importlib.util.spec_from_file_location("pilot_builder", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _status_module() -> Any:
    path = ROOT / "scripts" / "stage_status.py"
    spec = importlib.util.spec_from_file_location("stage_status", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _pilot_manifest() -> Dict:
    import m4_runtime.generic as m4gene

    builder = _builder()
    tasks = json.loads((m4offl.ROOT / builder.TASKS).read_text())
    config = m4gene.load_config(m4offl.ROOT / builder.CONFIG)
    manifest = builder.build_manifest(tasks, config)
    return manifest


def _tiny_manifest(n_jobs: int) -> Dict:
    manifest = _pilot_manifest()
    jobs = []
    for i in range(n_jobs):
        job = copy.deepcopy(manifest["jobs"][0])
        job["job_id"] = f"tiny:{i:02d}"
        job["task"] = {"level_id": "test#tiny", "level": TINY, "move_limit": 4}
        jobs.append(job)
    manifest["jobs"] = jobs
    return manifest


def _authorize(stage_dir: pathlib.Path, usd: float) -> None:
    path = stage_dir / "experiment_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["status"] = "FROZEN_AUTHORIZED"
    manifest["authorization"].update(
        {"authorized_usd": usd, "authorized_on": "2026-12-03"}
    )
    path.write_text(json.dumps(manifest, indent=2))


def _no_key_env() -> Dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
    return env


# #############################################################################
# Files and freezing
# #############################################################################


def test_save_json_replaces_atomically(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "a" / "results.json"
    m4stag.save_json(path, [1])
    m4stag.save_json(path, {"x": 2})
    assert json.loads(path.read_text()) == {"x": 2}
    assert sorted(p.name for p in path.parent.iterdir()) == ["results.json"]


def test_design_hash_ignores_only_unfrozen_fields() -> None:
    manifest = _pilot_manifest()
    digest = m4stag.design_sha256(manifest)
    changed = copy.deepcopy(manifest)
    changed["status"] = "FROZEN_AUTHORIZED"
    changed["authorization"]["authorized_usd"] = 3
    changed["mid_run_amendments"].append({"event": "x"})
    assert m4stag.design_sha256(changed) == digest
    changed["jobs"] = changed["jobs"][:-1]
    assert m4stag.design_sha256(changed) != digest


def test_freeze_once_and_refuse_changes(tmp_path: pathlib.Path) -> None:
    manifest = _pilot_manifest()
    m4stag.freeze(tmp_path, manifest)
    with pytest.raises(FileExistsError):
        m4stag.freeze(tmp_path, manifest)
    assert m4stag.load_stage(tmp_path)["stage"] == manifest["stage"]
    path = tmp_path / "experiment_manifest.json"
    changed = json.loads(path.read_text())
    changed["budget"]["workers"] = 4
    path.write_text(json.dumps(changed))
    with pytest.raises(m4stag.StageRefused, match="design changed"):
        m4stag.load_stage(tmp_path)
    # Replacing a stage that never ran live is allowed and recorded.
    record = m4stag.freeze(tmp_path, manifest, replace_unrun=True)
    assert record["replaces_design_sha256"] == m4stag.design_sha256(manifest)


def test_freeze_refuses_a_preset_cap(tmp_path: pathlib.Path) -> None:
    manifest = _pilot_manifest()
    manifest["authorization"]["authorized_usd"] = 4
    with pytest.raises(ValueError):
        m4stag.freeze(tmp_path, manifest)


def test_live_needs_an_approved_cap(tmp_path: pathlib.Path) -> None:
    m4stag.freeze(tmp_path, _pilot_manifest())
    manifest = m4stag.load_stage(tmp_path)
    with pytest.raises(m4stag.StageRefused, match="FROZEN_AUTHORIZED"):
        m4stag.live_cap_usd(manifest)
    _authorize(tmp_path, 4)
    assert m4stag.live_cap_usd(m4stag.load_stage(tmp_path)) == 4.0
    with pytest.raises(m4stag.StageRefused, match="explicit transport"):
        m4stag.run_stage(tmp_path, "live")


def test_pilot_manifest_design() -> None:
    manifest = _pilot_manifest()
    jobs = manifest["jobs"]
    assert len(jobs) == 16 and len({j["job_id"] for j in jobs}) == 16
    assert [j["labels"]["slack_moves"] for j in jobs[:4]] == [10, 20, 10, 20]
    for job in jobs:
        labels = job["labels"]
        assert 30 <= labels["optimal_moves"] <= 40
        assert labels["step_limit"] == labels["move_limit"] + 6
        assert job["policy"] == m3poli.H5.key
    assert manifest["authorization"]["authorized_usd"] is None
    assert manifest["authorization"]["approved_by"] == m4stag.APPROVER


# #############################################################################
# Ledger reconciliation
# #############################################################################


def _ledger(tmp_path: pathlib.Path, rows: List[tuple]) -> pathlib.Path:
    """Write ledger rows: (job_id, settle) with settle True/False/None."""
    path = tmp_path / "ledger.sqlite"
    budget = m3budg.Budget(path, 10 * m3poli.NANO)
    usage = {"prompt_tokens": 1000, "completion_tokens": 100}
    for job_id, settle in rows:
        token = budget.reserve(job_id, m3poli.H5.key, "a" * 64)
        if settle:
            budget.settle(token, usage=usage, response_model="claude-haiku-5-5")
        elif settle is False:
            budget.settle(token, error_type="Timeout")
    return path


def test_reconcile_without_a_ledger(tmp_path: pathlib.Path) -> None:
    assert m4stag.reconcile(tmp_path / "none.sqlite", [], {}) == []


def test_reconcile_flags_a_lost_record(tmp_path: pathlib.Path) -> None:
    ledger = _ledger(tmp_path, [("a", True), ("b", True), ("c", False)])
    attempts = {
        "a": [{"ended": "recorded"}],
        "b": [{"ended": None}],
        "c": [{"ended": "recorded"}],
    }
    problems = m4stag.reconcile(ledger, ["a", "c"], attempts)
    assert [p["job_id"] for p in problems] == ["b"]


def test_reconcile_allows_an_interrupted_job(tmp_path: pathlib.Path) -> None:
    ledger = _ledger(tmp_path, [("b", True)])
    attempts = {"b": [{"ended": "interrupted"}]}
    assert m4stag.reconcile(ledger, [], attempts) == []
    # A later attempt that never ended makes the rows unexplained again.
    attempts["b"].append({"ended": None})
    assert len(m4stag.reconcile(ledger, [], attempts)) == 1


def test_reconcile_flags_an_unsettled_reservation(
    tmp_path: pathlib.Path,
) -> None:
    ledger = _ledger(tmp_path, [("a", None)])
    problems = m4stag.reconcile(ledger, ["a"], {"a": [{"ended": "recorded"}]})
    assert [p["job_id"] for p in problems] == ["a"]
    assert "never settled" in problems[0]["problem"]


# #############################################################################
# Preflight and dry runs
# #############################################################################


def test_sokoban_pilot_preflight_and_dry_run(tmp_path: pathlib.Path) -> None:
    m4stag.freeze(tmp_path, _pilot_manifest())
    pre = m4stag.run_stage(tmp_path, "preflight")
    assert pre["preflight_ok"] == 16 and pre["errors"] == 0
    assert pre["budget"] == {"api_calls": 0}
    dry = m4stag.run_stage(tmp_path, "dryrun", limit=4)
    assert dry["completed"] == 4 and dry["errors"] == 0
    results = json.loads((tmp_path / "results_dryrun.json").read_text())
    for r in results:
        assert r["model_calls"] == r["outcome"]["n_calls"] > 0
        assert r["forced_replies"] == 0
        assert r["outcome"]["end"] in (
            "solved",
            "out_of_moves",
            "box_on_dead_square",
            "unfinished",
        )
    assert dry["budget"]["requests"] >= dry["model_calls"] - sum(
        r["forced_replies"] for r in results
    )
    attempts = json.loads((tmp_path / "attempts_dryrun.json").read_text())
    assert all(a[-1]["ended"] == "recorded" for a in attempts.values())
    # The read-only status script sees the same counts.
    shown = _status_module().status(tmp_path, "dryrun")
    assert shown["completed"] == 4 and shown["in_flight"] == []
    assert shown["tmux"] == "no session" and shown["ledger"] is None


def _chess_manifest() -> Dict:
    """Two chess games and both fork arms at one M2 decision."""
    m2 = json.loads(M2_MANIFEST.read_text())
    decision = [d for d in m2["decisions"] if d["decision_id"] == DECISION][0]
    config = "config/chess_haiku_think.yaml"
    base = _pilot_manifest()
    base["family"] = "chess"
    base["configs"] = {
        "chess_haiku_think": {
            "path": "../" + config,
            "sha256": m4stag.file_sha256(m4offl.PROJECT / config),
        }
    }
    common = {
        "family": "chess",
        "config": "chess_haiku_think",
        "policy": m3poli.H5.key,
        "replicate": 0,
    }
    jobs = [
        {
            **common,
            "job_id": f"game:{fen_id}",
            "kind": "game",
            "task": {"start_fen": fen},
        }
        for fen_id, fen in (
            ("m3", "6k1/4K3/8/2R5/8/8/8/8 w - - 87 1"),
            ("m4", "8/6k1/8/6K1/6R1/8/8/8 w - - 85 1"),
        )
    ]
    jobs += [
        {
            **common,
            "job_id": f"fork:{arm}",
            "kind": "fork",
            "arm": arm,
            "decision_id": DECISION,
            "before_checkpoint": decision["before_checkpoint"],
            "source_branch_id": decision["branch_id"],
        }
        for arm in ("keep_original_reply", "redecide_reply")
    ]
    base["jobs"] = jobs
    base["store_seed"] = {
        "source": str(m4offl.M1_STORE.relative_to(m4offl.PROJECT)),
        "branches": [decision["branch_id"]],
    }
    return base


def test_chess_stage_through_the_cli(tmp_path: pathlib.Path) -> None:
    m4stag.freeze(tmp_path, _chess_manifest())
    for flag, key in (
        ("--preflight", "preflight_ok"),
        ("--dry-run", "completed"),
    ):
        r = subprocess.run(
            [str(PYTHON), str(RUNNER), "--stage-dir", str(tmp_path), flag],
            capture_output=True,
            text=True,
            env=_no_key_env(),
            timeout=600,
        )
        assert r.returncode == 0, r.stderr[-2000:]
        assert json.loads(r.stdout)[key] == 4
    results = {
        r["job_id"]: r
        for r in json.loads((tmp_path / "results_dryrun.json").read_text())
    }
    assert results["fork:keep_original_reply"]["forced_replies"] == 1
    assert results["fork:redecide_reply"]["forced_replies"] == 0
    assert all(r["verification"]["policy_installed"] for r in results.values())
    assert "moves_san" in results["game:m3"]["outcome"]


def test_cli_refuses_live_without_cap_or_key(tmp_path: pathlib.Path) -> None:
    m4stag.freeze(tmp_path, _tiny_manifest(1))
    cmd = [str(PYTHON), str(RUNNER), "--stage-dir", str(tmp_path), "--live"]
    r = subprocess.run(cmd, capture_output=True, text=True, env=_no_key_env())
    assert r.returncode == 2 and "FROZEN_AUTHORIZED" in r.stderr
    _authorize(tmp_path, 1)
    r = subprocess.run(cmd, capture_output=True, text=True, env=_no_key_env())
    assert r.returncode == 2 and "ANTHROPIC_API_KEY" in r.stderr
    assert not (tmp_path / "ledger.sqlite").exists()


# #############################################################################
# Live mode with a mocked transport: crash and resume
# #############################################################################


def _wander(*, model: str, messages: List[Dict], **kwargs: Any) -> Any:
    _ = messages, kwargs
    content = "THOUGHT: x.\n\n```mswea_bash_command\nplay move L\n```"
    return m4stag.mock_response(model, content)


def test_live_resume_stops_on_a_lost_record(tmp_path: pathlib.Path) -> None:
    m4stag.freeze(tmp_path, _tiny_manifest(2))
    _authorize(tmp_path, 3)
    first = m4stag.run_stage(tmp_path, "live", limit=1, completion=_wander)
    assert first["completed"] == 1
    results_path = tmp_path / "results_live.json"
    attempts_path = tmp_path / "attempts_live.json"
    # A crash after the requests but before the record reached the disk.
    results_path.write_text("[]")
    attempts = json.loads(attempts_path.read_text())
    attempts["tiny:00"][-1]["ended"] = None
    attempts_path.write_text(json.dumps(attempts))
    with pytest.raises(m4stag.StageRefused, match="disagree"):
        m4stag.run_stage(tmp_path, "live", completion=_wander)
    problems = json.loads((tmp_path / "reconcile_live.json").read_text())
    assert [p["job_id"] for p in problems] == ["tiny:00"]
    # Had the attempt been interrupted, resume reruns it from the start.
    attempts["tiny:00"][-1]["ended"] = "interrupted"
    attempts_path.write_text(json.dumps(attempts))
    again = m4stag.run_stage(tmp_path, "live", completion=_wander)
    assert again["completed"] == 2 and again["errors"] == 0
    shown = _status_module().status(tmp_path, "live")
    assert shown["completed"] == 2
    assert shown["ledger"]["requests"] == {
        "settled": again["budget"]["requests"]
    }
    assert shown["ledger"]["reserved_now_usd"] == 0
    assert len(json.loads(attempts_path.read_text())["tiny:00"]) == 2


def test_live_stops_on_a_transport_failure(tmp_path: pathlib.Path) -> None:
    m4stag.freeze(tmp_path, _tiny_manifest(3))
    _authorize(tmp_path, 3)

    def failing(*, model: str, messages: List[Dict], **kwargs: Any) -> Any:
        raise TimeoutError("mocked timeout")

    summary = m4stag.run_stage(tmp_path, "live", workers=1, completion=failing)
    results = json.loads((tmp_path / "results_live.json").read_text())
    assert [r["status"] for r in results] == ["error"]
    assert results[0]["error_type"] == "RuntimeError"
    assert summary["interrupted_pending"] == 0
    # The failed request keeps its maximum; the other jobs never started.
    assert summary["budget"]["accounted_plus_reserved_usd"] == pytest.approx(
        m3poli.H5.maximum / m3poli.NANO
    )
    # Resume does not retry the failed job.
    again = m4stag.run_stage(tmp_path, "live", workers=1, completion=failing)
    assert again["errors"] == 2
