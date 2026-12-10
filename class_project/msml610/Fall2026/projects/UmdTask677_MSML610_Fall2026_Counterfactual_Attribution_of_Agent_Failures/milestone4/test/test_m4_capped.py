"""
The move-capped Sokoban family and the M4 policy; scripted replies, no network.
"""

import importlib.util
import json
import pathlib
import sys
from typing import Any, Dict, List

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import m4_runtime.offline as m4offl  # noqa: E402,F401  (blocks the network first)
import m4_runtime.generic as m4gene  # noqa: E402

import caaf_store as cstore  # noqa: E402
import m3_runtime.policies as m3poli  # noqa: E402
import m3_runtime.transport as m3trsp  # noqa: E402
import m4_runtime.policies_m4 as m4poli  # noqa: E402
import m4_runtime.stage as m4stag  # noqa: E402
import sokoban_lite.capped as sokcap  # noqa: E402
import sokoban_lite.plan as sokpla  # noqa: E402

CONFIG = ROOT / "config" / "sokoban_haiku_think_cap5.yaml"
TINY = ["######", "#.   #", "#  $ #", "#   @#", "######"]
# A corridor: the box needs 6 pushes to the right.
LONG = ["##########", "#@$      .#", "##########"]


def _task(rows: List[str], move_limit: int = 20) -> Dict:
    return {"level_id": "test#capped", "level": rows, "move_limit": move_limit}


def _reply(command: str) -> str:
    return f"THOUGHT: scripted.\n\n```mswea_bash_command\n{command}\n```"


# #############################################################################
# Environment
# #############################################################################


def test_cap_refuses_a_long_command() -> None:
    env = sokcap.CappedSokobanEnv(LONG, 20, "corridor", max_steps=5)
    before = env.state()
    out = env.execute({"command": "play move RRRRRR"})
    assert out["returncode"] == 1
    assert "At most 5 steps per command" in out["output"]
    assert env.state() == before
    assert env.execute({"command": "play move RRRRR"})["returncode"] == 0
    assert sum(len(c) for c in env.game["commands"]) == 5


def test_cap_leaves_other_commands_alone() -> None:
    env = sokcap.CappedSokobanEnv(LONG, 20, "corridor", max_steps=5)
    assert env.execute({"command": "play show"})["returncode"] == 0
    out = env.execute({"command": "play move LL"})
    assert "blocked" in out["output"] and out["returncode"] == 1
    assert env.execute({"command": "ls"})["returncode"] == 127


def test_family_records_and_checks_the_cap() -> None:
    family = sokcap.family(5)
    config = m4gene.load_config(CONFIG)
    assert family.name == "sokoban_cap5"
    harness = family.harness(config)
    assert harness["family"] == "sokoban_cap5"
    assert harness["max_steps_per_command"] == 5
    with pytest.raises(ValueError):
        sokcap.family(3).harness(config)
    assert family.step_limit(_task(TINY, 20), config) == 26


def test_capped_game_and_restore(tmp_path: pathlib.Path) -> None:
    family = sokcap.family(5)
    config = m4gene.load_config(CONFIG)
    store = cstore.Store(tmp_path / "store")
    plan = sokpla.optimal_plan(family.new_env(_task(LONG)).game)
    assert len(plan) == 7
    commands = [
        "play move " + plan,
        "play move " + plan[:5],
        "play move " + plan[5:],
    ]
    overrides = {
        k: {"content": _reply(c), "source": "test"}
        for k, c in enumerate(commands, start=1)
    }
    branch = m4gene.run_task(
        store, family, _task(LONG), config=config, overrides=overrides
    )
    outcome = m4gene.run_to_end(branch, family)
    assert outcome["won"] and outcome["n_calls"] == 3
    assert outcome["commands"] == [plan[:5], plan[5:]]
    for snap in store.snapshots(branch.branch_id):
        forked = m4gene.fork(store, family, snap["id"], config=config)
        assert isinstance(forked.env, sokcap.CappedSokobanEnv)
        assert forked.env.max_steps == 5
        forked.agent.tape.close()


# #############################################################################
# Policy
# #############################################################################


def test_h5_64k_policy() -> None:
    p = m4poli.H5_64K
    assert p.key == "anthropic/claude-haiku-5-5,max_tokens=64000"
    assert m3poli.policy_for(p.key) is p
    assert p.sampling() == {
        "drop_params": False,
        "max_tokens": 64_000,
        "thinking": {"type": "adaptive"},
    }
    assert p.fingerprint != m3poli.H5.fingerprint
    assert p.maximum / m3poli.NANO == pytest.approx(0.785)
    assert m3trsp.request_options(p.model, p.max_output)["timeout"] == 900
    keys = [x["key"] for x in m3poli.registry_document()["policies"]]
    assert keys.count(p.key) == 1 and m3poli.H5.key in keys
    m4poli.install()
    assert len(m3poli.POLICIES) == len(keys)


def test_fork_transfer_installs_h5_64k(tmp_path: pathlib.Path) -> None:
    family = sokcap.family(5)
    config = m4gene.load_config(CONFIG)
    store = cstore.Store(tmp_path / "store")
    overrides = {1: {"content": _reply("play move R"), "source": "test"}}
    branch = m4gene.run_task(
        store,
        family,
        _task(LONG),
        config=config,
        model=m4gene.policy_model(config, m4poli.H5_64K.key),
        overrides=overrides,
    )
    m4gene.run_to_end(branch, family, stop_after_calls=1)
    snap = store.snapshots(branch.branch_id)[-1]
    forked = m4gene.fork_transfer(
        store,
        family,
        snap["id"],
        config=config,
        policy_key=m4poli.H5_64K.key,
        job_id="t",
    )
    assert forked.agent.sampling() == m4poli.H5_64K.sampling()
    intervention = json.loads(
        store.query(
            "select intervention_json from branches where branch_id=?",
            (forked.branch_id,),
        )[0]["intervention_json"]
    )
    assert intervention["target_policy"] == m4poli.H5_64K.key
    forked.agent.tape.close()


# #############################################################################
# Second pilot
# #############################################################################


def _pilot2_manifest() -> Dict:
    path = ROOT / "scripts" / "build_m4_sokoban_pilot2_manifest.py"
    spec = importlib.util.spec_from_file_location("pilot2_builder", path)
    builder: Any = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    tasks = json.loads((ROOT / builder.TASKS).read_text())
    config = m4gene.load_config(ROOT / builder.CONFIG)
    manifest = builder.build_manifest(tasks, config)
    return manifest


def test_pilot2_manifest_design() -> None:
    manifest = _pilot2_manifest()
    jobs = manifest["jobs"]
    assert len(jobs) == 24 and len({j["job_id"] for j in jobs}) == 24
    assert [j["labels"]["slack_moves"] for j in jobs[:6]] == [2, 4, 6] * 2
    pilot1 = json.loads(
        (ROOT / "experiments/m4_sokoban_pilot_v1/tasks.json").read_text()
    )
    used = {lev["level_id"] for lev in pilot1["levels"]}
    for job in jobs:
        labels = job["labels"]
        assert 30 <= labels["optimal_moves"] <= 40
        assert labels["level_id"] not in used
        assert labels["step_limit"] == labels["move_limit"] + 6
        assert job["family"] == "sokoban_cap5"
        assert job["policy"] == m4poli.H5_64K.key
    assert manifest["status"] == "DRAFT_AWAITING_APPROVAL"
    assert manifest["authorization"]["authorized_usd"] is None
    assert "sokoban_cap5" in m4stag.FAMILIES
    assert "milestone4/sokoban_lite/capped.py" in m4stag.SOURCES
    assert "milestone4/m4_runtime/policies_m4.py" in m4stag.SOURCES


def test_pilot2_preflight_and_dry_run(tmp_path: pathlib.Path) -> None:
    manifest = _pilot2_manifest()
    manifest["status"] = "FROZEN_AWAITING_CAP"
    manifest["sources_sha256"] = m4stag.sources_sha256()
    m4stag.freeze(tmp_path, manifest)
    pre = m4stag.run_stage(tmp_path, "preflight")
    assert pre["preflight_ok"] == 24 and pre["errors"] == 0
    assert pre["budget"] == {"api_calls": 0}
    dry = m4stag.run_stage(tmp_path, "dryrun", limit=6)
    assert dry["completed"] == 6 and dry["errors"] == 0
    results = json.loads((tmp_path / "results_dryrun.json").read_text())
    commands = [c for r in results for c in r["outcome"]["commands"]]
    assert commands and max(len(c) for c in commands) <= 5
    # The mocked `solve` player's first 6-step command is refused: it costs a
    # call but plays no move.
    assert any(r["model_calls"] > len(r["outcome"]["commands"]) for r in results)
