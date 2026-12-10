"""
The generic runner on chess and Sokoban, with scripted replies; no network.
"""

import copy
import json
import pathlib
import sys
from typing import Dict, List

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import m4_runtime.offline as m4offl  # noqa: E402  (blocks the network first)
import m4_runtime.generic as m4gene  # noqa: E402

import caaf_agent as cagent  # noqa: E402
import caaf_chess as cchess  # noqa: E402
import caaf_store as cstore  # noqa: E402
import m3_runtime.policies as m3poli  # noqa: E402
import m3_runtime.transfer as m3tran  # noqa: E402
import m4_runtime.chess_family as m4chfa  # noqa: E402
import m4_runtime.stage as m4stag  # noqa: E402
import sokoban.board as sboard  # noqa: E402
import sokoban_lite.family as sokfam  # noqa: E402
import sokoban_lite.plan as sokpla  # noqa: E402

SOKOBAN_CONFIG = ROOT / "config" / "sokoban_haiku_think.yaml"
CHESS_CONFIG = m4offl.PROJECT / "config" / "chess_haiku_think.yaml"
# A box one push from a goal and a dead square beside it (column 4).
TINY = ["######", "#.   #", "#  $ #", "#   @#", "######"]


def _reply(command: str) -> str:
    return f"THOUGHT: scripted.\n\n```mswea_bash_command\n{command}\n```"


def _overrides(commands: List[str]) -> Dict[int, Dict[str, str]]:
    return {
        k: {"content": _reply(c), "source": "test-script"}
        for k, c in enumerate(commands, start=1)
    }


def _tiny_task(move_limit: int = 20) -> Dict:
    return {"level_id": "test#tiny", "level": TINY, "move_limit": move_limit}


def _sokoban_config() -> Dict:
    return m4gene.load_config(SOKOBAN_CONFIG)


def _chess_config() -> Dict:
    config = m4gene.load_config(CHESS_CONFIG)
    config["model"].pop("budget")
    return config


def _snapshots(store: cstore.Store, branch_id: str) -> List[tuple]:
    return [
        (s["seq"], s["step"], s["context_hash"], s["env_hash"])
        for s in store.snapshots(branch_id)
    ]


def _tape(store: cstore.Store, branch_id: str) -> List[tuple]:
    return [
        (e["kind"], e["step"], e["request"], e["response"])
        for e in store.read_tape(branch_id)
    ]


# #############################################################################
# Sokoban family
# #############################################################################


def test_step_limit_is_move_budget_plus_six() -> None:
    config = _sokoban_config()
    assert sokfam.step_limit(_tiny_task(20), config) == 26
    doubled = {**config, "step_multiplier": 2}
    assert sokfam.step_limit(_tiny_task(20), doubled) == 46


def test_referee_on_a_known_solution() -> None:
    env = sokfam.new_env(_tiny_task())
    plan = sokpla.optimal_plan(env.game)
    for i in range(0, len(plan), 3):
        env.execute({"command": f"play move {plan[i : i + 3]}"})
    ref = sokfam.referee(env.game)
    assert ref["won"] and ref["end"] == "solved"
    assert ref["pivot_command"] is None and ref["started_winning"]
    left = ref["min_moves_left"]
    assert left[0] == len(plan) and left[-1] == 0
    assert all(a > b for a, b in zip(left, left[1:]))


def test_referee_on_a_dead_square_push() -> None:
    assert (2, 4) in sboard.dead_squares(tuple(TINY))
    env = sokfam.new_env(_tiny_task())
    env.execute({"command": "play move LLU"})
    out = env.execute({"command": "play move R"})["output"]
    assert cchess.GAME_OVER + " box_on_dead_square" in out
    ref = sokfam.referee(env.game)
    assert not ref["won"] and ref["end"] == "box_on_dead_square"
    assert ref["pivot_command"] == 2
    assert ref["min_moves_left"][1] is not None
    assert ref["min_moves_left"][2] is None


# #############################################################################
# Generic operations on Sokoban
# #############################################################################


@pytest.fixture
def solved_run(tmp_path: pathlib.Path) -> tuple:
    """A scripted winning game of the tiny level, with a `play show`."""
    family = sokfam.family()
    store = cstore.Store(tmp_path / "store")
    env = sokfam.new_env(_tiny_task())
    plan = sokpla.optimal_plan(env.game)
    commands = ["play show"] + [
        f"play move {plan[i : i + 2]}" for i in range(0, len(plan), 2)
    ]
    branch = m4gene.run_task(
        store,
        family,
        _tiny_task(),
        config=_sokoban_config(),
        model=m4gene.policy_model(_sokoban_config(), m3poli.H5.key),
        job_id="test-job",
        overrides=_overrides(commands),
    )
    outcome = m4gene.run_to_end(branch, family)
    return family, store, branch, outcome, commands


def test_mocked_sokoban_game(solved_run: tuple) -> None:
    family, store, branch, outcome, commands = solved_run
    assert outcome["won"] and outcome["status"] == "solved"
    assert outcome["exit_status"] == "GameOver"
    assert outcome["n_calls"] == len(commands)
    assert outcome["pivot_command"] is None
    config = store.run_config(branch.run_id)
    assert config["job_id"] == "test-job" and config["family"] == "sokoban"
    assert config["harness"]["family"] == "sokoban"
    assert branch.agent.config.step_limit == 26


def test_restore_at_every_checkpoint(solved_run: tuple) -> None:
    family, store, branch, _, _ = solved_run
    snaps = store.snapshots(branch.branch_id)
    assert len(snaps) == branch.agent.n_calls + 1
    for snap in snaps:
        forked = m4gene.fork(store, family, snap["id"], config=_sokoban_config())
        saved = json.loads(store.get_blob("env", snap["env_hash"]))
        assert forked.env.game == saved
        assert forked.agent.n_calls == snap["step"]
        assert forked.info["context_verified"]
        forked.agent.tape.close()


def test_replay_fork_reproduces_the_game(solved_run: tuple) -> None:
    family, store, branch, outcome, commands = solved_run
    snap0 = store.snapshots(branch.branch_id)[0]
    replay = m4gene.fork(
        store,
        family,
        snap0["id"],
        config=_sokoban_config(),
        intervention={
            "type": "replay",
            "source_branch": branch.branch_id,
            "steps": list(range(1, len(commands) + 1)),
        },
    )
    again = m4gene.run_to_end(replay, family)
    assert again["commands"] == outcome["commands"]
    assert [s[3] for s in _snapshots(store, replay.branch_id)] == [
        s[3] for s in _snapshots(store, branch.branch_id)
    ][1:]


@pytest.mark.parametrize("arm", list(m4gene.ARMS))
def test_fork_transfer_arms(solved_run: tuple, arm: str) -> None:
    family, store, branch, _, commands = solved_run
    snaps = store.snapshots(branch.branch_id)
    # Before the third reply: after `play show` and one move.
    before = [s for s in snaps if s["step"] == 2][0]
    ctx = json.loads(store.get_blob("context", before["context_hash"]))
    forked = m4gene.fork_transfer(
        store,
        family,
        before["id"],
        config=_sokoban_config(),
        policy_key=m3poli.H5.key,
        job_id=f"test:{arm}",
        arm=arm,
        source_branch_id=branch.branch_id,
    )
    # Prefix, board and counters preserved; the policy installed.
    assert m3tran.visible_hash(forked.agent.messages) == m3tran.visible_hash(
        ctx["messages"]
    )
    assert cstore.sha256(forked.env.state()) == before["env_hash"]
    assert forked.agent.n_calls == 2
    assert forked.agent.sampling() == m3poli.H5.sampling()
    with pytest.raises(m3tran.LiveExecutionDisabled):
        forked.agent.model.query(forked.agent.messages)
    # Every unforced reply comes from a scripted provider: `play show`.
    calls = []

    def guarded(model, messages, **kwargs):
        _ = model, kwargs
        calls.append(len(messages))
        if len(calls) > 3:
            raise RuntimeError("enough")
        message = {
            "role": "assistant",
            "content": _reply("play show"),
            "extra": {
                "actions": [{"command": "play show"}],
                "response": {
                    "choices": [
                        {
                            "message": {"content": _reply("play show")},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": None,
                },
                "cost": 0.0,
            },
        }
        return message

    forked.agent.model.guarded_query = guarded
    with pytest.raises(RuntimeError, match="enough"):
        m4gene.run_to_end(forked, family)
    tape = store.read_tape(forked.branch_id)
    sources = [
        e["response"]["source"] for e in tape if e["kind"] == "model_call"
    ]
    if arm == "keep_original_reply":
        assert sources[0] == "forced"
        original = [
            e
            for e in store.read_tape(branch.branch_id)
            if e["kind"] == "model_call" and e["step"] == 3
        ][0]
        first = [e for e in tape if e["kind"] == "model_call"][0]
        assert first["response"]["content"] == original["response"]["content"]
        assert sources.count("forced") == 1
    else:
        assert "forced" not in sources


def test_fork_transfer_refuses_a_wrong_source(solved_run: tuple) -> None:
    family, store, branch, _, _ = solved_run
    snaps = store.snapshots(branch.branch_id)
    other = m4gene.run_task(
        store,
        family,
        _tiny_task(30),
        config=_sokoban_config(),
        overrides=_overrides(["play move L"]),
    )
    m4gene.run_to_end(other, family, stop_after_calls=1)
    with pytest.raises(ValueError):
        m4gene.fork_transfer(
            store,
            family,
            snaps[1]["id"],
            config=_sokoban_config(),
            policy_key=m3poli.H5.key,
            job_id="wrong-source",
            arm="keep_original_reply",
            source_branch_id=other.branch_id,
        )


# #############################################################################
# Chess: the generic path equals the M1 path
# #############################################################################


def _winning_moves(fen: str) -> List[str]:
    env = cchess.ChessEnv(fen)
    moves = []
    while env.game["status"] == "ongoing":
        board = cchess.board_of(env.game)
        san = board.san(m4stag._best_chess_move(board))
        moves.append(f"play move {san}")
        env.execute({"command": moves[-1]})
    return moves


def test_chess_generic_path_equals_m1_path(tmp_path: pathlib.Path) -> None:
    family = m4chfa.family()
    fen = "8/6k1/8/6K1/6R1/8/8/8 w - - 85 1"
    commands = ["play show"] + _winning_moves(fen)
    config = _chess_config()
    m1_store = cstore.Store(tmp_path / "m1")
    m1 = cagent.record_run(
        m1_store,
        fen,
        config=copy.deepcopy(config),
        overrides=_overrides(commands),
    )
    m1_outcome = cagent.run_to_end(m1)
    m4_store = cstore.Store(tmp_path / "m4")
    m4 = m4gene.run_task(
        m4_store,
        family,
        {"start_fen": fen},
        config=copy.deepcopy(config),
        overrides=_overrides(commands),
    )
    m4_outcome = m4gene.run_to_end(m4, family)
    assert m1_outcome["won"] and m1_outcome["status"] == "checkmate"
    strip = lambda o: {k: v for k, v in o.items() if k != "last_snapshot"}  # noqa: E731
    assert strip(m4_outcome) == strip(m1_outcome)
    assert _snapshots(m4_store, m4.branch_id) == _snapshots(
        m1_store, m1.branch_id
    )
    assert _tape(m4_store, m4.branch_id) == _tape(m1_store, m1.branch_id)
    assert m4.agent.config.step_limit == cagent.step_limit_for(fen, config)
