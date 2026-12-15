"""
The Phase 4 chess scaffold, its positions and its pilot manifest; no network.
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
import m4_runtime.generic as m4gene  # noqa: E402

import caaf_chess as cchess  # noqa: E402
import chess  # noqa: E402
import chess_scaffold.positions as chpos  # noqa: E402
import chess_scaffold.scaffold as chscaf  # noqa: E402
import m4_runtime.chess_family as m4chfa  # noqa: E402
import m4_runtime.stage as m4stag  # noqa: E402

START = "6k1/4K3/8/2R5/8/8/8/8 w - - 87 1"
MATE_IN_ONE = "7k/8/6K1/8/8/8/8/R7 w - - 0 1"
STALEMATE_IN_ONE = "k7/8/K7/8/8/8/8/R7 w - - 0 1"
LAST_HALF_MOVE = "6k1/4K3/8/2R5/8/8/8/8 w - - 99 1"
BASELINE = ROOT / "config" / "chess_haiku_think_steps2.yaml"
SCAFFOLD = ROOT / "config" / "chess_haiku_think_scaffold.yaml"
# Environments built directly read the M3 copy of the M1 tablebase.
m4chfa.use_tablebase()


def _run(env: chscaf.ScaffoldChessEnv, command: str) -> Dict:
    return env.execute({"command": command})


# #############################################################################
# F1: play replies
# #############################################################################


def test_replies_lists_black_moves_without_moving() -> None:
    env = chscaf.ScaffoldChessEnv(START)
    before = env.state()
    out = _run(env, "play replies Rc6")
    board = chess.Board(START)
    board.push_san("Rc6")
    expected = ", ".join(sorted(board.san(m) for m in board.legal_moves))
    assert out["returncode"] == 0
    assert (
        f"If you played Rc6, Black's legal replies would be: {expected}."
        in (out["output"])
    )
    assert env.state() == before
    # UCI works too and gives the same answer.
    assert _run(env, "play replies c5c6")["output"] == out["output"]


def test_replies_refuses_an_illegal_move() -> None:
    env = chscaf.ScaffoldChessEnv(START)
    before = env.state()
    out = _run(env, "play replies Rh8")
    assert out["returncode"] == 1
    assert "Illegal or unreadable move: 'Rh8'" in out["output"]
    assert env.state() == before


@pytest.mark.parametrize(
    "fen,move,text",
    [
        (MATE_IN_ONE, "Ra8", "it would be checkmate"),
        (STALEMATE_IN_ONE, "Rb1", "it would be stalemate, a draw"),
        (LAST_HALF_MOVE, "Rc6", "the fifty-move rule would end the game"),
    ],
)
def test_replies_names_game_ending_moves(fen: str, move: str, text: str) -> None:
    env = chscaf.ScaffoldChessEnv(fen)
    out = _run(env, f"play replies {move}")
    assert out["returncode"] == 0 and text in out["output"]
    assert cchess.GAME_OVER not in out["output"]
    assert env.game["status"] == "ongoing"


# #############################################################################
# F2: clock line; other commands
# #############################################################################


def test_clock_line_under_every_board() -> None:
    env = chscaf.ScaffoldChessEnv(START)
    shown = _run(env, "play show")["output"].split("\n")
    i = next(
        k for k, line in enumerate(shown) if line.startswith("White to move.")
    )
    assert shown[i + 1].startswith("Clock: 87 of 100 half-moves used.")
    moved = _run(env, "play move Rc6")["output"]
    assert "Clock: 89 of 100 half-moves used." in moved
    # Same board text as the baseline apart from the inserted line.
    base = cchess.ChessEnv(START)
    base_out = base.execute({"command": "play show"})["output"]
    assert [x for x in shown if not x.startswith("Clock:")] == base_out.split(
        "\n"
    )


def test_no_clock_line_after_the_game_ends() -> None:
    env = chscaf.ScaffoldChessEnv(MATE_IN_ONE)
    out = _run(env, "play move Ra8")["output"]
    assert cchess.GAME_OVER in out and "Clock:" not in out


def test_usage_names_the_new_command() -> None:
    env = chscaf.ScaffoldChessEnv(START)
    out = _run(env, "ls")
    assert out["returncode"] == 127 and "play replies <move>" in out["output"]


def test_state_restore_and_serialize() -> None:
    env = chscaf.ScaffoldChessEnv(START)
    _run(env, "play move Rc6")
    state = env.state()
    other = chscaf.ScaffoldChessEnv(START)
    other.restore(state, m4chfa.cstore.sha256(state))
    assert other.game == env.game
    cfg = env.serialize()["info"]["config"]
    assert cfg["environment_type"].endswith("ScaffoldChessEnv")
    assert cfg["scaffold"] == list(chscaf.SCAFFOLD)


def test_family_checks_config_and_matches_step_limits() -> None:
    base_cfg = m4gene.load_config(BASELINE)
    scaf_cfg = m4gene.load_config(SCAFFOLD)
    fam = chscaf.family()
    assert fam.name == "chess_scaffold"
    assert fam.harness(scaf_cfg)["scaffold"] == list(chscaf.SCAFFOLD)
    with pytest.raises(ValueError):
        fam.harness(base_cfg)
    task = {"start_fen": START}
    moves_left = (100 - 87 + 1) // 2
    assert fam.step_limit(task, scaf_cfg) == 2 * moves_left + 6
    assert m4chfa.family().step_limit(task, base_cfg) == 2 * moves_left + 6
    assert isinstance(fam.new_env(task), chscaf.ScaffoldChessEnv)


def test_arm_configs_differ_only_in_the_scaffold() -> None:
    base_cfg = m4gene.load_config(BASELINE)
    scaf_cfg = m4gene.load_config(SCAFFOLD)
    m1 = m4gene.load_config(m4offl.PROJECT / "config" / "chess_haiku_think.yaml")
    assert {
        k: v for k, v in base_cfg.items() if k not in ("name", "step_multiplier")
    } == {k: v for k, v in m1.items() if k != "name"}
    assert set(scaf_cfg) - set(base_cfg) == {"scaffold"}
    help_line = "play replies <move>  list Black's legal replies"
    assert (
        scaf_cfg["task_template"].replace(
            [x for x in scaf_cfg["task_template"].split("\n") if help_line in x][
                0
            ]
            + "\n",
            "",
        )
        == base_cfg["task_template"]
    )
    assert scaf_cfg["agent"] == base_cfg["agent"]
    assert scaf_cfg["model"] == base_cfg["model"]


# #############################################################################
# Positions and the pilot manifest
# #############################################################################


def test_positions_are_unseen_and_deterministic() -> None:
    m1 = chpos.m1_placements()
    tasks = json.loads(chpos.M1_TASKS.read_text())
    assert {chpos.placement(t["fen"]) for t in tasks["tasks"]} <= m1
    first = chpos.draw(1, 4677, "t", m1)
    assert first == chpos.draw(1, 4677, "t", m1)
    assert not {chpos.placement(p["fen"]) for p in first} & m1
    assert [p["dtz"] for p in first] == list(chpos.DTZ_BINS)
    later = chpos.draw(1, 4677, "u", m1 | {chpos.placement(first[0]["fen"])})
    assert later[0]["fen"] != first[0]["fen"]
    with pytest.raises(ValueError):
        chpos.draw(1, 677, "t", m1)


def _pilot_manifest() -> Dict:
    path = ROOT / "scripts" / "build_m4_scaffold_pilot_manifest.py"
    spec = importlib.util.spec_from_file_location("scaffold_builder", path)
    builder: Any = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    positions = json.loads((ROOT / builder.POSITIONS).read_text())
    configs = {
        arm: m4gene.load_config(ROOT / p) for arm, (_, p) in builder.ARMS.items()
    }
    manifest = builder.build_manifest(positions, configs)
    return manifest


def test_scaffold_pilot_manifest_design() -> None:
    manifest = _pilot_manifest()
    jobs = manifest["jobs"]
    assert len(jobs) == 10 and len({j["job_id"] for j in jobs}) == 10
    assert [j["labels"]["arm"] for j in jobs] == ["baseline", "scaffold"] * 5
    for base, scaf in zip(jobs[::2], jobs[1::2]):
        assert base["task"] == scaf["task"]
        assert base["labels"]["step_limit"] == scaf["labels"]["step_limit"]
        assert base["family"] == "chess" and scaf["family"] == "chess_scaffold"
        assert base["policy"] == scaf["policy"] == m4stag.m3poli.H5.key
    m1 = chpos.m1_placements()
    assert not {chpos.placement(f) for f in manifest["tasks"]["fens"]} & m1
    assert manifest["authorization"]["authorized_usd"] is None


def test_scaffold_pilot_preflight_and_dry_run(tmp_path: pathlib.Path) -> None:
    manifest = _pilot_manifest()
    manifest["status"] = "FROZEN_AWAITING_CAP"
    manifest["sources_sha256"] = m4stag.sources_sha256()
    m4stag.freeze(tmp_path, manifest)
    pre = m4stag.run_stage(tmp_path, "preflight")
    assert pre["preflight_ok"] == 10 and pre["errors"] == 0
    assert pre["budget"] == {"api_calls": 0}
    dry = m4stag.run_stage(tmp_path, "dryrun")
    assert dry["completed"] == 10 and dry["errors"] == 0
    results = json.loads((tmp_path / "results_dryrun.json").read_text())
    by_arm = {r["job_id"].split(":")[1]: r for r in results}
    assert set(by_arm) == {"baseline", "scaffold"}
    for r in results:
        assert r["outcome"]["end"] in (
            "checkmate",
            "fifty_move_rule",
            "stalemate",
            "insufficient_material",
            "unfinished",
        )
