"""
Reply-time features: claim extraction, python-chess checks, recorded replies.
"""

import pathlib
import sys

import chess
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import m4_runtime.offline as m4offl  # noqa: E402  (blocks the network first)
import m4_runtime.recorded as m4reco  # noqa: E402
import m4_runtime.reply_features as m4repf  # noqa: E402
import m4_runtime.surrogate as m4surr  # noqa: E402


def _reply(prose: str, move: str) -> str:
    return f"THOUGHT: {prose}\n\n```mswea_bash_command\nplay move {move}\n```"


def _features(fen: str, prose: str, move: str) -> dict:
    return m4repf.reply_features(_reply(prose, move), chess.Board(fen))


# #############################################################################
# Claims
# #############################################################################


def test_ke2_only_reply_claim_is_false() -> None:
    # Ke2 blocks the rook's second-rank ray: g2 and h2 are legal for Black.
    f = _features(
        "8/8/8/8/8/8/3R4/4K2k w - - 0 1",
        "Ke2 is safe and leaves Black only Kg1, since g2 and h2 are covered "
        "by the rook on d2.",
        "Ke2",
    )
    exact = [c for c in f["claims"] if c["kind"] == "exact"]
    assert exact == [
        {"kind": "exact", "text": "only Kg1", "squares": ["g1"], "false": True}
    ]
    # The coverage phrase is true of the board before the move.
    covered = [c for c in f["claims"] if c["kind"] == "covered"]
    assert covered[0]["squares"] == ["g2", "h2"] and not covered[0]["false"]
    assert f["reply_claim_made"] == 1 and f["reply_claim_false"] == 1
    assert f["reply_move_is_rook"] == 0 and f["reply_move_gives_check"] == 0


def test_true_exact_and_rank_claims() -> None:
    f = _features(
        "8/8/8/8/1R1K4/8/8/3k4 w - - 0 1",
        "Rb2 cuts off the second rank, so Black's king on d1 can only move to "
        "c1 or e1 and is confined to the first rank.",
        "Rb2",
    )
    kinds = [(c["kind"], c.get("squares", c.get("ranks"))) for c in f["claims"]]
    assert kinds == [("exact", ["c1", "e1"]), ("rank", [1])]
    assert f["reply_claim_false"] == 0 and f["reply_move_is_rook"] == 1


def test_rook_safety_claim_is_false_when_black_can_capture() -> None:
    f = _features(
        "8/8/8/8/8/3R4/4K1k1/8 w - - 0 1",
        "The rook is also out of reach of the king, so it can't be captured.",
        "Rh3",
    )
    assert [c["kind"] for c in f["claims"]] == ["rook_safe", "rook_safe"]
    assert all(c["false"] for c in f["claims"])


def test_sentences_about_alternative_moves_are_skipped() -> None:
    prose = "Rb1+ now fails because Black escapes to e2, so I'll first play Kd3."
    assert m4repf.extract_claims(prose) == []
    assert m4repf.extract_claims("Rg3+ would hang the rook to Kxg3.") == []


def test_purpose_clause_is_not_a_rank_claim() -> None:
    prose = "Rh4 keeps Black's king away and prepares Rh7+ to confine it to the eighth rank."
    assert [c["kind"] for c in m4repf.extract_claims(prose)] == []


def test_false_rank_claim() -> None:
    # Kd7 blocks the rook on g7, so a7 and b7 open for the king on b8.
    f = _features(
        "1k2K3/6R1/8/8/8/8/8/8 w - - 0 1",
        "Kd7 keeps Black boxed on the 8th rank.",
        "Kd7",
    )
    assert f["claims"][0]["kind"] == "rank" and f["claims"][0]["false"]


def test_white_king_after_a_list_is_not_a_listed_square() -> None:
    claims = m4repf.extract_claims(
        "Rh4 cuts off the fourth rank, so Black's king can't reach a4 or b4, "
        "and Kd5 already covers c4, c5 and c6."
    )
    excluded = [c for c in claims if c["kind"] == "excluded"]
    assert excluded[0]["squares"] == ["a4", "b4"]


def test_possible_escape_with_an_illegal_square_is_false() -> None:
    f = _features(
        "8/8/8/8/8/3K4/5k2/1R6 w - - 0 1",
        "Rb2+ checks but Black escapes to e1, f1, g1, f3, g3 or g2.",
        "Rb2+",
    )
    assert f["claims"][0]["kind"] == "possible" and f["claims"][0]["false"]
    assert f["reply_move_gives_check"] == 1


def test_command_parsing_errors() -> None:
    board = chess.Board("8/8/8/8/1R1K4/8/8/3k4 w - - 0 1")
    with pytest.raises(ValueError, match="one command block"):
        m4repf.reply_features("THOUGHT: no command", board)
    with pytest.raises(ValueError, match="Not a move command"):
        m4repf.reply_features(_reply("x", "Rb2").replace("play move", "play show"), board)


# #############################################################################
# Recorded replies
# #############################################################################


def test_recorded_replies_match_the_m2_reply_hashes() -> None:
    data = m4surr.load_dataset(m4offl.M2_DIRECT)
    identities = m4reco.decision_identities(
        m4offl.M2_DIRECT / "experiment_manifest.json"
    )
    assert set(identities) == set(data.decision_ids)
    assert all(set(v) == set(m4reco.IDENTITY_FIELDS) for v in identities.values())
    replies = m4reco.load_replies(m4offl.M1_STORE, identities, data.decision_ids)
    assert len(replies) == 48
    for rec in replies.values():
        board = chess.Board(rec["before_fen"])
        assert board.turn == chess.WHITE
        m4repf.reply_features(rec["reply"], board)
