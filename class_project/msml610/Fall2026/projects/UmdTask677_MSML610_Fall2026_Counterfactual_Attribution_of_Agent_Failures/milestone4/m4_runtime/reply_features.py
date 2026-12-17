"""
Reply-time features: computed after a reply is generated, before it runs.

Inputs are the reply text and the board before the move, nothing else: no
tablebase value, no outcome, no later board. The move features come from the
reply's own command. The claim features come from fixed text patterns about
Black's replies to the chosen move; python-chess checks each claim on the
board after the move (Black to move).

Claim kinds and when a claim counts as false:
- `exact`: the listed squares are all of Black's legal king moves; false if the
  set differs
- `possible`: the listed squares are legal escapes; false if one is not legal
- `excluded`: Black cannot go to the listed squares; false if one is legal
- `rank`: all of Black's legal moves stay on the named rank(s); false otherwise
- `rook_safe`: Black cannot capture the White rook; false if it can
- `covered`: White attacks the listed squares (Black king removed, so rook
  rays pass through it); false only if false on both the board before and the
  board after the move, because replies use this phrasing for either board

Sentences with "would", "fail(s)" or "if" describe alternative moves and are
skipped. Purpose clauses ("to confine ...") are not rank claims.

Import as:

import m4_runtime.reply_features as m4repf
"""

import logging
import re
from typing import Any, Dict, List, Optional, Set, Tuple

import chess

_LOG = logging.getLogger(__name__)

# Feature columns added by this module, in this order.
FEATURE_NAMES = [
    "reply_move_is_rook",
    "reply_move_gives_check",
    "reply_claim_made",
    "reply_claim_false",
]

# #############################################################################
# Patterns
# #############################################################################

# One square, with an optional king prefix, e.g. `g1` or `Kg1`.
_SQ = r"\bK?[a-h][1-8]\b"
# A later list item; a `K` square followed by a verb is a piece, not an item,
# e.g. "a4 or b4, and Kd5 already covers c4".
_SQ_NEXT = (
    r"\b(?:K(?![a-h][1-8]\b\s+(?:already\s+)?(?:covers?|controls?|guards?|"
    r"takes?|keeps?|blocks?)\b))?[a-h][1-8]\b"
)
# Separators inside a list: commas, "or", "and", slashes.
_SEP = r"(?:\s*,\s*(?:or\s+|and\s+)?|\s+or\s+|\s+and\s+|\s*/\s*)"
_LIST = rf"(?P<squares>{_SQ}(?:{_SEP}{_SQ_NEXT})*)"
# Words allowed between "only" and the list, e.g. "only the legal reply is".
_FILLER = (
    r"(?:\s+(?:the|legal|king|move|moves|reply|replies|square|squares|escape|"
    r"escapes|is|are|to|go|step|retreat|black|black's))*"
)
_RANK_WORDS = {
    "first": 1,
    "1st": 1,
    "second": 2,
    "2nd": 2,
    "third": 3,
    "3rd": 3,
    "fourth": 4,
    "4th": 4,
    "fifth": 5,
    "5th": 5,
    "sixth": 6,
    "6th": 6,
    "seventh": 7,
    "7th": 7,
    "eighth": 8,
    "8th": 8,
}
_RANK_PHRASE = (
    r"(?:(?:the\s+)?(?P<word>" + "|".join(_RANK_WORDS) + r")\s+rank"
    r"|ranks?\s+(?P<r1>[1-8])(?:\s+and\s+(?P<r2>[1-8]))?)"
)
_CANNOT = r"(?:cannot|can't|can\s+not)"
# (kind, pattern); matched case-insensitively against each kept sentence.
PATTERNS: List[Tuple[str, str]] = [
    ("exact", rf"\bonly{_FILLER}\s+{_LIST}"),
    ("exact", rf"\bmust\s+(?:step|move|go|retreat)\s+to\s+{_LIST}"),
    ("exact", rf"\blimited\s+to\s+{_LIST}"),
    (
        "exact",
        rf"\bforces?\s+(?:black's\s+king|black|the\s+king)\s+"
        rf"(?:toward|towards|to)\s+{_LIST}",
    ),
    ("possible", rf"\bescapes?\s+(?:to|on)\s+{_LIST}"),
    ("possible", rf"\bcan\s+(?:still\s+)?(?:go|move|step)\s+to\s+{_LIST}"),
    (
        "excluded",
        rf"\b{_CANNOT}\s+(?:go|move|reach|step|escape)\s+(?:to\s+)?{_LIST}",
    ),
    (
        "covered",
        r"\b(?:covers?|covering|controls?|controlling|guards?|guarding|"
        r"cuts?\s+off|cutting\s+off|takes?(?:\s+away)?|taking(?:\s+away)?)"
        rf"\s+(?:the\s+)?{_LIST}",
    ),
    (
        "covered",
        rf"{_LIST}\s+(?:(?:is|are)\s+)?(?:already\s+)?"
        r"(?:covered|controlled|guarded|attacked)\b",
    ),
    (
        "rank",
        r"(?<!\bto\s)\b(?:confin\w*|boxed|keeps?\s+(?:it|black|black's\s+king|"
        rf"the\s+king))\s+(?:[\w']+\s+){{0,3}}?(?:on|to)\s+{_RANK_PHRASE}",
    ),
    (
        "rook_safe",
        r"\b(?:rook|R[a-h][1-8])\s+(?:is|remains|stays)\s+(?:also\s+|still\s+)?"
        r"(?:safe|protected|defended|guarded|out\s+of\s+reach)",
    ),
    ("rook_safe", r"\bkeep(?:s|ing)?\s+(?:the|my)\s+rook\s+safe"),
    (
        "rook_safe",
        r"\b(?:defends?|protects?|defending|protecting)\s+(?:the|my)\s+rook",
    ),
    ("rook_safe", rf"\b{_CANNOT}\s+(?:capture|take)\b"),
    ("rook_safe", rf"\b{_CANNOT}\s+be\s+(?:captured|taken)"),
]
_COMPILED = [(kind, re.compile(pat, re.IGNORECASE)) for kind, pat in PATTERNS]
# A sentence about an alternative move, not the chosen one.
_HYPOTHETICAL = re.compile(r"\b(?:would|fails?|if)\b", re.IGNORECASE)
_COMMAND = re.compile(r"```mswea_bash_command\s*\n(.*?)\n```", re.DOTALL)


# #############################################################################
# Text
# #############################################################################


def reply_prose(reply: str) -> str:
    """
    Return the reply's prose: no command block, no `THOUGHT:` prefix.

    :param reply: full reply text
    :return: prose with curly apostrophes made straight
    """
    prose = reply.split("```")[0].replace("’", "'").strip()
    prose = re.sub(r"^THOUGHT:\s*", "", prose)
    return prose


def reply_command(reply: str) -> str:
    """
    Return the single command in the reply's command block.

    :param reply: full reply text
    :return: command, e.g. `play move Ke2`
    """
    commands = _COMMAND.findall(reply)
    if len(commands) != 1:
        raise ValueError(f"Expected one command block, found {len(commands)}")
    return commands[0].strip()


def _sentences(prose: str) -> List[str]:
    """
    Split prose into sentences at `.`, `!` or `?` followed by whitespace.
    """
    return [s for s in re.split(r"(?<=[.!?])\s+", prose) if s]


def _squares(text: str) -> List[str]:
    """
    Extract square names from a matched list, dropping a `K` prefix.
    """
    return [m.lower() for m in re.findall(r"[a-h][1-8]", text, re.IGNORECASE)]


def _ranks(match: "re.Match[str]") -> List[int]:
    """
    Extract the rank numbers of a `rank` claim.
    """
    word = match.group("word")
    if word:
        return [_RANK_WORDS[word.lower()]]
    return [int(r) for r in (match.group("r1"), match.group("r2")) if r]


def extract_claims(prose: str) -> List[Dict[str, Any]]:
    """
    Find the claims about Black's replies in the reply's prose.

    :param prose: output of `reply_prose()`
    :return: claims in text order, each with `kind`, `text` and `squares` or
        `ranks`
    """
    claims = []
    for sentence in _sentences(prose):
        if _HYPOTHETICAL.search(sentence):
            continue
        found = []
        for kind, regex in _COMPILED:
            for match in regex.finditer(sentence):
                claim: Dict[str, Any] = {"kind": kind, "text": match.group(0)}
                if kind == "rank":
                    claim["ranks"] = _ranks(match)
                elif kind != "rook_safe":
                    claim["squares"] = _squares(match.group("squares"))
                found.append((match.start(), claim))
        claims.extend(c for _, c in sorted(found, key=lambda x: x[0]))
    return claims


# #############################################################################
# Checks
# #############################################################################


def _black_destinations(after: chess.Board) -> Set[str]:
    """
    Return the squares Black's legal moves go to.
    """
    return {chess.square_name(m.to_square) for m in after.legal_moves}


def _white_attacks(board: chess.Board, square: str) -> bool:
    """
    Tell whether a White piece attacks `square` with the Black king removed.
    """
    probe = board.copy(stack=False)
    king = probe.king(chess.BLACK)
    if king is not None:
        probe.remove_piece_at(king)
    attacked = bool(probe.attackers(chess.WHITE, chess.parse_square(square)))
    return attacked


def claim_is_false(
    claim: Dict[str, Any], before: chess.Board, after: chess.Board
) -> bool:
    """
    Check one claim with python-chess.

    :param claim: claim from `extract_claims()`
    :param before: board before White's move
    :param after: board after White's move, Black to move
    :return: True if the board contradicts the claim
    """
    kind = claim["kind"]
    legal = _black_destinations(after)
    if kind == "exact":
        false = set(claim["squares"]) != legal
    elif kind == "possible":
        false = any(s not in legal for s in claim["squares"])
    elif kind == "excluded":
        false = any(s in legal for s in claim["squares"])
    elif kind == "rank":
        false = any(int(s[1]) not in claim["ranks"] for s in legal)
    elif kind == "rook_safe":
        rooks = after.pieces(chess.ROOK, chess.WHITE)
        false = not rooks or any(m.to_square in rooks for m in after.legal_moves)
    elif kind == "covered":
        false = any(
            not _white_attacks(after, s) and not _white_attacks(before, s)
            for s in claim["squares"]
        )
    else:
        raise ValueError(f"Unknown claim kind '{kind}'")
    return false


# #############################################################################
# Features
# #############################################################################


def reply_features(reply: str, before: chess.Board) -> Dict[str, Any]:
    """
    Compute the reply-time features of one decision.

    :param reply: full reply text
    :param before: board before the move, White to move
    :return: `FEATURE_NAMES` values (0 or 1), the parsed move in SAN and the
        checked claims
    """
    if before.turn != chess.WHITE:
        raise ValueError("Expected White to move")
    command = reply_command(reply)
    prefix = "play move "
    if not command.startswith(prefix):
        raise ValueError(f"Not a move command '{command}'")
    move = before.parse_san(command[len(prefix) :])
    after = before.copy(stack=False)
    after.push(move)
    claims = extract_claims(reply_prose(reply))
    for claim in claims:
        claim["false"] = claim_is_false(claim, before, after)
    piece: Optional[chess.Piece] = before.piece_at(move.from_square)
    is_rook = piece is not None and piece.piece_type == chess.ROOK
    features: Dict[str, Any] = {
        "reply_move_is_rook": int(is_rook),
        "reply_move_gives_check": int(before.gives_check(move)),
        "reply_claim_made": int(bool(claims)),
        "reply_claim_false": int(any(c["false"] for c in claims)),
        "move_san": before.san(move),
        "claims": claims,
    }
    _LOG.debug("Move %s: %s claims", features["move_san"], len(claims))
    return features
