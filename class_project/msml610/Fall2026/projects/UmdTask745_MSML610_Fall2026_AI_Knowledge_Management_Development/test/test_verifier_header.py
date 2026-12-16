"""
The verifier also checks sentences against what the model was shown about a record: its title and date.

The header is added as extra passages, never prefixed to the existing ones. A prefix lowered some scores on the
real evaluation (M2 and D1 lost sentences they used to keep), and extra passages can only raise the best score.
"""

from types import SimpleNamespace

from adrqa.answer import ask
from adrqa.expand import Block
from adrqa.verify import premise_windows, verify_claims
from test_online_units import deps

HEADER = (
    "Decision record: Remove the Atomikos transaction extension (2026-09-24)."
)


class Capturing:
    """
    Records the passages it was given.

    A sentence is 'supported' only if some passage has the date.
    """

    def __init__(self):
        self.seen = []

    def best(self, premises, hypothesis):
        self.seen.append(list(premises))
        hits = [i for i, p in enumerate(premises) if "2026-09-24" in p]
        return (0.95, hits[0]) if hits else (0.05, 0)


def block(title="Remove the Atomikos transaction extension", date="2026-09-24"):
    return Block(
        "rec",
        "record",
        0,
        date,
        parts=["The extension will be removed. Nothing else changes."],
        title=title,
    )


def test_header_names_the_record_and_its_date():
    assert block().header == HEADER
    assert Block("a.java", "code", 0).header == ""
    assert Block("rec", "record", 0, "2026-09-24").header == "", (
        "no title, no header"
    )


def test_a_sentence_that_depends_on_the_date_can_now_be_supported():
    claim = {
        "text": "The decision of 2026-09-24 removes the extension.",
        "citations": ["rec"],
    }
    out = verify_claims([claim], {"rec": block()}, Capturing(), 0.5, True)[0]
    assert out["supported"] and out["entailment"] == 0.95
    assert out["evidence"].startswith(HEADER)


def test_the_original_passages_are_kept_untouched_and_the_header_is_added_after_them():
    scorer = Capturing()
    b = block()
    verify_claims(
        [{"text": "x", "citations": ["rec"]}], {"rec": b}, scorer, 0.5, True
    )
    seen = scorer.seen[0]
    originals = premise_windows(b.text, b.kind)
    assert seen[: len(originals)] == originals, (
        "the existing passages must be exactly as before"
    )
    assert seen[len(originals) :] == [HEADER, f"{HEADER} {originals[0]}"]


def test_adding_the_header_can_never_lower_a_score():
    """
    A scorer that returns the best of its passages: more passages can only help.
    """

    class Longest:
        def best(self, premises, hypothesis):
            scores = [
                min(1.0, len(set(hypothesis.split()) & set(p.split())) / 5)
                for p in premises
            ]
            top = max(range(len(scores)), key=scores.__getitem__)
            return scores[top], top

    # Check unrelated evidence independently of the header match.
    b = block()
    claim = {
        "text": "The extension will be removed. Nothing changes.",
        "citations": ["rec"],
    }
    with_header = verify_claims([claim], {"rec": b}, Longest(), 0.5, True)[0][
        "entailment"
    ]
    without = verify_claims(
        [claim],
        {"rec": Block("rec", "record", 0, "2026-09-24", parts=b.parts)},
        Longest(),
        0.5,
        True,
    )[0]["entailment"]
    assert with_header >= without


def test_code_and_blocks_without_a_header_are_unchanged():
    scorer = Capturing()
    code = SimpleNamespace(text="void run() {}", kind="code")
    verify_claims(
        [{"text": "x", "citations": ["a.java"]}],
        {"a.java": code},
        scorer,
        0.5,
        True,
    )
    assert scorer.seen[0] == ["void run() {}"]


def test_a_wrong_date_is_still_unsupported():
    claim = {
        "text": "The decision of 2019-01-01 removes the extension.",
        "citations": ["rec"],
    }
    assert not verify_claims(
        [claim], {"rec": block(date="2025-05-05")}, Capturing(), 0.5, True
    )[0]["supported"]


def test_contexts_built_by_ask_know_their_titles():
    d = deps("Good claim. [old]")
    d.scorer = Capturing()
    ask("Why keep the interface?", "B4", d)
    assert any(
        p.startswith("Decision record: Old (2025-01-01).")
        for p in d.scorer.seen[0]
    )
