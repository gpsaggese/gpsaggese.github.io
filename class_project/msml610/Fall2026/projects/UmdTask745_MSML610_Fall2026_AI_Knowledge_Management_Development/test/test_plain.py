"""
The glossary, the plain-words rewrite and its guard, and the plain-language warnings.

No key needed.
"""

from adrqa.answer import ask
from adrqa.plain import (
    PLAIN_PROMPT,
    find_terms,
    load_glossary,
    novel_tokens,
    plain_summary,
)
from adrqa.staleness import is_removal_decision, warnings_for
from test_online_units import FakeChat, deps


def terms():
    return load_glossary()["terms"]


# ---- the glossary file -----------------------------------------------------------------------------------
def test_glossary_is_valid_and_honest_about_being_unreviewed():
    g = load_glossary()
    assert g["reviewed"] is False and "Nobody" in g["note"]
    names = [t["term"].lower() for t in g["terms"]]
    assert len(names) == len(set(names)) and len(names) >= 30
    words = [w.lower() for t in g["terms"] for w in [t["term"], *t["aliases"]]]
    assert len(words) == len(set(words)), "a word maps to two terms"
    for t in g["terms"]:
        assert 20 <= len(t["short"]) <= 200 and t["short"].endswith("."), t[
            "term"
        ]


# ---- finding terms ---------------------------------------------------------------------------------------
def found(text):
    return {t["term"] for t in find_terms(text, terms())}


def test_acronyms_match_exactly_and_never_inside_words():
    assert {"SPI", "XA", "JTA"} <= found("The SPIs support XA through JTA.")
    assert "SPI" not in found("This is the spirit of it, in spite of the rest")
    assert "SPI" not in found("spi/control-plane-spi is a path")
    assert "XA" not in found("the maxArea setting")


def test_ordinary_terms_ignore_case_and_use_aliases():
    assert {"dataspace profile", "supersede", "deprecate"} <= found(
        "The Dataspace Profile Context was superseded and deprecated."
    )
    assert "Atomikos" in found("atomikos was removed")


# ---- the guard -------------------------------------------------------------------------------------------
def test_guard_accepts_a_faithful_rewrite():
    sentences = [
        "Adopters can use XA transactions by providing their own implementation of the unchanged SPIs."
    ]
    text = "Short answer: Yes. They can write their own implementation, because the SPIs did not change."
    assert (
        novel_tokens(
            text,
            " ".join(sentences) + " Why can adopters still use XA transactions?",
        )
        == []
    )


def test_guard_flags_invented_numbers_acronyms_and_names():
    allowed = "The extension was removed. Adopters can provide their own implementation."
    bad = novel_tokens(
        "The extension was removed in 2024 because of Kafka and a JVM bug.",
        allowed,
    )
    assert {"2024", "Kafka", "JVM"} <= set(bad)


def test_guard_ignores_labels_and_sentence_starts():
    assert (
        novel_tokens(
            "Why: Removing it saves effort.\nWhat it means: Nothing else changes.",
            "removing it saves effort nothing else changes",
        )
        == []
    )


# ---- the rewrite -----------------------------------------------------------------------------------------
def test_plain_summary_sends_only_the_sentences_and_the_definitions_that_apply():
    chat = FakeChat("Short answer: They can write their own.")
    out = plain_summary(
        "Why can adopters still use XA?",
        ["Adopters can implement the SPIs."],
        chat,
    )
    system, user = chat.calls[0][0]["content"], chat.calls[0][1]["content"]
    assert system == PLAIN_PROMPT and "ONLY the facts in the sentences" in system
    assert "- Adopters can implement the SPIs." in user
    assert (
        "- SPI: Service provider interface" in user
        and "- XA: A standard for committing" in user
    )
    assert "Atomikos:" not in user, "a definition for a term that isn't there"
    assert out["terms"] == ["SPI", "XA"] and out["novel"] == []


def test_plain_summary_flags_what_it_made_up():
    out = plain_summary(
        "Why?",
        ["It was removed."],
        FakeChat("It was removed because of Kafka in 2024."),
    )
    assert {"Kafka", "2024"} <= set(out["novel"])


def test_plain_summary_does_nothing_without_sentences():
    chat = FakeChat("x")
    assert plain_summary("Why?", [], chat) is None and chat.calls == []


# ---- through ask() ---------------------------------------------------------------------------------------
def test_ask_is_unchanged_unless_plain_is_requested():
    d = deps("Good claim. [old]")
    result = ask("Why keep the interface?", "B4", d)
    assert (
        "plain" not in result
        and "plain" not in result["trace"]
        and len(d.chat.calls) == 1
    )


def test_plain_uses_only_sentences_that_passed_the_checks():
    d = deps("Good claim. [old] Bad claim. [nope]")
    d.chat.reply = "Good claim. [old] Bad claim. [nope]"
    replies = iter(
        ["Good claim. [old] Bad claim. [nope]", "Short answer: good."]
    )
    d.chat.complete = lambda messages: (
        d.chat.calls.append(messages) or next(replies)
    )
    result = ask("Why keep the interface?", "B4", d, plain=True)
    sent = d.chat.calls[-1][1]["content"]
    assert "Good claim" in sent and "Bad claim" not in sent
    assert result["plain"]["text"] == "Short answer: good." and result["trace"][
        "plain"
    ]["sentences"] == ["Good claim."]


def test_plain_is_skipped_for_abstentions_and_graph_answers():
    assert "plain" not in ask(
        "Why keep the interface?",
        "B4",
        deps("NO_RECORDED_RATIONALE"),
        plain=True,
    )
    d = deps("x")
    assert (
        "plain"
        not in ask("Which decisions govern src/Thing.java?", "B3", d, plain=True)
        and d.chat.calls == []
    )


# ---- warnings in plain words -----------------------------------------------------------------------------
REMOVAL = {
    "fields": {
        "decision": "The `transaction-atomikos` extension will be removed from the codebase."
    }
}
OTHER = {
    "fields": {
        "decision": "We will enable the connector to run workloads for multiple participants."
    }
}


def test_removal_decisions_are_recognised():
    assert is_removal_decision(REMOVAL) and is_removal_decision(
        {"fields": {"decision": "We will deprecate the proxy."}}
    )
    assert is_removal_decision(
        {"fields": {"decision": "We will stop publishing DAPS."}}
    )
    assert (
        not is_removal_decision(OTHER)
        and not is_removal_decision(None)
        and not is_removal_decision({"fields": {"decision": None}})
    )


def score(**kw):
    return {
        "record_id": "r",
        "stale": 20.0,
        "churn_code": 20,
        "dead_identifiers": ["Gone"],
        **kw,
    }


def test_a_vanished_name_is_expected_for_a_removal_and_a_question_otherwise():
    plain = lambda rec: next(
        w["plain"]
        for w in warnings_for(score(stale=1.0), 15, rec)
        if w["kind"] == "dead_identifier"
    )
    assert "expected: it shows the decision was carried out" in plain(REMOVAL)
    assert "may be out of date" in plain(OTHER) and "carried out" not in plain(
        OTHER
    )


def test_every_warning_kind_has_a_plain_sentence():
    kinds = {
        w["kind"]: w
        for w in warnings_for(score(), 15, OTHER)
        + warnings_for(score(stale=None, churn_code=None), 15, REMOVAL)
    }
    assert set(kinds) == {"stale_score", "dead_identifier", "no_linked_code"}
    assert all(len(w["plain"]) > 40 for w in kinds.values())
    assert (
        "20 commits" in kinds["stale_score"]["plain"]
        and "expected" in kinds["no_linked_code"]["plain"]
    )


def test_the_replaced_statement_warning_names_the_newer_decision():
    result = ask("Why keep the interface?", "B3", deps("Good claim. [old]"))
    w = next(
        x
        for x in result["trace"]["expand"]["warnings"]
        if x["kind"] == "superseded_statement"
    )
    assert "“New”" in w["plain"] and "trust the newer decision" in w["plain"]
