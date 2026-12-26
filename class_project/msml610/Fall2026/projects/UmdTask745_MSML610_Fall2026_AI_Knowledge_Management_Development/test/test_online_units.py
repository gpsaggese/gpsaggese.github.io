"""
Online units with fakes: fusion, claim splitting, verifier, expansion, abstention.

No key needed.
"""

import json
import re
from types import SimpleNamespace

import jsonschema
import networkx as nx
import pytest

from adrqa.answer import Deps, ask, select_warnings
from adrqa.config import GOLD_DIR, SPECS_DIR, Settings, get_settings
from adrqa.expand import Context, build_context
from adrqa.config import CONFIGS
from adrqa.graph import build_graph
from adrqa.index import (
    HybridIndex,
    bm25_tokens,
    code_chunks,
    readme_chunks,
    reciprocal_rank_fusion,
    record_field_chunks,
)
from adrqa.retrieve import is_design_intent
from adrqa.router import route_with_reason
from adrqa.verify import premise_windows, split_claims, verify_claims


def test_rrf_rewards_agreement():
    scores = reciprocal_rank_fusion([["a", "b", "c"], ["c", "b", "d"]], k=60)
    assert scores["b"] == pytest.approx(2 / 62)
    assert scores["b"] > scores["a"] and scores["c"] > scores["d"]


def test_bm25_tokens_keep_camelcase_whole_and_split():
    tokens = bm25_tokens("AssetIndex a/b/file.java")
    assert {"assetindex", "asset", "index", "file", "java"} <= set(tokens)


def test_code_chunks_cover_large_file_and_keep_small_whole():
    assert len(code_chunks("a/B.java", "class B {}\n")) == 1
    body = "\n".join(
        f"    void m{i}() {{\n        call{i}(one, two, three, four, five, six, seven);\n    }}\n"
        for i in range(120)
    )
    chunks = code_chunks("a/C.java", "class C {\n" + body + "}\n")
    assert len(chunks) > 3
    text = "\n".join(c["text"] for c in chunks)
    assert "m0()" in text and "m119()" in text
    assert all(c["start_line"] <= c["end_line"] for c in chunks)


def test_field_chunks_carry_field_and_title():
    rec = {
        "id": "r",
        "title": "T",
        "fields": {"decision": "D", "rationale": "R", "approach": None},
    }
    chunks = record_field_chunks(rec)
    assert [c["field"] for c in chunks] == ["decision", "rationale"] and chunks[
        0
    ]["title"] == "T"
    assert readme_chunks("# T\nx\n## A\ny\n")[1]["text"] == "## A\ny"


def test_split_claims_keeps_citation_after_full_stop():
    claims = split_claims(
        "It changed. [a, b]\nThe method was removed [c].\n\n- A bullet point. [d]"
    )
    assert claims == [
        {"text": "It changed.", "citations": ["a", "b"]},
        {"text": "The method was removed.", "citations": ["c"]},
        {"text": "A bullet point.", "citations": ["d"]},
    ]


def test_split_claims_does_not_break_on_file_names():
    assert len(split_claims("See AssetIndex.java for this [a].")) == 1


def test_premise_windows_by_kind():
    assert premise_windows("One. Two. Three. Four.", "record") == [
        "One. Two. Three.",
        "Two. Three. Four.",
    ]
    assert premise_windows("One.", "record") == ["One."]
    assert (
        len(premise_windows("\n".join(f"l{i}" for i in range(16)), "code")) == 3
    )


class FakeScorer:
    def __init__(self, value=0.9):
        self.value = value

    def entailment(self, premises, hypothesis):
        return self.value


def blocks():
    return {"a": SimpleNamespace(text="Some source.", kind="record")}


def test_verify_rejects_missing_citation_and_unknown_id():
    claims = [
        {"text": "x", "citations": []},
        {"text": "y", "citations": ["nope"]},
        {"text": "z", "citations": ["a"]},
    ]
    checked = verify_claims(claims, blocks(), FakeScorer(), 0.5, True)
    assert [c["supported"] for c in checked] == [False, False, True]
    assert checked[1]["entailment"] is None


def test_verify_applies_threshold_only_when_asked():
    claim = [{"text": "z", "citations": ["a"]}]
    assert not verify_claims(claim, blocks(), FakeScorer(0.2), 0.5, True)[0][
        "supported"
    ]
    unchecked = verify_claims(claim, blocks(), FakeScorer(0.2), 0.5, False)[0]
    assert unchecked["supported"] and unchecked["entailment"] is None


def test_default_threshold_accepts_atomikos_score_without_relaxing_citations(
    monkeypatch,
):
    """
    The 0.3 default accepts the Atomikos claim (0.3742) but still rejects
    uncited claims and unknown sources.
    """
    monkeypatch.delenv("NLI_THRESHOLD", raising=False)
    threshold = get_settings().nli_threshold
    assert threshold == 0.3
    claims = [
        {"text": "Atomikos explanation", "citations": ["a"]},
        {"text": "Uncited explanation", "citations": []},
        {"text": "Unknown source", "citations": ["missing"]},
    ]
    checked = verify_claims(claims, blocks(), FakeScorer(0.3742), threshold, True)
    assert [c["supported"] for c in checked] == [True, False, False]
    low = verify_claims(claims[:1], blocks(), FakeScorer(0.2), threshold, True)
    assert not low[0]["supported"]


def test_context_fit_drops_code_before_records():
    ctx = Context()
    ctx.add("rec", "record", "word " * 50, 0, "2025-01-01")
    ctx.add("a.java", "code", "word " * 50, 0)
    ctx.fit(max_tokens=60)
    assert list(ctx.blocks) == ["rec"]


def test_design_intent_detection():
    assert is_design_intent(
        "Which components prioritize latency over consistency?"
    )
    assert not is_design_intent("Why was Atomikos removed?")


# A tiny corpus: "new" partly supersedes "old".
def mini():
    records = [
        {
            "id": "old",
            "title": "Old",
            "date": "2025-01-01",
            "path": "old",
            "status": None,
            "fields": {
                "decision": "Keep the interface.",
                "rationale": "Stability matters.",
                "approach": "The interface won't change.",
            },
            "references": [],
            "supersedes": [],
            "missing_fields": [],
        },
        {
            "id": "new",
            "title": "New",
            "date": "2026-01-01",
            "path": "new",
            "status": None,
            "fields": {
                "decision": "Change the interface.",
                "rationale": "Tenants collide.",
                "approach": "Add a parameter.",
            },
            "references": ["old"],
            "supersedes": [
                {
                    "target": "old",
                    "scope": "partial",
                    "statement": "the interface won't change",
                }
            ],
            "missing_fields": [],
        },
        {
            "id": "gone",
            "title": "Gone",
            "date": "2024-01-01",
            "path": "gone",
            "status": None,
            "fields": {
                "decision": "Remove proxy.",
                "rationale": "Too much upkeep.",
                "approach": None,
            },
            "references": [],
            "supersedes": [],
            "missing_fields": ["approach"],
        },
    ]
    links = [
        {
            "record_id": "old",
            "file_id": "src/Thing.java",
            "signal": "explicit_class",
        }
    ]
    graph = build_graph(records, links)
    scores = {
        r["id"]: {
            "record_id": r["id"],
            "stale": 20.0,
            "churn_code": 20,
            "dead_identifiers": [],
        }
        for r in records
    }
    scores["gone"] = {
        "record_id": "gone",
        "stale": None,
        "churn_code": None,
        "dead_identifiers": ["proxy-module"],
    }
    chunks = {
        "readme": [],
        "code": code_chunks(
            "src/Thing.java", "class Thing { void findById() {} }"
        ),
        "record_fields": [c for r in records for c in record_field_chunks(r)],
        "record_whole": [
            {
                "chunk_id": f"{r['id']}#whole#0",
                "source_id": r["id"],
                "source_type": "record",
                "field": "whole",
                "title": r["title"],
                "start_line": 1,
                "end_line": 1,
                "text": str(r["fields"]),
            }
            for r in records
        ],
    }
    return records, graph, scores, HybridIndex(chunks)


class FakeChat:
    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def complete(self, messages):
        self.calls.append(messages)
        return self.reply


def deps(reply, score=0.9):
    records, graph, scores, index = mini()
    settings = Settings(None, "fake", "fake", 15, 0.5)
    return Deps(
        settings,
        graph,
        {r["id"]: r for r in records},
        scores,
        index,
        None,
        FakeChat(reply),
        FakeScorer(score),
    )


def test_expansion_adds_newer_record_note_and_warning():
    d = deps("x")
    hits = [(d.index.by_id["old#approach#0"], 1.0)]
    ctx = build_context(
        "q",
        "adr",
        hits,
        CONFIGS["B3"],
        d.graph,
        d.records,
        d.scores,
        d.index,
        None,
        15,
    )
    assert {"old", "new"} <= set(ctx.blocks)
    assert "replaces this statement in old" in ctx.blocks["old"].text
    assert "replaces this statement in old" in ctx.blocks["new"].text
    assert any(
        w["kind"] == "superseded_statement" and w["record_id"] == "old"
        for w in ctx.warnings
    )
    # Partial: the older record stays in the context.
    assert "The interface won't change." in ctx.blocks["old"].text


def test_expansion_off_below_b3():
    d = deps("x")
    hits = [(d.index.by_id["old#approach#0"], 1.0)]
    ctx = build_context(
        "q",
        "adr",
        hits,
        CONFIGS["B2"],
        d.graph,
        d.records,
        d.scores,
        d.index,
        None,
        15,
    )
    assert "new" not in ctx.blocks and not ctx.warnings
    assert "src/Thing.java" in ctx.blocks


def test_b4_abstains_when_nothing_is_supported():
    result = ask(
        "Why keep the interface?",
        "B4",
        deps("Because stability. [old]", score=0.1),
    )
    assert result["outcome"] == "abstained" and result["text"].startswith(
        "No recorded rationale found."
    )
    assert "Sources checked:" in result["text"]


def test_b3_keeps_the_same_answer_b4_rejects():
    result = ask(
        "Why keep the interface?",
        "B3",
        deps("Because stability. [old]", score=0.1),
    )
    assert (
        result["outcome"] == "answered"
        and result["claims"][0]["entailment"] is None
    )


def test_llm_abstention_token_is_respected_in_every_config():
    for config in CONFIGS:
        assert (
            ask(
                "Why was Kafka rejected?", config, deps("NO_RECORDED_RATIONALE")
            )["outcome"]
            == "abstained"
        )


def test_b4_removes_unsupported_sentence_and_says_so():
    d = deps("Good claim. [old] Bad claim. [nope]")
    result = ask("Why keep the interface?", "B4", d)
    assert result["outcome"] == "answered" and "Bad claim" not in result["text"]
    assert "1 unsupported sentence removed" in result["text"]


def test_warnings_cover_cited_records_and_replaced_statements():
    result = ask("Why keep the interface?", "B4", deps("Good claim. [new]"))
    assert {
        w["kind"] for w in result["warnings"] if w["record_id"] == "new"
    } == {"stale_score"}
    assert [
        w["kind"] for w in result["warnings"] if w["record_id"] == "old"
    ] == ["superseded_statement"]


def test_uncited_record_warns_only_if_a_retrieved_passage_names_the_dead_identifier():
    dead = {
        "record_id": "r",
        "kind": "dead_identifier",
        "identifier": "GoneType",
        "detail": "x",
    }
    stale = {"record_id": "r", "kind": "stale_score", "detail": "x"}
    naming = [({"source_id": "r", "text": "Uses GoneType here."}, 1.0)]
    silent = [({"source_id": "r", "text": "Something else."}, 1.0)]
    assert select_warnings([dead, stale], set(), naming) == [dead]
    assert select_warnings([dead, stale], set(), silent) == []
    assert select_warnings([dead, stale], {"r"}, silent) == [dead, stale]
    # A lower-ranked record's passage doesn't count.
    other_first = [({"source_id": "other", "text": "Top hit."}, 2.0)] + naming
    assert select_warnings([dead, stale], set(), other_first) == []


def test_short_lead_in_stays_with_the_next_claim():
    claims = split_claims("Yes. It changed. [a]\nIt is new. [b]")
    assert (
        claims[0] == {"text": "It changed.", "citations": ["a"], "lead": "Yes."}
        and "lead" not in claims[1]
    )
    result = ask("Why keep the interface?", "B4", deps("Yes. Good claim. [old]"))
    assert (
        result["text"].startswith("Yes. Good claim.")
        and "removed" not in result["text"]
    )


def test_graph_route_needs_no_llm():
    d = deps("should not be used")
    result = ask("Which decisions govern src/Thing.java?", "B3", d)
    assert (
        result["route"] == "graph"
        and result["sources_checked"] == ["old"]
        and result["claims"] == []
    )
    assert d.chat.calls == []


def test_answer_matches_spec_schema():
    model = (SPECS_DIR / "02-data-model.md").read_text(encoding="utf-8")
    schema = next(
        s
        for s in map(json.loads, re.findall(r"```json\n(.*?)```", model, re.S))
        if s["title"] == "Answer"
    )
    jsonschema.validate(
        ask("Why keep the interface?", "B4", deps("Good claim. [old]")), schema
    )
    jsonschema.validate(
        ask("Why keep the interface?", "B0", deps("NO_RECORDED_RATIONALE")),
        schema,
    )


def test_router_matches_gold_and_only_s1_needs_the_llm():
    """
    S1 matches no rule.

    A fake LLM that always says "adr" used to hide that, so count its calls.
    """
    links = json.loads((GOLD_DIR / "linking.json").read_text(encoding="utf-8"))[
        "records"
    ]
    graph = nx.MultiDiGraph()
    for paths in links.values():
        for p in paths:
            graph.add_node(p, kind="file")
    graph.add_node(
        "data-protocols/dsp/dsp-virtual/dsp-2025-virtual/x/A.java", kind="file"
    )
    chat = FakeChat("adr")
    fallbacks = []
    for q in json.loads((GOLD_DIR / "qa.json").read_text(encoding="utf-8"))[
        "items"
    ]:
        chosen, reason = route_with_reason(q["question"], graph, chat)
        assert chosen == q["route"], q["id"]
        if reason["how"] == "fallback":
            fallbacks.append(q["id"])
    assert fallbacks == ["S1"] and len(chat.calls) == 1


def test_route_reason_names_the_rule_and_the_words():
    graph = nx.MultiDiGraph()
    assert route_with_reason("Why was it removed?", graph)[1] == {
        "how": "rule",
        "rule": "asks about reasons or decisions",
        "matched": ["Why"],
    }
    assert route_with_reason("Does it change?", graph)[1]["how"] == "default"
    chosen, reason = route_with_reason(
        "Does it change?", graph, FakeChat("code")
    )
    assert (chosen, reason["how"], reason["llm_reply"]) == (
        "code",
        "fallback",
        "code",
    )


def test_search_detail_reports_both_ranks_and_boost():
    d = deps("x")
    detail = []
    d.index.search(
        "Stability matters interface",
        ("record_fields",),
        3,
        boost={"rationale": 1.2},
        detail=detail,
    )
    call = detail[0]
    assert call["sets"] == ["record_fields"] and call["vectors"] is False
    assert all(
        h["vector_rank"] is None and h["keyword_rank"] for h in call["hits"]
    )
    assert any(h["boosted"] for h in call["hits"] if h["field"] == "rationale")


def test_trace_covers_every_stage():
    result = ask("Why keep the interface?", "B3", deps("Good claim. [old]"))
    t = result["trace"]
    assert t["route"]["how"] == "rule" and t["route"]["value"] == "adr"
    assert (
        t["retrieve"]["calls"][0]["hits"]
        and t["retrieve"]["mode"] == "keyword only"
    )
    steps = {e["step"] for e in t["expand"]["log"]}
    assert {"retrieved", "superseded_by", "supersede_note"} <= steps
    assert t["expand"]["tokens"]["after"] <= t["expand"]["tokens"]["limit"]
    assert (
        "[old]" in t["answer"]["context"]
        and t["answer"]["raw"] == "Good claim. [old]"
    )
    assert (
        t["verify"]["enabled"] is False and t["config"]["decision_aware"] is True
    )


def test_trace_for_b0_says_there_is_no_router_and_graph_route_has_its_own_trace():
    assert (
        ask("Why keep the interface?", "B0", deps("Good claim. [old]"))["trace"][
            "route"
        ]["how"]
        == "off"
    )
    t = ask("Which decisions govern src/Thing.java?", "B3", deps("x"))["trace"]
    assert (
        t["graph"]
        == {
            "lookup": "governing_records",
            "entities": {"path": "src/Thing.java"},
            "path": "src/Thing.java",
            "records": ["old"],
        }
        and "retrieve" not in t
    )


def test_verifier_keeps_the_best_passage_as_evidence():
    class Scorer:
        def best(self, premises, hypothesis):
            return 0.8, len(premises) - 1

    # Use four sentences to exercise overlapping evidence windows.
    block = SimpleNamespace(
        text="First sentence. Second sentence. Third sentence. Fourth sentence.",
        kind="record",
    )
    claim = verify_claims(
        [{"text": "x", "citations": ["a"]}], {"a": block}, Scorer(), 0.5, True
    )[0]
    assert claim["entailment"] == 0.8 and claim["evidence_source"] == "a"
    assert (
        claim["evidence"] == "Second sentence. Third sentence. Fourth sentence."
    )
