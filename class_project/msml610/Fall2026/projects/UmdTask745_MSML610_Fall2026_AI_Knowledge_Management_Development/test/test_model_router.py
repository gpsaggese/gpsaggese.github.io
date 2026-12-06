import json
from types import SimpleNamespace

import networkx as nx

from adrqa.config import GOLD_DIR
from adrqa.graph_lookups import run_lookup
from adrqa.model_router import GRAPH_LOOKUPS, find_records, plan_route

OLD, NEW, CFG = (
    "2024-01-01-old-thing",
    "2025-01-01-new-thing",
    "2025-01-01-new-thing-config",
)
FILE = "mod/src/main/java/Thing.java"


def world():
    g = nx.MultiDiGraph()
    for r in (OLD, NEW, CFG):
        g.add_node(r, kind="record")
    g.add_node(FILE, kind="file")
    g.add_edge(OLD, FILE, kind="governs", signal="explicit_class")
    g.add_edge(
        NEW,
        OLD,
        kind="supersedes",
        scope="partial",
        statement="it never changes",
    )
    g.add_edge(CFG, NEW, kind="references")
    records = {
        OLD: {"id": OLD, "title": "Old Thing", "date": "2024-01-01"},
        NEW: {"id": NEW, "title": "New Thing", "date": "2025-01-01"},
        CFG: {"id": CFG, "title": "New Thing Config", "date": "2025-01-01"},
    }
    scores = {
        OLD: {"record_id": OLD, "stale": 20.0, "churn_code": 20},
        NEW: {"record_id": NEW, "stale": None, "churn_code": None},
        CFG: {"record_id": CFG, "stale": 1.0, "churn_code": 1},
    }
    return g, records, scores


class Chat:
    def __init__(self, reply):
        self.reply, self.calls = reply, 0

    def complete(self, messages):
        self.calls += 1
        if isinstance(self.reply, Exception):
            raise self.reply
        return (
            self.reply if isinstance(self.reply, str) else json.dumps(self.reply)
        )


def plan(question, reply, mode="model"):
    g, records, _ = world()
    return plan_route(question, g, records, Chat(reply), mode)


def test_find_records_by_id_title_and_date_and_longest_name_wins():
    _, records, _ = world()
    assert find_records("what replaced Old Thing?", records) == [OLD]
    assert find_records("see 2024-01-01 and the new thing config", records) == [
        OLD,
        CFG,
    ]
    assert find_records("the New Thing record", records) == [NEW]


def test_model_picks_graph_lookup_without_any_govern_verb():
    route, reason = plan(
        "What was decided about mod/src/main/java/Thing.java?",
        {
            "route": "graph",
            "lookup": "governing_records",
            "path": FILE,
            "reason": "asks about a file's decisions",
        },
    )
    assert route == "graph" and reason["how"] == "model"
    assert reason["lookup"] == "governing_records" and reason["entities"] == {
        "path": FILE
    }


def test_model_cannot_invent_a_record_or_a_path():
    # It names a record that does not exist, but the question does name a real one: the real one is used.
    route, reason = plan(
        "What did Old Thing replace?",
        {"route": "graph", "lookup": "supersedes", "record": "made-up"},
    )
    assert route == "graph" and reason["entities"] == {"record": OLD}
    # No real record in the question: the choice is rejected and the rule router decides.
    route, reason = plan(
        "Why is it so?",
        {"route": "graph", "lookup": "supersedes", "record": "made-up"},
    )
    assert reason["how"] != "model" and "model_rejected" in reason


def test_invalid_reply_or_error_falls_back_to_rules():
    for reply in (
        "not json",
        {"route": "banana"},
        {"route": "graph", "lookup": "nope"},
        RuntimeError("no key"),
    ):
        route, reason = plan("Why was it removed?", reply)
        assert route == "adr" and reason["how"] == "rule"
    assert "model_error" in plan("Why?", RuntimeError("no key"))[1]


def test_rules_mode_and_missing_chat_never_call_the_model():
    g, records, _ = world()
    chat = Chat({"route": "code"})
    assert (
        plan_route("Why was it removed?", g, records, chat, "rules")[1]["how"]
        == "rule"
        and chat.calls == 0
    )
    assert (
        plan_route("Why was it removed?", g, records, None, "model")[1]["how"]
        == "rule"
    )


def test_list_lookup_defaults_to_newest_and_adr_route_has_no_lookup():
    _, reason = plan(
        "Latest decisions?",
        {"route": "graph", "lookup": "list_by_date", "order": "sideways"},
    )
    assert reason["entities"] == {"order": "newest"}
    route, reason = plan("Why X?", {"route": "adr", "lookup": None})
    assert route == "adr" and "lookup" not in reason


def deps_for_lookups():
    g, records, scores = world()
    return SimpleNamespace(
        graph=g,
        records=records,
        scores=scores,
        settings=SimpleNamespace(stale_warn_threshold=15),
    )


def test_every_lookup_runs_and_says_none_detected_when_empty():
    d = deps_for_lookups()
    for name, (need, _) in GRAPH_LOOKUPS.items():
        entities = (
            {"path": FILE}
            if need == "path"
            else {"record": OLD}
            if need == "record"
            else {"order": "newest"}
        )
        text, sources = run_lookup(name, entities, d)
        assert text and isinstance(sources, list), name
    assert (
        "No record was detected that replaces"
        in run_lookup("superseded_by", {"record": NEW}, d)[0]
    )


def test_lookup_results():
    d = deps_for_lookups()
    text, sources = run_lookup("superseded_by", {"record": OLD}, d)
    assert (
        NEW in text
        and "part of it" in text
        and "it never changes" in text
        and sources == [OLD, NEW]
    )
    assert run_lookup("governing_records", {"path": "Thing.java"}, d)[1] == [OLD]
    assert run_lookup("referenced_by", {"record": NEW}, d)[1] == [NEW, CFG]
    assert run_lookup("list_stale", {}, d)[1] == [OLD]
    assert run_lookup("list_unlinked", {}, d)[1] == [NEW]
    assert run_lookup("list_by_date", {"order": "oldest"}, d)[1][0] == OLD


def test_routing_gold_is_well_formed_and_names_real_lookups():
    items = json.loads((GOLD_DIR / "routing.json").read_text(encoding="utf-8"))[
        "items"
    ]
    assert len({i["id"] for i in items}) == len(items)
    for i in items:
        assert i["route"] in ("graph", "adr", "code"), i["id"]
        if i["route"] == "graph":
            assert i["lookup"] in GRAPH_LOOKUPS, i["id"]
            need = GRAPH_LOOKUPS[i["lookup"]][0]
            assert need is None or need in i, i["id"]


def test_design_intent_comes_from_the_model_only_for_adr():
    _, reason = plan(
        "What were they trying to avoid?",
        {"route": "adr", "design_intent": True},
    )
    assert reason["design_intent"] is True
    assert (
        plan("x", {"route": "adr", "design_intent": "false"})[1]["design_intent"]
        is False
    )
    assert (
        "design_intent"
        not in plan("x", {"route": "adr", "design_intent": "maybe"})[1]
    )  # unusable: keyword check decides
    assert (
        "design_intent"
        not in plan("x", {"route": "code", "design_intent": True})[1]
    )


def test_retrieval_boost_follows_the_given_intent_over_the_keywords():
    from adrqa.config import CONFIGS
    from adrqa.retrieve import retrieve

    # Record the retrieval arguments without contacting a real index.
    class Index:
        def __init__(self):
            self.boosts = []

        # Return deterministic evidence while capturing the chosen route.
        def search(self, question, sets, top, boost=None, detail=None):
            self.boosts.append(boost)
            return []

    # Exercise the model route with the recording index.
    idx = Index()
    flags = CONFIGS["B3"]
    retrieve(
        idx,
        "What was the team trying to avoid?",
        "adr",
        flags,
        design_intent=True,
    )  # no keyword, model says yes
    retrieve(
        idx,
        "Which tool reduces startup time?",
        "adr",
        flags,
        design_intent=False,
    )  # keyword, model says no
    retrieve(
        idx, "What did they prioritise?", "adr", flags
    )  # no model: keywords decide
    assert [bool(b) for b in idx.boosts] == [True, False, True]
