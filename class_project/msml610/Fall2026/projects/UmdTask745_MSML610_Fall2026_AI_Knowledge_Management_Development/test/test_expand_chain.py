from adrqa.config import CONFIGS
from adrqa.expand import MAX_CHAIN_HOPS, build_context
from adrqa.graph import build_graph
from adrqa.index import HybridIndex, record_field_chunks


def corpus(replaces: list[tuple[str, str]], n: int):
    """
    Records r1..rn (r1 oldest).

    `replaces` holds (newer, older) pairs.
    """
    records = []
    for i in range(1, n + 1):
        rid = f"r{i}"
        sup = [
            {"target": o, "scope": "partial", "statement": f"claim of {o}"}
            for nw, o in replaces
            if nw == rid
        ]
        records.append(
            {
                "id": rid,
                "title": f"Title {rid}",
                "date": f"2025-01-0{i}",
                "path": rid,
                "status": None,
                "fields": {
                    "decision": f"Decision of {rid}.",
                    "rationale": f"Reason of {rid}.",
                    "approach": "x",
                },
                "references": [],
                "supersedes": sup,
                "missing_fields": [],
            }
        )
    scores = {
        r["id"]: {
            "record_id": r["id"],
            "stale": None,
            "churn_code": None,
            "dead_identifiers": [],
        }
        for r in records
    }
    index = HybridIndex(
        {"readme": [], "code": [], "record_fields": [], "record_whole": []}
    )
    return records, build_graph(records, []), scores, index


def context(start: str, replaces, n):
    records, graph, scores, index = corpus(replaces, n)
    by_id = {r["id"]: r for r in records}
    hits = [(record_field_chunks(by_id[start])[0], 1.0)]
    return build_context(
        "q", "adr", hits, CONFIGS["B3"], graph, by_id, scores, index, None, 15
    )


def test_follows_a_chain_of_replacements_in_both_directions():
    chain = [("r2", "r1"), ("r3", "r2")]  # r3 replaces r2, which replaced r1
    assert {"r1", "r2", "r3"} <= set(
        context("r1", chain, 3).blocks
    )  # from the oldest, walk forward
    assert {"r1", "r2", "r3"} <= set(
        context("r3", chain, 3).blocks
    )  # from the newest, walk back


def test_far_links_add_only_the_decision_and_the_newest_is_marked():
    ctx = context("r1", [("r2", "r1"), ("r3", "r2")], 3)
    assert (
        "Reason of r2" in ctx.blocks["r2"].text
        and "Reason of r3" not in ctx.blocks["r3"].text
    )
    assert "Decision of r3" in ctx.blocks["r3"].text
    assert any(
        "newest record in this chain" in n for n in ctx.blocks["r3"].notes
    )
    assert not any("newest record" in n for n in ctx.blocks["r2"].notes)
    assert any(
        w["record_id"] == "r2" and w["kind"] == "superseded_statement"
        for w in ctx.warnings
    )


def test_one_replacement_is_not_called_a_chain():
    ctx = context("r1", [("r2", "r1")], 2)
    assert not any(
        "newest record" in n for b in ctx.blocks.values() for n in b.notes
    )


def test_a_loop_ends():
    ctx = context("r1", [("r2", "r1"), ("r1", "r2")], 2)
    assert set(ctx.blocks) == {"r1", "r2"}


def test_chain_stops_at_the_hop_limit():
    n = MAX_CHAIN_HOPS + 3
    ctx = context("r1", [(f"r{i + 1}", f"r{i}") for i in range(1, n)], n)
    assert set(ctx.blocks) == {f"r{i}" for i in range(1, MAX_CHAIN_HOPS + 2)}
    assert not any(
        "newest record" in x for b in ctx.blocks.values() for x in b.notes
    )  # the real end was not reached
