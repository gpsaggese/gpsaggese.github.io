"""
The per-record explanations the UI shows must agree with the pipeline's own numbers.

Needs `build` and `explain`.
"""

import json

import pytest

from adrqa.config import RECORDS, SPECS_DIR
from adrqa.explain import EXPLAIN_DIR, module_of

pytestmark = [
    pytest.mark.corpus,
    pytest.mark.skipif(
        not (
            EXPLAIN_DIR / "2026-09-22-per-participant-resource-ids.json"
        ).exists(),
        reason="run explain first",
    ),
]


@pytest.fixture(scope="module")
def explained():
    return {
        p.stem: json.loads(p.read_text(encoding="utf-8"))
        for p in EXPLAIN_DIR.glob("*.json")
    }


@pytest.fixture(scope="module")
def measured():
    return json.loads(
        (SPECS_DIR / "corpus_measurements.json").read_text(encoding="utf-8")
    )["records"]


def test_all_thirty_records_are_explained(explained, measured):
    """
    All 30 records are explained, including the 10 hand-measured ones.
    """
    assert set(explained) == set(RECORDS) and len(explained) == 30
    assert set(measured) <= set(explained)


def test_timeline_commits_equal_the_staleness_score_inputs(explained, measured):
    for rid, e in explained.items():
        s = e["staleness"]
        assert s["matches_score"], rid
        if rid not in measured:  # held-out records have no hand measurements
            continue
        assert s["n_commits"] == (measured[rid]["churn_code"] or 0), rid
        assert s["stale"] == measured[rid]["stale"], rid


def test_linked_files_match_the_measurements(explained, measured):
    for rid in measured:
        e = explained[rid]
        assert (
            sorted(f["file"] for f in e["link"]["files"])
            == measured[rid]["linked_files"]
        ), rid


def test_every_mark_points_at_its_text(explained):
    for rid, e in explained.items():
        lines = e["parse"]["lines"]
        for m in e["link"]["marks"]:
            assert lines[m["line"]][m["start"] : m["end"]] == m["text"], (rid, m)


def test_sections_stay_inside_the_record_and_include_the_three_fields(
    explained, measured
):
    """
    Every record's fields come in template order; the 10 measured records have all three.

    Two held-out records do not follow the template fully: 2022-02-14-helm-chart has
    no rationale or approach section, 2023-12-19-token-handling-refactor no approach.
    """
    order = ["decision", "rationale", "approach"]
    for rid, e in explained.items():
        n = len(e["parse"]["lines"])
        for s in e["parse"]["sections"]:
            assert 0 <= s["start"] < s["end"] <= n, (rid, s)
        fields = [s["field"] for s in e["parse"]["sections"] if s["field"]]
        assert fields == [f for f in order if f in fields], rid
        if rid in measured:
            assert fields == order, rid


def test_unlinked_records_explain_why(explained):
    for rid in (
        "2025-02-07-http-proxy-data-plane-deprecation",
        "2024-10-10-daps-deprecation",
    ):
        e = explained[rid]
        assert (
            e["staleness"]["stale"] is None
            and e["staleness"]["reason"] == "no_linked_files"
        )
        assert e["link"]["files"] == [] and e["staleness"]["dead"]


def test_atomikos_zero_comes_from_excluded_shared_files(explained):
    s = explained["2026-09-24-remove-atomikos"]["staleness"]
    assert s["stale"] == 0.0 and s["n_commits"] == 0
    assert {x["file"]: x["commits"] for x in s["excluded_shared"]} == {
        "gradle/libs.versions.toml": 25,
        "settings.gradle.kts": 4,
    }


def test_negation_flag_marks_the_dsp_2025_module(explained):
    tokens = {
        t["token"]: t
        for t in explained["2026-05-11-multi-profile-virtual-connector"]["link"][
            "tokens"
        ]
    }
    assert tokens["dsp-2025"]["stays"] and tokens["dsp-2025"]["n_files"] == 27


def test_gold_comparison_matches_the_baseline(explained):
    g = explained["2026-05-11-multi-profile-virtual-connector"]["link"]["gold"]
    assert (
        round(g["precision"], 2) == 0.35
        and g["recall"] == 1.0
        and len(g["false_positives"]) == 32
    )
    g = explained["2026-09-22-per-participant-resource-ids"]["link"]["gold"]
    assert (
        round(g["precision"], 2) == 0.67
        and round(g["recall"], 2) == 0.82
        and len(g["misses"]) == 3
    )


def test_graph_shows_the_partial_supersede_and_shared_files(explained):
    related = {
        r["id"]: r
        for r in explained["2026-09-22-per-participant-resource-ids"]["graph"][
            "related"
        ]
    }
    older = related["2025-08-26-participant-context"]
    assert {"references", "partly replaces"} <= set(
        older["relations"]
    ) and "won't change" in older["statement"]
    assert any(r.startswith("shares 8 files") for r in older["relations"])


def test_adr_commit_signal_has_no_live_code(explained, measured):
    # True for the 10 measured records; three held-out records still have live code.
    for rid in measured:
        e = explained[rid]
        assert e["link"]["adr_commit"]["code_files_still_present"] == 0, rid


def test_chunks_cover_both_sets(explained):
    for rid, e in explained.items():
        assert {c["set"] for c in e["index"]["chunks"]} == {
            "record_fields",
            "record_whole",
        }, rid
        assert all(c["tokens"] > 0 for c in e["index"]["chunks"])


def test_module_of():
    assert module_of("spi/core-spi/src/main/java/a/B.java") == "spi/core-spi"
    assert module_of("gradle/libs.versions.toml") == "gradle"
    assert module_of("settings.gradle.kts") == "(root)"
