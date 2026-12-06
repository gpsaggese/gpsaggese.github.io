"""
Integration on the real corpus with a mocked LLM (BM25 retrieval).

Needs `build`, no key.
"""

import csv
import json

import pytest

from adrqa.answer import ask, load_deps
from adrqa.config import DATA_DIR
from adrqa.evaluate import extraction_metrics, linking_metrics, run_eval
from adrqa.index import CHUNK_FILE, HybridIndex

pytestmark = [
    pytest.mark.corpus,
    pytest.mark.skipif(not CHUNK_FILE.exists(), reason="run build first"),
]


class EchoChat:
    """
    Cites the newest record in the context, like a compliant model, or abstains if there is none.
    """

    def complete(self, messages):
        import re

        # Echo a source actually included in the supplied context.
        ids = re.findall(
            r"^\[([^\]]+)\] \(decision record", messages[-1]["content"], re.M
        )
        return (
            f"This is the answer. [{ids[-1]}]"
            if ids
            else "NO_RECORDED_RATIONALE"
        )


class Always:
    def entailment(self, premises, hypothesis):
        return 0.9


@pytest.fixture(scope="module")
def deps():
    d = load_deps()
    d.index = HybridIndex.load(None)  # BM25 only, even if a key is present
    d.chat = EchoChat()
    d.scorer = Always()
    return d


def test_s1_context_has_both_records_and_the_note(deps):
    r = ask(
        "Did the store and service interfaces for assets change to support participant contexts?",
        "B3",
        deps,
    )
    assert {
        "2026-09-22-per-participant-resource-ids",
        "2025-08-26-participant-context",
    } <= set(r["sources_checked"])


def test_graph_route_on_real_paths(deps):
    r = ask(
        "Which decisions govern spi/control-plane-spi/src/main/java/org/eclipse/edc/protocol/spi/DataspaceProfileContextRegistry.java?",
        "B4",
        deps,
    )
    assert r["sources_checked"] == [
        "2025-05-28-dataspace-profile-context",
        "2025-07-25-multiple-participant-identifiers",
        "2025-10-29-participant-identifiers",
        "2026-05-11-multi-profile-virtual-connector",
    ]
    d = ask(
        "Which decisions govern data-protocols/dsp/dsp-virtual/dsp-2025-virtual?",
        "B4",
        deps,
    )
    assert "2026-05-11-multi-profile-virtual-connector" in d["sources_checked"]


def test_unlinked_record_warns_instead_of_scoring(deps):
    r = ask("Why was the HTTP proxy in the data plane deprecated?", "B4", deps)
    if "2025-02-07-http-proxy-data-plane-deprecation" in {
        c for cl in r["claims"] for c in cl["citations"]
    }:
        assert any(w["kind"] == "no_linked_code" for w in r["warnings"])


def test_b0_sees_no_records(deps):
    r = ask("Why was the Atomikos transaction extension removed?", "B0", deps)
    assert not set(r["sources_checked"]) & set(deps.records)
    assert r["route"] == "none"


def test_extraction_metrics_are_perfect_on_this_template(deps):
    rows = {
        r["field"]: r for r in extraction_metrics(list(deps.records.values()))
    }
    assert rows["decision"]["f1"] == 1.0 and rows["supersedes"]["f1"] == 1.0


def test_linking_metrics_match_spec_baseline(deps):
    links = json.loads((DATA_DIR / "links.json").read_text(encoding="utf-8"))
    rows = [
        r
        for r in linking_metrics(links, deps.store.tree)
        if r["signal"] == "combined"
    ]
    assert sum(r["tp"] for r in rows) / sum(
        r["pred"] for r in rows
    ) == pytest.approx(0.56, abs=0.01)
    assert sum(r["tp"] for r in rows) / sum(
        r["gold"] for r in rows
    ) == pytest.approx(0.96, abs=0.01)


def test_run_eval_writes_everything(deps, tmp_path, monkeypatch):
    monkeypatch.setattr("adrqa.evaluate.EVAL_DIR", tmp_path)
    out = run_eval(["B0", "B4"], deps=deps, log=lambda *_: None)
    assert len(out["results"]) == 32
    report = (tmp_path / "results.md").read_text(encoding="utf-8")
    for heading in ("RQ1", "RQ2", "RQ3", "RQ4", "Warnings"):
        assert heading in report
    with open(tmp_path / "grading_sheet.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 32 and "config" not in rows[0]
