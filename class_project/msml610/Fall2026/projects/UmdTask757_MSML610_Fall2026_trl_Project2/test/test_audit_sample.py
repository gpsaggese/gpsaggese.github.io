import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cluster"))
import audit_sample as a

RESULTS = ROOT / "results" / "final_v4"
MODELS = ["v4_sft_1.5b", "base_1.5b_rag"]


def norm(text):
    return re.sub(r"[^a-z0-9$%]+", " ", text.lower()).strip()


def audit_rows(model):
    audit = pd.read_csv(ROOT / "results" / "manual_audit.csv",
                        keep_default_na=False)
    return audit[audit["model"] == model].sort_values("index")


@pytest.mark.parametrize("model", MODELS)
def test_sample_matches_manual_audit(model):
    total, sample = a.audit_sample(model, str(RESULTS))
    sub = audit_rows(model)
    assert total > len(sample) == len(sub) == 20
    assert sub["index"].tolist() == list(range(1, 21))
    assert [q for q, _ in sample] == sub["question_id"].tolist()
    for (_, s), start in zip(sample, sub["sentence_start"]):
        assert s["label"] == "contradicted"
        assert norm(start) in norm(s["sentence"])


@pytest.mark.parametrize("model", MODELS)
def test_other_seed_gives_other_sample(model):
    _, sample = a.audit_sample(model, str(RESULTS), seed=0)
    ids = [q for q, _ in sample]
    assert ids != audit_rows(model)["question_id"].tolist()


def test_rows_in_file_order(tmp_path):
    recs = [
        {"question_id": 7, "sentences": [
            {"sentence": "a", "label": "contradicted"},
            {"sentence": "b", "label": "supported"},
            {"sentence": "c", "label": "contradicted"}]},
        {"question_id": 3, "sentences": [
            {"sentence": "d", "label": "contradicted"}]},
    ]
    path = tmp_path / "nli_m.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in recs) + "\n")
    rows = a.contradicted_rows(path)
    assert [(q, s["sentence"]) for q, s in rows] == [(7, "a"), (7, "c"),
                                                    (3, "d")]
    total, sample = a.audit_sample("m", str(tmp_path))
    assert total == 3
    assert sorted(s["sentence"] for _, s in sample) == ["a", "c", "d"]


def test_cli_prints_total_and_rows():
    cmd = [sys.executable, str(ROOT / "cluster" / "audit_sample.py"),
           "v4_sft_1.5b", str(RESULTS)]
    out = subprocess.run(cmd, check=True, capture_output=True,
                         text=True).stdout.splitlines()
    assert out[0] == "model v4_sft_1.5b contradicted sentences 94"
    assert len(out) == 21
    assert out[1].startswith("1 2315 ['percent'] ")
