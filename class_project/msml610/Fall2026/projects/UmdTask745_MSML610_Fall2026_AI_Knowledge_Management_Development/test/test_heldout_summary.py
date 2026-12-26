"""Check archived human grades against the frozen answer identities."""
import csv
import shutil
from pathlib import Path

import pytest

from adrqa.heldout_summary import heldout_summary
from adrqa.ui import evaluation


ARCHIVE = Path(__file__).resolve().parents[1] / "eval" / "heldout"


def test_archived_human_results():
    result = heldout_summary(ARCHIVE)
    assert result["ready"]
    assert (result["questions"], result["answers"], result["annotators"]) == (20, 40, 2)
    assert result["indexed_adrs"] == 30
    assert result["means"]["B1"]["mean"] == pytest.approx(1.75)
    assert result["means"]["B3"]["mean"] == pytest.approx(1.90)
    assert (result["wins"], result["ties"], result["losses"]) == (5, 13, 2)
    assert result["p_value"] == pytest.approx(0.453125)
    assert result["agreement"]["matrix"] == [[1, 0, 0], [0, 2, 4], [0, 2, 31]]
    assert result["agreement"]["matches"] == 34
    assert result["agreement"]["observed"] == pytest.approx(0.85)
    assert result["agreement"]["expected"] == pytest.approx(0.7375)
    assert result["agreement"]["kappa"] == pytest.approx(0.4285714286)
    assert [r["answer_id"] for r in result["rows"] if not r["agreed"]] == [1, 10, 17, 27, 31, 37]


def test_evaluation_reports_separate_scopes():
    result = evaluation()
    assert result["development"] == {"adrs": 10, "questions": 16, "answers": 80}
    assert result["corpus"]["indexed_adrs"] == 30
    assert result["human_evaluation"]["answers"] == 40


def test_missing_or_modified_archive_is_not_presented_as_verified(tmp_path):
    assert not heldout_summary(tmp_path)["ready"]
    for filename in ("grades_human_annotator1.csv", "grades_human_annotator2.csv", "grading_key.csv", "answers.json"):
        shutil.copyfile(ARCHIVE / filename, tmp_path / filename)
    assert heldout_summary(tmp_path)["ready"]
    key = tmp_path / "grading_key.csv"
    with key.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows, fieldnames = list(reader), reader.fieldnames
    rows[0]["hash"] = "tampered"
    with key.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    assert not heldout_summary(tmp_path)["ready"]
