"""Read the frozen held-out answer and human-grade archive without model calls."""
import csv
import json
from collections import defaultdict
from math import comb
from pathlib import Path
from statistics import mean

from .evaluate import answer_hash


def _rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _grades(path: Path) -> dict[int, int]:
    result = {}
    for row in _rows(path):
        i, grade = int(row["answer_id"]), int(row["grade"])
        if i in result or grade not in (0, 1, 2):
            raise ValueError("Duplicate ID or invalid grade")
        result[i] = grade
    return result


def heldout_summary(archive: Path) -> dict:
    """Calculate metrics only if both human grade files match the frozen answers."""
    names = ("B1", "B3")
    try:
        first = _grades(archive / "grades_human_annotator1.csv")
        second = _grades(archive / "grades_human_annotator2.csv")
        key = _rows(archive / "grading_key.csv")
        saved = json.loads((archive / "answers.json").read_text(encoding="utf-8"))
        runs = {(r["question_id"], r["config"]): r for r in saved["runs"]}
        ids = {int(k["answer_id"]) for k in key}
        if (not ids or len(ids) != len(key) or ids != first.keys() or ids != second.keys()
                or len(runs) != len(saved["runs"]) or len(runs) != len(ids)):
            raise ValueError("Grade and answer IDs do not match")
        matrix = [[0] * 3 for _ in range(3)]
        pairs = defaultdict(dict)
        scores = defaultdict(list)
        rows = []
        used = set()
        for k in key:
            i, q, config = int(k["answer_id"]), k["question_id"], k["config"]
            r = runs[q, config]
            if ((q, config) in used or config not in names
                    or answer_hash(q, config, r["text"]) != k["hash"]
                    or r["hash"] != k["hash"]):
                raise ValueError("Answer hash or configuration does not match")
            used.add((q, config))
            a, b = first[i], second[i]
            matrix[a][b] += 1
            scores[config].append((a, b))
            pairs[q][config] = (a + b) / 2
            rows.append({"answer_id": i, "question_id": q, "question": r["question"],
                         "record": r["record"], "config": config, "outcome": r["outcome"],
                         "answer": r["text"], "hash": k["hash"], "grade1": a, "grade2": b,
                         "agreed": a == b})
        if any(set(p) != set(names) for p in pairs.values()):
            raise ValueError("Some paired questions are incomplete")
        sample = len(ids)
        matches = sum(matrix[g][g] for g in range(3))
        expected = sum(sum(matrix[g]) * sum(row[g] for row in matrix) for g in range(3)) / sample**2
        observed = matches / sample
        kappa = (observed - expected) / (1 - expected) if expected < 1 else None
        diffs = [p["B3"] - p["B1"] for p in pairs.values()]
        wins = sum(d > 0 for d in diffs)
        losses = sum(d < 0 for d in diffs)
        ties = len(diffs) - wins - losses
        untied = wins + losses
        p_value = min(1.0, 2 * sum(comb(untied, i) for i in range(min(wins, losses) + 1)) / 2**untied)
        means = {c: {"annotator1": mean(a for a, _ in scores[c]),
                     "annotator2": mean(b for _, b in scores[c]),
                     "mean": mean((a + b) / 2 for a, b in scores[c])} for c in names}
        return {"ready": True, "questions": len(pairs), "answers": sample,
                "indexed_adrs": saved["corpus_records"], "annotators": 2, "means": means,
                "difference": means["B3"]["mean"] - means["B1"]["mean"],
                "wins": wins, "ties": ties, "losses": losses, "p_value": p_value,
                "agreement": {"matches": matches, "observed": observed, "expected": expected,
                              "kappa": kappa, "matrix": matrix},
                "rows": sorted(rows, key=lambda r: r["answer_id"])}
    except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError):
        return {"ready": False, "reason": "Complete, matching human grade files and archived answers are required."}
