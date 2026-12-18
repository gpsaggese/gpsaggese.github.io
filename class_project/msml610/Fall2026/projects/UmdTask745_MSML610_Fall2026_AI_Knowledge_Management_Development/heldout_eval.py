"""Held-out evaluation: 20 randomly drawn records, pre-registered questions, two independent annotators.

Separate from `adrqa eval` on purpose. The grades are tied to a hash of the answer text, so a grade can never be
rebound to a different answer by a later run (the failure mode in the existing grading sheet).
"""
import argparse
import csv
import hashlib
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
from adrqa.answer import ask, load_deps  # noqa: E402

ROOT = Path(__file__).resolve().parent
SPEC = ROOT / "heldout_questions.json"
ARCHIVE = ROOT / "eval" / "heldout"
OUT = ARCHIVE / "reproduction"
CONFIGS = ("B1", "B3")
SEED = 745


def answer_hash(qid: str, config: str, text: str) -> str:
    return hashlib.sha256(f"{qid}\x00{config}\x00{text}".encode("utf-8")).hexdigest()[:16]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=OUT,
        help="Directory for fresh answer runs and blind sheets (default: eval/heldout/reproduction).",
    )
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if out == ARCHIVE.resolve():
        parser.error("Use a separate output directory to preserve the archived graded answers.")
    spec = json.loads(SPEC.read_text(encoding="utf-8"))
    items = spec["items"]
    out.mkdir(parents=True, exist_ok=True)
    deps = load_deps()

    runs = []
    for item in items:
        for config in CONFIGS:
            print(f"  {item['id']} {config}", flush=True)
            r = ask(item["question"], config, deps)
            runs.append({
                "question_id": item["id"], "record": item["record"], "type": item["type"],
                "question": item["question"], "config": config, "outcome": r["outcome"],
                "route": r["route"], "text": r["text"], "sources_checked": r["sources_checked"],
                "warnings": [w["detail"] for w in r["warnings"]],
                "hash": answer_hash(item["id"], config, r["text"]),
            })

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    (out / "answers.json").write_text(
        json.dumps({"run": stamp, "seed": SEED, "configs": list(CONFIGS),
                    "corpus_records": len(deps.records), "runs": runs}, indent=1, ensure_ascii=False),
        encoding="utf-8")

    # Shuffled sheet: config hidden, two annotators. Shuffling means a partly finished sheet is still unbiased.
    rows = list(runs)
    random.Random(SEED).shuffle(rows)
    with open(out / "grading_sheet.csv", "w", newline="", encoding="utf-8-sig") as f, \
            open(out / "grading_key.csv", "w", newline="", encoding="utf-8") as k:
        sheet, key = csv.writer(f), csv.writer(k)
        sheet.writerow(["answer_id", "question", "answer", "sources_cited", "warnings",
                        "grade_annotator_1", "comment_annotator_1", "grade_annotator_2", "comment_annotator_2"])
        key.writerow(["answer_id", "question_id", "record", "type", "config", "route", "outcome", "hash"])
        for n, r in enumerate(rows, start=1):
            sheet.writerow([n, r["question"], r["text"], "; ".join(r["sources_checked"]),
                            " | ".join(r["warnings"]), "", "", "", ""])
            key.writerow([n, r["question_id"], r["record"], r["type"], r["config"],
                          r["route"], r["outcome"], r["hash"]])
    print(f"\n{len(runs)} answers -> {out}")
    print(f"abstained: {sum(r['outcome'] == 'abstained' for r in runs)} of {len(runs)}")


if __name__ == "__main__":
    main()
