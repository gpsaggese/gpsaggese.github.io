"""
Lane 3: run B0-B4 on the gold questions, compute metrics and prepare the blind grading sheet.
"""

import csv
import hashlib
import json
import random
import re
from collections import defaultdict
from datetime import datetime

from .answer import Deps, ask, load_deps
from .config import DATA_DIR, EVAL_DIR, GOLD_DIR, SHA
from .gitstore import GitStore, is_test
from .parser import FIELDS


def answer_hash(question_id: str, config: str, text: str) -> str:
    """
    Tie a grade to the exact answer it was given for.

    A later run with a different answer then cannot rebind the grade (audit C2).
    """
    payload = f"{question_id}\x00{config}\x00{text}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def _gold(name: str) -> dict:
    return json.loads((GOLD_DIR / name).read_text(encoding="utf-8"))


def _prf(tp: int, n_pred: int, n_gold: int) -> tuple[float, float, float]:
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def extraction_metrics(records: list[dict]) -> list[dict]:
    """
    RQ1: field-level precision, recall and F1 against the extraction gold.
    """
    by_id = {r["id"]: r for r in records}
    counts = defaultdict(lambda: [0, 0, 0])  # true positive, predicted, gold

    # Accumulate matching labels separately for each extracted field.
    def tally(name, pred: set, gold: set) -> None:
        counts[name][0] += len(pred & gold)
        counts[name][1] += len(pred)
        counts[name][2] += len(gold)

    # Compare each annotated record with the corresponding prediction.
    for g in _gold("extraction.json")["records"]:
        r = by_id[g["id"]]
        tally("title", {r["title"]}, {g["title"]})
        tally("date", {r["date"]}, {g["date"]})
        tally("status", {r["status"]} - {None}, {g["status"]} - {None})
        for field in FIELDS:
            text = r["fields"][field]
            ok = text is not None and text.startswith(g[f"{field}_anchor"])
            tally(
                field,
                {g["id"]}
                if text is not None and ok
                else ({f"wrong:{g['id']}"} if text else set()),
                {g["id"]},
            )
        tally("references", set(r["references"]), set(g["references"]))
        tally(
            "supersedes",
            {s["target"] for s in r["supersedes"]},
            {s["target"] for s in g["supersedes"]},
        )
    rows = []
    for name, (tp, pred, gold) in counts.items():
        p, r_, f = _prf(tp, pred, gold)
        rows.append(
            {"field": name, "precision": p, "recall": r_, "f1": f, "gold": gold}
        )
    return rows


def linking_metrics(links: list[dict], tree: list[str]) -> list[dict]:
    """
    RQ2: file precision and recall per record, per signal and combined.
    """
    tree_set = set(tree)

    # Resolve directory labels to the files present in the pinned tree.
    def expand(entry: str) -> set[str]:
        if entry in tree_set:
            return {entry}
        return {
            f
            for f in tree
            if f.startswith(entry + "/")
            and not is_test(f)
            and re.search(r"\.(java|kts|sql)$", f)
        }

    # Score each linking signal against the same reference files.
    rows = []
    for rid, entries in _gold("linking.json")["records"].items():
        gold = set().union(*map(expand, entries)) if entries else set()
        own = [
            linked_entry
            for linked_entry in links
            if linked_entry["record_id"] == rid
        ]
        signals = {
            "combined": own,
            "explicit": [
                linked_entry
                for linked_entry in own
                if linked_entry["signal"].startswith("explicit")
            ],
            "adr_commit": [
                linked_entry
                for linked_entry in own
                if linked_entry["signal"] == "adr_commit"
            ],
        }
        for signal, items in signals.items():
            pred = {linked_entry["file_id"] for linked_entry in items}
            rows.append(
                {
                    "record": rid,
                    "signal": signal,
                    "tp": len(pred & gold),
                    "pred": len(pred),
                    "gold": len(gold),
                }
            )
    return rows


def _rid_set(values: list[str], known: set[str]) -> set[str]:
    return {v for v in values if v in known}


def score_answer(
    item: dict,
    result: dict,
    governed_gold: dict[str, set[str]],
    record_ids: set[str],
) -> dict:
    """
    Automatic measures for one answer.

    The 0-2 rubric is graded by hand from the sheet.
    """
    gold = set(item["gold_sources"])
    allowed = gold | set(item.get("acceptable_sources", []))
    allowed_files = (
        set().union(*(governed_gold.get(r, set()) for r in allowed))
        if allowed
        else set()
    )
    cited = {c for claim in result["claims"] for c in claim["citations"]}
    if result["route"] == "graph":
        cited = set(result["sources_checked"])
    correct_cites = {c for c in cited if c in allowed or c in allowed_files}
    context = set(result["sources_checked"])
    retrieved = set(result.get("retrieved_sources", []))
    kinds = {w["kind"] for w in result["warnings"]}
    details = " ".join(w["detail"] for w in result["warnings"])
    return {
        "id": item["id"],
        "type": item["type"],
        "config": result["config"],
        "route": result["route"],
        "outcome": result["outcome"],
        "expect": item["expect"],
        "retrieval_recall": len(gold & retrieved) / len(gold) if gold else None,
        "context_recall": len(gold & context) / len(gold) if gold else None,
        "citation_precision": len(correct_cites) / len(cited) if cited else None,
        "citation_recall": len(gold & cited) / len(gold) if gold else None,
        "no_linked_code_warning": "no_linked_code" in kinds,
        "dead_warning_on_resolver": "ParticipantProfileResolver" in details,
    }


def _mean(values) -> float | None:
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def _fmt(value) -> str:
    return "–" if value is None else f"{value:.2f}"


def sweep_thresholds(results: list[dict], items: dict) -> list[dict]:
    """
    Re-judge cached B4 answers at other NLI thresholds.

    No new LLM calls.
    """
    rows = []
    for t in (0.3, 0.5, 0.7):
        answered_unanswerable, abstained_answerable = 0, 0
        for r in results:
            if r["config"] != "B4" or r["route"] == "graph":
                continue
            kept = any(
                c["in_context"] and (c["entailment"] or 0) >= t
                for c in r["claims"]
            )
            expect = items[_qid(r, items)]["expect"]
            answered_unanswerable += kept and expect == "abstain"
            abstained_answerable += (not kept) and expect == "answer"
        rows.append(
            {
                "threshold": t,
                "invented_on_unanswerable": answered_unanswerable,
                "false_abstentions": abstained_answerable,
            }
        )
    return rows


def _qid(result: dict, items: dict) -> str:
    return next(
        i for i, q in items.items() if q["question"] == result["question"]
    )


def write_grading_sheet(
    results: list[dict], items: dict, seed: int = 610
) -> None:
    """
    Shuffled answers with config labels hidden, to reduce bias.

    The key is a separate file.
    """
    rows = [(r, _qid(r, items)) for r in results]
    random.Random(seed).shuffle(rows)
    # Keep the previous key: grades.csv refers to it, and overwriting it
    # silently rebinds grades to different answers.
    previous = EVAL_DIR / "grading_key.csv"
    if previous.exists() and (EVAL_DIR / "grades.csv").exists():
        stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
        previous.replace(EVAL_DIR / f"grading_key.{stamp}.csv")
    with (
        open(
            EVAL_DIR / "grading_sheet.csv", "w", newline="", encoding="utf-8-sig"
        ) as f,
        open(
            EVAL_DIR / "grading_key.csv", "w", newline="", encoding="utf-8"
        ) as k,
    ):
        sheet, key = csv.writer(f), csv.writer(k)
        sheet.writerow(
            [
                "answer_id",
                "question",
                "reference_answer",
                "must_include",
                "must_not",
                "answer",
                "grade_0_1_2",
                "notes",
            ]
        )
        key.writerow(["answer_id", "question_id", "config", "answer_hash"])
        for n, (r, qid) in enumerate(rows, start=1):
            q = items[qid]
            warnings = "\n".join(
                f"WARNING {w['record_id']}: {w['detail']}" for w in r["warnings"]
            )
            sheet.writerow(
                [
                    n,
                    q["question"],
                    q["reference_answer"],
                    "; ".join(q["must_include"]),
                    "; ".join(q["must_not"]),
                    r["text"] + ("\n\n" + warnings if warnings else ""),
                    "",
                    "",
                ]
            )
            key.writerow(
                [n, qid, r["config"], answer_hash(qid, r["config"], r["text"])]
            )


def read_grades(
    results: list[dict] | None = None, items: dict | None = None, log=print
) -> dict[tuple[str, str], int]:
    """
    (question_id, config) to grade, if a graded sheet exists.

    A grade is used only when its answer_hash still matches the answer it was
    given for; stale grades are reported and dropped rather than silently
    applied to a different answer (audit C2).
    """
    graded = EVAL_DIR / "grades.csv"
    if not graded.exists():
        return {}
    with open(EVAL_DIR / "grading_key.csv", encoding="utf-8") as k:
        key = {r["answer_id"]: r for r in csv.DictReader(k)}
    current = {}
    if results is not None and items is not None:
        current = {
            (_qid(r, items), r["config"]): answer_hash(
                _qid(r, items), r["config"], r["text"]
            )
            for r in results
        }
    out, stale, unknown = {}, 0, 0
    with open(graded, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if not row["grade_0_1_2"].strip():
                continue
            entry = key.get(row["answer_id"])
            if entry is None:
                unknown += 1
                continue
            pair = (entry["question_id"], entry["config"])
            expected = current.get(pair)
            if (
                expected is not None
                and entry.get("answer_hash")
                and entry["answer_hash"] != expected
            ):
                stale += 1
                continue
            out[pair] = int(row["grade_0_1_2"])
    if stale or unknown:
        log(
            f"  grades: dropped {stale} for changed answers, "
            f"{unknown} with no key entry; {len(out)} used"
        )
    return out


def write_report(
    extraction, linking, scores, sweep, grades, items, configs
) -> str:
    out = [
        "# Prototype evaluation results",
        "",
        f"Repository `eclipse-edc/Connector` at `{SHA[:9]}`, 10 decision records, {len(items)} questions.",
        "",
        "**All gold labels are single-annotator drafts, written by the system's author. Treat this as a smoke test.**",
        "",
    ]
    out += [
        "## RQ1: extraction",
        "",
        "| Field | Precision | Recall | F1 |",
        "|---|---|---|---|",
    ]
    out += [
        f"| {r['field']} | {_fmt(r['precision'])} | {_fmt(r['recall'])} | {_fmt(r['f1'])} |"
        for r in extraction
        if r["gold"]
    ]
    out += [
        "",
        "`status` is left out: no record has one, so there is nothing to score.",
        "",
    ]
    # Report linking quality separately from record extraction.
    out += [
        "## RQ2: linking",
        "",
        "| Signal | Precision | Recall | F1 |",
        "|---|---|---|---|",
    ]
    for signal in ("explicit", "adr_commit", "combined"):
        rows = [r for r in linking if r["signal"] == signal]
        p, r_, f = _prf(
            sum(r["tp"] for r in rows),
            sum(r["pred"] for r in rows),
            sum(r["gold"] for r in rows),
        )
        out.append(f"| {signal} | {_fmt(p)} | {_fmt(r_)} | {_fmt(f)} |")
    out += [
        "",
        "| Record | Linked | Gold | Precision | Recall |",
        "|---|---|---|---|---|",
    ]
    for r in (r for r in linking if r["signal"] == "combined"):
        p, r_, _ = _prf(r["tp"], r["pred"], r["gold"])
        empty = not r["pred"] and not r["gold"]
        out.append(
            f"| `{r['record']}` | {r['pred']} | {r['gold']} | {'correct: none' if empty else _fmt(p)} | {'–' if empty else _fmt(r_)} |"
        )
    out.append("")
    # Group answer quality by configuration for the ablation comparison.
    out += ["## RQ3: answers", ""]
    if grades:
        out += [
            "Mean rubric grade, 0 to 2.",
            "",
            "| Config | "
            + " | ".join(sorted({q["type"] for q in items.values()}))
            + " | all |",
            "|---|" + "---|" * (len({q["type"] for q in items.values()}) + 1),
        ]
        for c in configs:
            cells = []
            for t in sorted({q["type"] for q in items.values()}):
                cells.append(
                    _fmt(
                        _mean(
                            grades.get((i, c))
                            for i, q in items.items()
                            if q["type"] == t
                        )
                    )
                )
            out.append(
                f"| {c} | "
                + " | ".join(cells)
                + f" | {_fmt(_mean(grades.get((i, c)) for i in items))} |"
            )
        out.append("")
    else:
        out += [
            "Not graded yet: fill in `eval/grading_sheet.csv`, save it as `eval/grades.csv`, and re-run `eval`.",
            "",
        ]
    out += [
        "| Config | Retrieval recall@8 | Context recall | Citation precision | Citation recall |",
        "|---|---|---|---|---|",
    ]
    for c in configs:
        rows = [
            s for s in scores if s["config"] == c and s["expect"] == "answer"
        ]
        out.append(
            f"| {c} | {_fmt(_mean(s['retrieval_recall'] for s in rows))} | {_fmt(_mean(s['context_recall'] for s in rows))} "
            f"| {_fmt(_mean(s['citation_precision'] for s in rows))} | {_fmt(_mean(s['citation_recall'] for s in rows))} |"
        )
    out.append("")
    # Distinguish useful abstentions from missed answerable questions.
    out += [
        "## RQ4: grounding",
        "",
        "| Config | Abstained on unanswerable | Answered unanswerable | False abstentions on answerable |",
        "|---|---|---|---|",
    ]
    for c in configs:
        rows = [s for s in scores if s["config"] == c]
        un = [s for s in rows if s["expect"] == "abstain"]
        an = [s for s in rows if s["expect"] == "answer"]
        out.append(
            f"| {c} | {sum(s['outcome'] == 'abstained' for s in un)}/{len(un)} | {sum(s['outcome'] == 'answered' for s in un)}/{len(un)} "
            f"| {sum(s['outcome'] == 'abstained' for s in an)}/{len(an)} |"
        )
    if sweep:
        out += [
            "",
            "B4 re-judged at other NLI thresholds (same answers, no new LLM calls):",
            "",
            "| Threshold | Answered unanswerable | False abstentions |",
            "|---|---|---|",
        ]
        out += [
            f"| {s['threshold']} | {s['invented_on_unanswerable']} | {s['false_abstentions']} |"
            for s in sweep
        ]
    out.append("")
    # Report warnings separately from answer and citation quality.
    out += [
        "## Warnings",
        "",
        "| Check | " + " | ".join(configs) + " |",
        "|---|" + "---|" * len(configs),
    ]
    t1 = {
        s["config"]: s["dead_warning_on_resolver"]
        for s in scores
        if s["id"] == "T1"
    }
    r3 = {
        s["config"]: s["no_linked_code_warning"]
        for s in scores
        if s["id"] == "R3"
    }
    out.append(
        "| T1 warns that `ParticipantProfileResolver` is gone | "
        + " | ".join("yes" if t1.get(c) else "no" for c in configs)
        + " |"
    )
    out.append(
        "| R3 shows no-linked-code rather than a score | "
        + " | ".join("yes" if r3.get(c) else "no" for c in configs)
        + " |"
    )
    out += [
        "",
        "## Per-question outcome and routing",
        "",
        "| Question | Type | " + " | ".join(configs) + " |",
        "|---|---|" + "---|" * len(configs),
    ]
    by = {(s["id"], s["config"]): s for s in scores}
    for i, q in items.items():
        cells = []
        for c in configs:
            s = by[(i, c)]
            grade = grades.get((i, c))
            cells.append(
                ("abstain" if s["outcome"] == "abstained" else "answer")
                + (f" ({grade})" if grade is not None else "")
            )
        out.append(f"| {i} | {q['type']} | " + " | ".join(cells) + " |")
    out.append("")
    return "\n".join(out)


def run_eval(configs: list[str], deps: Deps | None = None, log=print) -> dict:
    deps = deps or load_deps()
    EVAL_DIR.mkdir(exist_ok=True)
    records = list(deps.records.values())
    links = json.loads((DATA_DIR / "links.json").read_text(encoding="utf-8"))
    tree = (deps.store or GitStore()).tree
    extraction = extraction_metrics(records)
    linking = linking_metrics(links, tree)
    items = {q["id"]: q for q in _gold("qa.json")["items"]}
    # Restrict linking metrics to files in the pinned repository.
    tree_set = set(tree)
    governed_gold = {}
    for rid, entries in _gold("linking.json")["records"].items():
        files = set()
        for e in entries:
            files |= (
                {e}
                if e in tree_set
                else {f for f in tree if f.startswith(e + "/")}
            )
        governed_gold[rid] = files
    # Evaluate every requested question and configuration pair.
    results = []
    for config in configs:
        for qid, q in items.items():
            log(f"{config} {qid}")
            results.append(ask(q["question"], config, deps))
    (EVAL_DIR / "answers.json").write_text(
        json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    scores = []
    for r in results:
        scores.append(
            score_answer(
                items[_qid(r, items)], r, governed_gold, set(deps.records)
            )
        )
    (EVAL_DIR / "scores.json").write_text(
        json.dumps(scores, indent=1), encoding="utf-8"
    )
    write_grading_sheet(results, items)
    sweep = sweep_thresholds(results, items) if "B4" in configs else []
    grades = read_grades(results, items, log)
    report = write_report(
        extraction, linking, scores, sweep, grades, items, configs
    )
    (EVAL_DIR / "results.md").write_text(report, encoding="utf-8")
    log(f"wrote {EVAL_DIR / 'results.md'}")
    return {"results": results, "scores": scores}
