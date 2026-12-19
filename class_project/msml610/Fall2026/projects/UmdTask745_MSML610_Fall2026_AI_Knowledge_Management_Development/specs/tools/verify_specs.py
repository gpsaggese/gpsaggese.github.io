"""
Check the specs against the diagram, the pinned clone and the measurements.

Usage: python verify_specs.py <project_root>
Exits non-zero if a check fails. Also prints the linker baseline quoted in 05-evaluation.md.
"""

import json
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import jsonschema

SHA = "a66db8963acfecec5a7f3316115f42eaf54c0374"
root = Path(sys.argv[1])
specs = root / "prototype" / "specs"
repo = root / "prototype" / ".cache" / "connector"
failures = []


def check(name, problems):
    print(
        f"[{'ok' if not problems else 'FAIL'}] {name}"
        + (f": {problems}" if problems else "")
    )
    failures.extend(problems)


def load(rel):
    return json.loads((specs / rel).read_text(encoding="utf-8"))


# Every diagram cell appears in the mapping tables
cells = {
    c.get("id")
    for c in ET.parse(root / "workflow.drawio").getroot().iter("mxCell")
}
skip = re.compile(r"^(0|1|title|lg\d|lane\d)$")
overview = (specs / "00-overview.md").read_text(encoding="utf-8")
mapped = set(re.findall(r"`([a-z0-9_]+)`", overview))
check(
    f"diagram cells mapped ({len([c for c in cells if not skip.match(c)])})",
    sorted(c for c in cells if not skip.match(c) and c not in mapped),
)

# Schemas are valid JSON Schema
model = (specs / "02-data-model.md").read_text(encoding="utf-8")
blocks = re.findall(r"```json\n(.*?)```", model, re.S)
bad = []
for b in blocks:
    try:
        jsonschema.Draft202012Validator.check_schema(json.loads(b))
    except Exception as e:
        bad.append(str(e)[:120])
check(f"data model schemas valid ({len(blocks)})", bad)

tree = subprocess.run(
    ["git", "-C", str(repo), "ls-tree", "-r", "--name-only", SHA],
    capture_output=True,
    text=True,
    encoding="utf-8",
    check=True,
).stdout.splitlines()
tree_set = set(tree)
measured = load("corpus_measurements.json")["records"]
record_ids = set(measured)


def is_test(p):
    return "/src/test/" in p or "/src/testFixtures/" in p


def expand(entry):
    if entry in tree_set:
        return {entry}
    return {
        f
        for f in tree
        if f.startswith(entry + "/")
        and not is_test(f)
        and re.search(r"\.(java|kts|sql)$", f)
    }


# Gold sets refer to things that exist
extraction, linking, qa = (
    load("gold/extraction.json"),
    load("gold/linking.json"),
    load("gold/qa.json"),
)
check(
    "extraction gold covers the 10 records",
    sorted(record_ids ^ {r["id"] for r in extraction["records"]}),
)
texts = {
    r: subprocess.run(
        ["git", "-C", str(repo), "show", f"{SHA}:{measured[r]['path']}"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    ).stdout
    for r in record_ids
}
bad = []
for r in extraction["records"]:
    for key in ("decision_anchor", "rationale_anchor", "approach_anchor"):
        if r[key] not in texts[r["id"]]:
            bad.append(f"{r['id']}:{key}")
    if f"# {r['title']}" not in texts[r["id"]]:
        bad.append(f"{r['id']}:title")
    if not r["id"].startswith(r["date"]):
        bad.append(f"{r['id']}:date")
    for ref in r["references"]:
        if f"../{ref}/README.md" not in texts[r["id"]]:
            bad.append(f"{r['id']}:ref:{ref}")
check("extraction anchors, titles, dates, references found in the records", bad)

check(
    "linking gold covers the 10 records",
    sorted(record_ids ^ set(linking["records"])),
)
check(
    "linking gold paths exist at the SHA",
    [p for paths in linking["records"].values() for p in paths if not expand(p)],
)

items = qa["items"]
bad = []
for q in items:
    for s in q["gold_sources"] + q.get("acceptable_sources", []):
        if s not in record_ids:
            bad.append(f"{q['id']}:{s}")
    if (q["expect"] == "abstain") != (not q["gold_sources"]):
        bad.append(f"{q['id']}:expect")
check(f"QA gold sources exist ({len(items)} questions)", bad)
bad = [
    q["id"]
    for q in items
    if q["route"] == "graph"
    and not all(
        any(
            g in str(linking["records"][s]) or g in linking["records"][s]
            for g in re.findall(r"[\w./-]+/[\w./-]+", q["question"])
        )
        for s in q["gold_sources"]
    )
]
check("graph-route questions agree with the linking gold", bad)
unans = [q for q in items if q["expect"] == "abstain"]
print(
    "     unanswerable probe:",
    {
        q["id"]: [r for r in record_ids if re.search(w, texts[r], re.I)]
        for q, w in zip(unans, ["jersey", "flyway", "kafka"])
    },
)

# Corpus claims
scored = sorted(r for r, v in measured.items() if v["stale"] is not None)
null = sorted(r for r, v in measured.items() if v["stale"] is None)
check(
    "8 records scored, 2 null",
    [] if (len(scored), len(null)) == (8, 2) else [f"{len(scored)}/{len(null)}"],
)
corpus = (specs / "01-corpus.md").read_text(encoding="utf-8")
bad = []
for r, v in measured.items():
    row = next(
        (
            linked_entry
            for linked_entry in corpus.splitlines()
            if linked_entry.startswith(f"| `{r}`")
            and linked_entry.count("|") == 8
        ),
        None,
    )
    want = "null" if v["stale"] is None else f"{v['stale']:.1f}"
    if not row or f"**{want}**" not in row:
        bad.append(f"{r}: expected {want}")
check("staleness table in 01-corpus.md matches the measurements", bad)
bad = []
for r, v in measured.items():
    row = next(
        (
            linked_entry
            for linked_entry in corpus.splitlines()
            if linked_entry.startswith(f"| `{r}`")
            and linked_entry.count("|") == 5
        ),
        None,
    )
    if (
        not row
        or str(v["n_linked_files"]) not in row
        or str(v["n_resolved_refs"]) not in row
    ):
        bad.append(r)
check("record table in 01-corpus.md matches the measurements", bad)

# Linker baseline against the draft gold
lines = [
    "| Record | Linked | Gold | Precision | Recall |",
    "|---|---|---|---|---|",
]
tp_all = pred_all = gold_all = 0
for r in sorted(record_ids):
    pred = set(measured[r]["linked_files"])
    gold = (
        set().union(*[expand(p) for p in linking["records"][r]])
        if linking["records"][r]
        else set()
    )
    tp = len(pred & gold)
    tp_all, pred_all, gold_all = (
        tp_all + tp,
        pred_all + len(pred),
        gold_all + len(gold),
    )
    p = (
        "n/a (correct: none linked)"
        if not pred and not gold
        else f"{tp / len(pred):.2f}"
        if pred
        else "0.00"
    )
    rec = "n/a" if not gold else f"{tp / len(gold):.2f}"
    lines.append(f"| `{r}` | {len(pred)} | {len(gold)} | {p} | {rec} |")
lines.append(
    f"| **All** | {pred_all} | {gold_all} | **{tp_all / pred_all:.2f}** | **{tp_all / gold_all:.2f}** |"
)
baseline = "\n".join(lines)
print(baseline)
if "--write" in sys.argv:
    path = specs / "05-evaluation.md"
    text = path.read_text(encoding="utf-8")
    path.write_text(
        re.sub(
            r"<!-- LINK_BASELINE -->.*?(?=\n## Expected)",
            "<!-- LINK_BASELINE -->\n" + baseline + "\n",
            text,
            flags=re.S,
        ),
        encoding="utf-8",
    )

print("\nFAILED" if failures else "\nALL CHECKS PASSED")
sys.exit(1 if failures else 0)
