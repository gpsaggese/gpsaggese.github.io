"""Compile oracle editing instructions from GenEval requirements and detector output.

For every image GenEval marks wrong, the prompt's structured metadata and the evaluator's
own failure reasons say exactly what is missing, miscolored, misplaced or extra. This
script turns that diff into an instruction using the SAME sentence templates as the Qwen
critic (create_instructions.py), so a comparison isolates instruction CONTENT from wording.

Output is a complete decision JSON accepted by `benchmark.py --mode qwen`:
  correct image                          -> keep
  failure with a compilable diff          -> edit (+ oracle instruction)
  failure that is unparseable, or whose
  only error is a likely duplicate box    -> review (reason recorded)

The oracle reads the evaluator's verdict, so it is an upper-bound analysis tool for the
critic, never a deployable test-time method.
"""
import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

PRESERVE = " Preserve all unrelated objects, their attributes, and the background."
RELS = ("left of", "right of", "above", "below")
INVERSE = {"left of": "right of", "right of": "left of", "above": "below", "below": "above"}
WHERE = {"left of": "to the left of", "right of": "to the right of", "above": "above", "below": "below"}
WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}
IRREGULAR = {"person": "people", "mouse": "mice", "sheep": "sheep", "knife": "knives",
             "skis": "skis", "scissors": "scissors", "wine glass": "wine glasses"}
DEFAULT_PLACE = "in a clear, visible area of the scene"

R_COLOR = re.compile(r"^expected (?P<color>\w+) (?P<cls>.+?)>=(?P<n>\d+), found (?P<m>\d+) (?P=color); and (?P<rest>.*)$")
R_MISSING = re.compile(r"^expected (?P<cls>.+?)>=(?P<n>\d+), found (?P<k>\d+)$")
R_REL = re.compile(r"^expected (?P<cls>.+?) (?P<rel>left of|right of|above|below) target, found (?P<found>.*) target$")
R_NOTARGET = re.compile(r"^no target for (?P<cls>.+?) to be (?P<rel>left of|right of|above|below)$")
R_EXCESS = re.compile(r"^expected (?P<cls>.+?)<(?P<n>\d+), found (?P<k>\d+)$")


def plural(noun):
    if noun in IRREGULAR:
        return IRREGULAR[noun]
    head, _, last = noun.rpartition(" ")
    if last in IRREGULAR:
        return f"{head} {IRREGULAR[last]}".strip()
    if re.search(r"(s|x|z|ch|sh)$", noun):
        return noun + "es"
    if re.search(r"[^aeiou]y$", noun):
        return noun[:-1] + "ies"
    return noun + "s"


def count_phrase(n, noun):
    return f"{WORDS.get(n, n)} {noun if n == 1 else plural(noun)}"


def described(req):
    return f"{req['color']} {req['class']}" if "color" in req else req["class"]


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def distinct_boxes(boxes, threshold):
    """Greedy NMS count, used only to flag excess counts caused by duplicate boxes."""
    keep = []
    for box in sorted(boxes, key=lambda b: -b[4]):
        if all(iou(box, k) < threshold for k in keep):
            keep.append(box)
    return len(keep)


def parse_reasons(reason):
    issues, unparsed = [], []
    for line in filter(None, (reason or "").split("\n")):
        if m := R_COLOR.match(line):
            issues.append(dict(kind="wrong_color", cls=m["cls"], color=m["color"], required=int(m["n"]),
                               ok=int(m["m"]), found=m["rest"]))
        elif m := R_MISSING.match(line):
            issues.append(dict(kind="missing", cls=m["cls"], required=int(m["n"]), found=int(m["k"])))
        elif m := R_REL.match(line):
            found = [r for r in RELS if r in m["found"]]
            issues.append(dict(kind="wrong_relation", cls=m["cls"], rel=m["rel"], found=found))
        elif m := R_NOTARGET.match(line):
            issues.append(dict(kind="no_target", cls=m["cls"], rel=m["rel"]))
        elif m := R_EXCESS.match(line):
            issues.append(dict(kind="excess", cls=m["cls"], limit=int(m["n"]), found=int(m["k"])))
        else:
            unparsed.append(line)
    return issues, unparsed


def compile_case(meta, issues, details, position_style, dup_iou):
    """Return (sentences, flags). Order: additions, removals, recolors, moves."""
    include = meta["include"]
    index = {req["class"]: i for i, req in enumerate(include)}
    if len(index) != len(include):
        raise ValueError(f"Repeated class in include list: {meta['prompt']}")
    missing = {i["cls"] for i in issues if i["kind"] == "missing"}
    by_kind = defaultdict(list)
    for issue in issues:
        by_kind[issue["kind"]].append(issue)
    flags, adds, removes, recolors, moves = [], [], [], [], []

    # Additions, placed relative to the partner object when the prompt has a relation.
    handled = set()
    for issue in by_kind["missing"]:
        cls = issue["cls"]
        if cls in handled:
            continue
        req = include[index[cls]]
        short = req["count"] - issue["found"]
        rel_to = None
        if "position" in req:
            rel, j = req["position"]
            rel_to = (rel, include[j])
        else:
            for other in include:
                if "position" in other and other["position"][1] == index[cls]:
                    rel_to = (INVERSE[other["position"][0]], other)
        if rel_to and rel_to[1]["class"] in missing:
            partner = rel_to[1]
            handled |= {cls, partner["class"]}
            # Word it in prompt order: the object carrying the relation is the subject.
            subject, rel, ref = (req, rel_to[0], partner) if "position" in req else (partner, INVERSE[rel_to[0]], req)
            adds.append(f"Add one {described(subject)} and one {described(ref)}, with the "
                        f"{subject['class']} {WHERE[rel]} the {ref['class']}.")
            continue
        handled.add(cls)
        place = f"{WHERE[rel_to[0]]} the {rel_to[1]['class']}" if rel_to else DEFAULT_PLACE
        noun = described(req)
        if issue["found"] == 0:
            adds.append(f"Add {count_phrase(short, noun)} {place}.")
        else:
            adds.append(f"Add {WORDS.get(short, short)} more {noun if short == 1 else plural(noun)} {place}, "
                        f"leaving exactly {count_phrase(req['count'], noun)}.")

    # Removals; skip when the extra count is explained by overlapping duplicate boxes.
    for issue in by_kind["excess"]:
        allowed = issue["limit"] - 1
        boxes = details.get(issue["cls"], [])
        if boxes and distinct_boxes(boxes, dup_iou) <= allowed:
            flags.append(f"duplicate_detection:{issue['cls']}")
            continue
        extra = issue["found"] - allowed
        removes.append(f"Remove {count_phrase(extra, 'extra ' + issue['cls'])}, "
                       f"leaving exactly {count_phrase(allowed, issue['cls'])}.")

    # Recolors.
    for issue in by_kind["wrong_color"]:
        req = include[index[issue["cls"]]]
        target = f"the {issue['cls']}" if req["count"] == 1 else f"all {plural(issue['cls'])}"
        recolors.append(f"Change the color of {target} to {issue['color']}.")

    # Moves.
    for issue in by_kind["wrong_relation"]:
        req = include[index[issue["cls"]]]
        rel, j = req["position"]
        ref = include[j]["class"]
        if position_style == "swap" and INVERSE[rel] in issue["found"]:
            moves.append(f"Swap the positions of the {issue['cls']} and the {ref}.")
        else:
            gap = "" if issue["found"] else ", leaving a clear gap between them"
            moves.append(f"Move the {issue['cls']} {WHERE[rel]} the {ref}{gap}.")

    for issue in by_kind["no_target"]:
        partner = include[include[index[issue["cls"]]]["position"][1]]["class"]
        if partner not in missing:
            flags.append(f"no_target_without_missing:{issue['cls']}")
    return adds + removes + recolors + moves, flags


def image_key(filename):
    path = Path(filename)
    return int(path.parent.parent.name), int(path.stem)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, required=True, help="GenEval result JSONL for the ORIGINAL images")
    p.add_argument("--out", type=Path, required=True, help="New decision JSON for benchmark.py --mode qwen")
    p.add_argument("--max-edits", type=int, default=0,
                   help="Keep only the first N sentences (1 mirrors the Qwen single-error policy); 0 keeps all")
    p.add_argument("--position-style", choices=["move", "swap"], default="move",
                   help="'swap' rewrites fully inverted relations as a position swap")
    p.add_argument("--duplicate-iou", type=float, default=0.5,
                   help="Boxes overlapping above this IoU count as one object when checking excess counts")
    a = p.parse_args()
    if a.out.exists():
        raise SystemExit(f"Refusing to overwrite {a.out}; choose a new output path")
    if a.max_edits < 0:
        raise SystemExit("--max-edits must be >= 0")

    rows = [json.loads(line) for line in a.results.read_text().splitlines() if line.strip()]
    cases, seen = [], set()
    stats = defaultdict(Counter)
    for row in rows:
        key = image_key(row["filename"])
        if key in seen:
            raise SystemExit(f"Duplicate result for {key}; use a clean GenEval output")
        seen.add(key)
        meta = json.loads(row["metadata"]) if isinstance(row["metadata"], str) else row["metadata"]
        details = json.loads(row["details"]) if isinstance(row["details"], str) else (row["details"] or {})
        if meta["prompt"].strip() != row["prompt"].strip():
            raise SystemExit(f"Prompt/metadata mismatch for {key}")
        case = dict(prompt_id=key[0], sample_id=key[1], tag=row["tag"], original_prompt=row["prompt"],
                    status="ok", source="geneval_oracle")
        tag_stats = stats[row["tag"]]
        tag_stats["images"] += 1
        if row["correct"]:
            case.update(decision="keep", instruction=None, oracle=dict(issues=[], flags=[]))
            tag_stats["keep_correct"] += 1
            cases.append(case)
            continue
        issues, unparsed = parse_reasons(row["reason"])
        sentences, flags = compile_case(meta, issues, details, a.position_style, a.duplicate_iou)
        if a.max_edits:
            sentences = sentences[:a.max_edits]
        for issue in issues:
            tag_stats[f"issue:{issue['kind']}"] += 1
        if unparsed:
            flags.append("unparsed_reason")
        case["oracle"] = dict(issues=issues, flags=flags, unparsed=unparsed, n_sentences=len(sentences))
        if unparsed or not sentences:
            why = "unparsed_reason" if unparsed else ("duplicate_detection_only" if flags else "no_actionable_issue")
            case.update(decision="review", instruction=None, review_reason=why)
            tag_stats[f"review:{why}"] += 1
        else:
            case.update(decision="edit", instruction=" ".join(sentences) + PRESERVE)
            tag_stats["edit"] += 1
            tag_stats[f"edit_sentences:{min(len(sentences), 3)}{'+' if len(sentences) >= 3 else ''}"] += 1
        cases.append(case)

    cases.sort(key=lambda c: (c["prompt_id"], c["sample_id"]))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(cases, indent=2) + "\n")
    config = dict(results=str(a.results.resolve()),
                  results_sha256=hashlib.sha256(a.results.read_bytes()).hexdigest(),
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  max_edits=a.max_edits, position_style=a.position_style, duplicate_iou=a.duplicate_iou,
                  decisions=dict(Counter(c["decision"] for c in cases)),
                  per_tag={t: dict(sorted(v.items())) for t, v in sorted(stats.items())})
    a.out.with_suffix(".config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(json.dumps(config["decisions"]), f"-> {a.out}")
    for tag, counts in config["per_tag"].items():
        print(f"  {tag}: " + ", ".join(f"{k}={v}" for k, v in counts.items()))


if __name__ == "__main__":
    main()