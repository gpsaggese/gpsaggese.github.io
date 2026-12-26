"""Score critic diagnoses against oracle labels derived from GenEval results (no GPU).

Works for v2 critics (critic_infer.py) and the original Qwen critic (create_instructions.py).
Reports decision accuracy on correct/failed images and, for failures, whether the critic's
edits match the oracle edits: by (type, object, relation-or-color) for v2, by first-edit type
for the original single-error schema.
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from critic_schema import edit_signature, oracle_edits
from oracle_instructions import image_key, parse_reasons

V1_TYPES = {"missing_object": "add", "excess_count": "remove", "color_binding": "recolor", "position": "move"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--critic", type=Path, required=True, help="Critic cases JSON")
    p.add_argument("--results", type=Path, required=True, help="GenEval JSONL for the same original images")
    p.add_argument("--out", type=Path)
    a = p.parse_args()

    truth = {}
    for line in a.results.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        meta = json.loads(r["metadata"]) if isinstance(r["metadata"], str) else r["metadata"]
        details = json.loads(r["details"]) if isinstance(r["details"], str) else (r["details"] or {})
        edits = [] if r["correct"] else oracle_edits(meta, parse_reasons(r["reason"])[0], details)
        truth[image_key(r["filename"])] = (r["tag"], r["correct"], edits)
    cases = {(c["prompt_id"], c["sample_id"]): c for c in json.loads(a.critic.read_text())}
    if set(cases) != set(truth):
        raise SystemExit(f"ID mismatch: critic {len(cases)} vs results {len(truth)} images")

    totals, by_tag = Counter(), defaultdict(Counter)
    for key, (tag, correct, edits) in truth.items():
        c = cases[key]
        d = c.get("diagnosis") or {}
        out = []
        if correct:
            out.append({"keep": "correct_keep", "edit": "correct_edited"}.get(c["decision"], "correct_review"))
        elif not edits:
            out.append("failure_unlabeled")
        else:
            out.append({"edit": "failure_edit", "keep": "failure_keep"}.get(c["decision"], "failure_review"))
            if c["decision"] == "edit":
                if "edits" in d:
                    want = {edit_signature(e) for e in edits}
                    got = {edit_signature(e) for e in d["edits"]}
                    out.append("exact_match" if want == got else "partial_match" if want & got else "no_match")
                else:
                    first = V1_TYPES.get(c.get("edit_type"))
                    out.append("type_match" if first in {e["type"] for e in edits} else "no_match")
        for o in out:
            totals[o] += 1
            by_tag[tag][o] += 1

    n_ok = totals["correct_keep"] + totals["correct_edited"] + totals["correct_review"]
    n_bad = totals["failure_edit"] + totals["failure_keep"] + totals["failure_review"]
    summary = {
        "images": len(truth), "correct_images": n_ok, "failed_images": n_bad,
        "keep_rate_on_correct": totals["correct_keep"] / max(n_ok, 1),
        "edit_rate_on_correct": totals["correct_edited"] / max(n_ok, 1),
        "edit_rate_on_failures": totals["failure_edit"] / max(n_bad, 1),
        "exact_match_rate_on_failures": totals["exact_match"] / max(n_bad, 1),
        "any_match_rate_on_failures": (totals["exact_match"] + totals["partial_match"] + totals["type_match"]) / max(n_bad, 1),
        "counts": dict(totals), "by_tag": {t: dict(v) for t, v in sorted(by_tag.items())}}
    text = json.dumps(summary, indent=2)
    print(text)
    if a.out:
        if a.out.exists():
            raise SystemExit(f"Refusing to overwrite {a.out}")
        a.out.write_text(text + "\n")


if __name__ == "__main__":
    main()
