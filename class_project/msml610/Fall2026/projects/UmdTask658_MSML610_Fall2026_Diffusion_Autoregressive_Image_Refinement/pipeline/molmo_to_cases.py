"""Convert Molmo critic output (JSONL) into the case JSON read by benchmark.py and score_critic.py.

KEEP -> keep, EDIT -> edit (Molmo's own instruction text, unchanged), anything else or a
non-success status -> review (original image kept), the same policy as the Qwen critics.
With --fill-missing-from, images Molmo never processed are added as review with
status "not_run" and not_evaluated=true, so benchmark.py gets full coverage; drop them from
EVERY method's scores with subset_by_cases.py.
A coarse edit_type is inferred from the instruction's first verb so score_critic.py can
report a type-level match, exactly as it does for the original single-error Qwen critic.
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

VERBS = [(r"^\s*(add|insert|place)\b", "missing_object"), (r"^\s*(remove|delete)\b", "excess_count"),
         (r"^\s*(change|recolor|make|paint|turn)\b", "color_binding"), (r"^\s*(move|swap|reposition)\b", "position")]


def edit_type(instruction):
    for pattern, kind in VERBS:
        if re.match(pattern, instruction, re.IGNORECASE):
            return kind
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--molmo", type=Path, required=True, help="Molmo JSONL (one line per image)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--fill-missing-from", type=Path,
                   help="GenEval JSONL of the original images; adds not-run images as review")
    a = p.parse_args()
    if a.out.exists():
        raise SystemExit(f"Refusing to overwrite {a.out}")
    cases, seen, stats = [], set(), Counter()
    for n, line in enumerate(a.molmo.read_text().splitlines(), 1):
        if not line.strip():
            continue
        r = json.loads(line)
        key = (int(r["prompt_id"]), int(r["sample_id"]))
        if key in seen:
            raise SystemExit(f"Duplicate image {key} on line {n}")
        seen.add(key)
        raw = str(r.get("decision", "")).strip().lower()
        ok = r.get("status") == "success"
        instruction = (r.get("edit_instruction") or "").strip()
        if ok and raw == "edit" and instruction:
            decision, status = "edit", "ok"
        elif ok and raw == "keep":
            decision, status, instruction = "keep", "ok", None
        else:
            decision, status, instruction = "review", "ok" if ok else "invalid_output", None
        case = dict(prompt_id=key[0], sample_id=key[1], tag=r.get("tag"), original_prompt=r["target_prompt"],
                    decision=decision, instruction=instruction, status=status,
                    edit_type=edit_type(instruction) if instruction else None,
                    diagnosis={"decision": decision, "observation": r.get("observation")},
                    source="molmo", runtime_sec=r.get("runtime_sec"))
        cases.append(case)
        stats[decision] += 1
        if decision == "edit":
            stats[f"edit_type:{case['edit_type']}"] += 1
    if a.fill_missing_from:
        from oracle_instructions import image_key
        for line in a.fill_missing_from.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            key = image_key(r["filename"])
            if key in seen:
                continue
            seen.add(key)
            cases.append(dict(prompt_id=key[0], sample_id=key[1], tag=r["tag"], original_prompt=r["prompt"],
                              decision="review", instruction=None, status="not_run", edit_type=None,
                              diagnosis={"decision": "review"}, source="molmo", not_evaluated=True))
            stats["not_run_filled"] += 1
    cases.sort(key=lambda c: (c["prompt_id"], c["sample_id"]))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(cases, indent=1) + "\n")
    print(f"{len(cases)} images -> {a.out}\n{json.dumps(dict(sorted(stats.items())), indent=2)}")


if __name__ == "__main__":
    main()