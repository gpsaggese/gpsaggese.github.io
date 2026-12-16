"""Rebuild Qwen edit instructions from the diagnoses already saved in a critic JSON.

Re-applies the (fixed) make_instruction template to each stored diagnosis, so template
bugs can be corrected without rerunning the VLM. Decisions are never changed; only the
instruction text of `edit` cases is rewritten. Writes a new file and reports what changed.
"""
import argparse
import hashlib
import json
from pathlib import Path

from create_instructions import make_instruction


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases", type=Path, required=True, help="Existing critic JSON (e.g. qwen8b_all_cases.json)")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise SystemExit(f"Refusing to overwrite {a.out}")
    cases = json.loads(a.cases.read_text())
    changed, by_type = 0, {}
    for c in cases:
        if c["decision"] != "edit":
            continue
        if c.get("diagnosis", {}).get("decision") != "edit":
            raise SystemExit(f"Diagnosis disagrees with decision for {c['prompt_id']}/{c['sample_id']}")
        new = make_instruction(c["diagnosis"])
        if new != c["instruction"]:
            c["instruction_before_rebuild"] = c["instruction"]
            c["instruction"] = new
            changed += 1
            by_type[c["edit_type"]] = by_type.get(c["edit_type"], 0) + 1
    a.out.write_text(json.dumps(cases, indent=2) + "\n")
    a.out.with_suffix(".config.json").write_text(json.dumps(dict(
        source=str(a.cases.resolve()), source_sha256=hashlib.sha256(a.cases.read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        changed=changed, changed_by_type=by_type), indent=2) + "\n")
    print(f"Rewrote {changed} instructions {by_type} -> {a.out}")


if __name__ == "__main__":
    main()