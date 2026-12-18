"""Categorize the editor gap: why images stay wrong even with ORACLE instructions (CPU, seconds).

For every original failure that received an oracle edit, GenEval's failure reasons before and after
editing are parsed with the oracle's own parser (oracle_instructions.parse_reasons) and compared per
object class:

  Per requirement (one row per original issue; an image can have several):
    resolved        the class has no remaining issue after editing
    not executed    the same issue remains (object still missing / extra / miscolored / misplaced)
    mis-executed    the class now fails differently (e.g. added but on the wrong side or in the
                    wrong color; added too many; recolored to the wrong color)
  Per unrepaired image (flags are not exclusive; the exclusive primary cause follows the order below):
    failed insertion      a missing object is still missing
    failed removal        an extra object is still there
    failed recolor        a miscolored object keeps the wrong color
    failed move           a misplaced object is still misplaced
    mis-executed edit     the edit changed the target but produced a new error on it
    unintended change     a class that was correct before now fails (side effect on the rest of the scene)
  Optionally (--before-run): mean absolute pixel difference between original and edited image, and
  the share of unrepaired images the editor left nearly unchanged.

GenEval sees only the prompt's objects, counts, colors and relations, so "unintended change" covers
damage to those, not every change to the scene.

  python editor_failures.py --before $R/results/sd15_baseline_retry1.jsonl \
      --after $R/results/sd15_oracle_v1_after.jsonl --edit-run $R/runs/edit/sd15_oracle_v1 \
      --before-run $R/runs/baseline/sd15 --out $R/editor_failures_sd15.json
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from oracle_instructions import image_key, parse_reasons

KIND_EDIT = {"missing": "insertion", "no_target": "insertion", "excess": "removal",
             "wrong_color": "recolor", "wrong_relation": "move"}
PRIMARY = ("failed insertion", "failed removal", "failed recolor", "failed move",
           "mis-executed edit", "unintended change")
FAILED_FLAG = {"insertion": "failed insertion", "removal": "failed removal",
               "recolor": "failed recolor", "move": "failed move"}


def load(path):
    out = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            out[image_key(r["filename"])] = r
    return out


def by_class(reason):
    issues, unparsed = parse_reasons(reason)
    if unparsed:
        raise SystemExit(f"Unparsed GenEval reason: {unparsed}")
    out = defaultdict(dict)
    for i in issues:
        out[i["cls"]][i["kind"]] = i
    return out


def pixel_mad(a, b):
    import numpy as np
    from PIL import Image
    with Image.open(a) as x, Image.open(b) as y:
        x, y = x.convert("RGB"), y.convert("RGB")
        if x.size != y.size:
            y = y.resize(x.size, Image.LANCZOS)
        return float(np.abs(np.asarray(x, dtype=np.float32) - np.asarray(y, dtype=np.float32)).mean())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--before", required=True, help="GenEval JSONL of the original images")
    p.add_argument("--after", required=True, help="GenEval JSONL after editing with oracle instructions")
    p.add_argument("--edit-run", type=Path, required=True, help="benchmark.py output folder of the oracle run")
    p.add_argument("--before-run", type=Path, help="Original run folder; enables the pixel-change check")
    p.add_argument("--unchanged-mad", type=float, default=3.0,
                   help="Mean absolute pixel difference (0-255) below which an edit counts as 'nearly unchanged'")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    before, after = load(a.before), load(a.after)
    if set(before) != set(after):
        raise SystemExit(f"before covers {len(before)} images, after {len(after)}")

    failures = [k for k in sorted(before) if not before[k]["correct"]]
    per_issue = defaultdict(Counter)                # edit type -> resolved / not executed / mis-executed
    flags, primary, by_task, paper = Counter(), Counter(), defaultdict(Counter), Counter()
    not_edited, mads, unchanged = 0, [], 0
    unrepaired = 0
    for k in failures:
        rec = json.loads((a.edit_run / f"{k[0]:05d}_{k[1]:04d}.json").read_text())
        if rec.get("action") != "edited":
            not_edited += 1                         # oracle sent it to review (duplicate detections)
            continue
        old = by_class(before[k]["reason"])
        new = {} if after[k]["correct"] else by_class(after[k]["reason"])
        image_flags = set()
        for cls, kinds in old.items():
            for kind in kinds:
                edit = KIND_EDIT[kind]
                if cls not in new:
                    per_issue[edit]["resolved"] += 1
                elif kind == "wrong_color" and kind in new[cls] and new[cls][kind]["found"] != kinds[kind]["found"]:
                    per_issue[edit]["mis-executed"] += 1   # recolored, but to the wrong color
                    image_flags |= {"mis-executed edit", "mis-executed recolor"}
                elif kind in new[cls]:
                    per_issue[edit]["not executed"] += 1
                    image_flags.add(FAILED_FLAG[edit])
                else:
                    per_issue[edit]["mis-executed"] += 1
                    image_flags |= {"mis-executed edit", f"mis-executed {edit}"}
                    if edit == "insertion" and "wrong_color" in new[cls]:
                        image_flags.add("mis-executed recolor")   # added, but in the wrong color
        if any(cls not in old for cls in new):
            image_flags.add("unintended change")
        if after[k]["correct"]:
            continue
        unrepaired += 1
        tag = before[k]["tag"]
        by_task[tag]["unrepaired"] += 1
        for f in image_flags:
            flags[f] += 1
            by_task[tag][f] += 1
        if image_flags & {"failed recolor", "mis-executed recolor"}:
            paper["attribute"] += 1
        if image_flags & {"failed move", "mis-executed move"} or (
                "mis-executed insertion" in image_flags and any("wrong_relation" in v for v in new.values())):
            paper["move"] += 1
        first = next((f for f in PRIMARY if f in image_flags), "other")
        primary[first] += 1
        if a.before_run:
            mad = pixel_mad(a.before_run / f"{k[0]:05d}" / "samples" / f"{k[1]:04d}.png",
                            a.edit_run / "after" / f"{k[0]:05d}" / "samples" / f"{k[1]:04d}.png")
            mads.append(mad)
            unchanged += mad < a.unchanged_mad

    pct = lambda n, d: round(100 * n / d, 1) if d else None
    edited = len(failures) - not_edited
    result = dict(
        failures=len(failures), sent_to_review=not_edited, edited=edited,
        repaired=edited - unrepaired, unrepaired=unrepaired,
        unrepaired_pct_of_failures=pct(unrepaired + not_edited, len(failures)),
        per_edit_type={e: dict(c) | dict(n=sum(c.values()), resolved_pct=pct(c["resolved"], sum(c.values())))
                       for e, c in sorted(per_issue.items())},
        unrepaired_flags={f: dict(images=flags[f], pct=pct(flags[f], unrepaired)) for f in sorted(flags)},
        unrepaired_primary={f: dict(images=primary[f], pct=pct(primary[f], unrepaired)) for f in (*PRIMARY, "other")},
        by_task={t: dict(c) for t, c in sorted(by_task.items())},
        # The four categories used in the paper (image level, not exclusive, share of unrepaired images).
        paper_categories={name: dict(images=n, pct=pct(n, unrepaired)) for name, n in [
            ("failed insertion (object still missing)", flags["failed insertion"]),
            ("incorrect attribute modification (wrong or unchanged color)", paper["attribute"]),
            ("failed move (object still misplaced, or added on the wrong side)", paper["move"]),
            ("unintended change (a requirement met before is now violated)", flags["unintended change"])]})
    if mads:
        mads.sort()
        result["pixel_change_unrepaired"] = dict(
            median_mad=round(mads[len(mads) // 2], 2), threshold=a.unchanged_mad,
            nearly_unchanged=unchanged, nearly_unchanged_pct=pct(unchanged, len(mads)))
    text = json.dumps(result, indent=1)
    print(text)
    if a.out:
        if a.out.exists():
            raise SystemExit(f"Refusing to overwrite {a.out}")
        a.out.write_text(text + "\n")


if __name__ == "__main__":
    main()