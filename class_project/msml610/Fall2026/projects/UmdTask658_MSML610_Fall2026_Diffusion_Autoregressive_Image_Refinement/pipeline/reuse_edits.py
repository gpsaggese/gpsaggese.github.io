"""End-to-end row for a critic with as little editing as possible (CPU only).

VAREdit is called with a fixed seed for every image, so its output depends only on the image and the
instruction. The structured critics render instructions with the same templates as the oracle, so
whenever a critic's instruction is word-for-word the same as one already edited (oracle, ours), the
existing edited image and its GenEval verdict are reused; keep/review images keep the original.

  plan    sort every image into: original (keep/review), <reused run>, or todo (needs editing);
          writes plan.json and todo_cases.json (benchmark.py --mode manual input)
  merge   after editing the todo images and scoring them with GenEval, assemble the full
          2,212-row GenEval JSONL for the critic (input to paper_checks.py)

  python reuse_edits.py plan --cases ZS_CRITIC.json --before-results $R/results/sd15_baseline_retry1.jsonl \
      --reuse oracle $R/runs/edit/sd15_oracle_v1 --reuse ours $R/runs/edit/sd15_critic_lora400_v1 --out $R/zeroshot_e2e
  python reuse_edits.py merge --plan $R/zeroshot_e2e/plan.json --before-results ... \
      --reuse oracle ORACLE_AFTER.jsonl --reuse ours OURS_AFTER.jsonl --new NEW_AFTER.jsonl --out MERGED.jsonl
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from oracle_instructions import image_key


def rows(path):
    out = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            out[image_key(r["filename"])] = r
    return out


def fresh(path):
    path = Path(path)
    if path.exists():
        raise SystemExit(f"Refusing to overwrite {path}")
    return path


def plan(a):
    before = rows(a.before_results)
    cases = {(int(c["prompt_id"]), int(c["sample_id"])): c for c in json.loads(Path(a.cases).read_text())}
    if set(cases) != set(before):
        raise SystemExit(f"Critic file covers {len(cases)} images, the original run {len(before)}")
    runs = []
    for name, run in a.reuse:
        edited = {}
        for k in before:
            path = Path(run) / f"{k[0]:05d}_{k[1]:04d}.json"
            if not path.exists():          # runs that edited only some images (e.g. a todo run)
                continue
            rec = json.loads(path.read_text())
            if rec.get("action") == "edited":
                edited[k] = (rec.get("instruction") or "").strip()
        runs.append((name, edited))
    plan_out, todo = {}, []
    for k in sorted(before):
        c = cases[k]
        instr = (c.get("instruction") or "").strip()
        if c.get("decision") != "edit" or not instr:
            src = "original"
        else:
            src = next((name for name, edited in runs if edited.get(k) == instr), "todo")
            if src == "todo":
                todo.append(dict(prompt_id=k[0], sample_id=k[1], decision="edit", instruction=instr))
        plan_out[f"{k[0]}/{k[1]}"] = src
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fresh(out / "plan.json").write_text(json.dumps(plan_out, indent=1))
    fresh(out / "todo_cases.json").write_text(json.dumps(todo, indent=1))
    counts = Counter(plan_out.values())
    print(f"{len(plan_out)} images: " + ", ".join(f"{s} {n}" for s, n in counts.most_common()))
    fails = [k for k in before if not before[k]["correct"]]
    print(f"  on the {len(fails)} failures: " + ", ".join(
        f"{s} {n}" for s, n in Counter(plan_out[f'{k[0]}/{k[1]}'] for k in fails).most_common()))
    print(f"-> {out}/todo_cases.json: {len(todo)} images still need VAREdit")


def merge(a):
    before = rows(a.before_results)
    plan_in = json.loads(Path(a.plan).read_text())
    sources = {name: rows(path) for name, path in a.reuse or []}
    sources["original"] = before
    sources["todo"] = rows(a.new) if a.new else {}
    merged = []
    for key, src in plan_in.items():
        k = tuple(int(x) for x in key.split("/"))
        if k not in sources[src]:
            raise SystemExit(f"{key}: no GenEval row in source '{src}'")
        merged.append(sources[src][k])
    fresh(a.out).write_text("".join(json.dumps(r) + "\n" for r in merged))
    print(f"{len(merged)} rows -> {a.out} ({Counter(plan_in.values())})")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("plan")
    s.add_argument("--cases", required=True, help="The critic's output (critic_infer.py), all images")
    s.add_argument("--before-results", required=True)
    s.add_argument("--reuse", nargs=2, action="append", required=True, metavar=("NAME", "RUN_DIR"))
    s.add_argument("--out", required=True)
    s = sub.add_parser("merge")
    s.add_argument("--plan", required=True)
    s.add_argument("--before-results", required=True)
    s.add_argument("--reuse", nargs=2, action="append", metavar=("NAME", "AFTER_RESULTS"))
    s.add_argument("--new", help="GenEval JSONL of the todo edits")
    s.add_argument("--out", required=True)
    a = p.parse_args()
    {"plan": plan, "merge": merge}[a.cmd](a)


if __name__ == "__main__":
    main()