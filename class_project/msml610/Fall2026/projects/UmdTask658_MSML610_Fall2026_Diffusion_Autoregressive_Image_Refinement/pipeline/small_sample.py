"""Small-sample helpers for the image-blind control and the resample baseline (CPU only).

  select           pick N GenEval prompts (stratified by task, seeded) and keep ALL their samples;
                   writes ids.json and original.jsonl (the baseline GenEval rows for those images)
  filter           restrict a critic case JSON or a GenEval JSONL to ids.json (so score_critic.py
                   and comparisons see exactly the same images)
  resample-prep    metadata.jsonl for generate.py with only the selected prompts + prompt_map.json
  resample-view    symlink view of the generated run under the ORIGINAL prompt ids (for GenEval)
  resample-score   resample vs edit on the same images:
                     oracle-flagged resample  every GenEval failure is regenerated once
                     <name> resample          images the critic marks `edit` are regenerated
                     <name> edit              the existing edited result (VAREdit), restricted to ids
                   Sample j of the new run (different seed) replaces original sample j.

  python small_sample.py select --results $R/results/sd15_baseline_retry1.jsonl --prompts 150 --out $S
  python small_sample.py filter --ids $S/ids.json IN.json OUT.json
  python small_sample.py resample-prep --before-run $R/runs/baseline/sd15 --ids $S/ids.json --out $S/resample
  python small_sample.py resample-view --gen-run $S/resample/gen --map $S/resample/prompt_map.json --out $S/resample/view
  python small_sample.py resample-score --before $S/original.jsonl --resample $S/resample/view_geneval.jsonl \
      --decisions qwen QWEN_CASES.json --decisions ours OURS_CASES.json \
      --edited qwen QWEN_AFTER.jsonl --edited ours OURS_AFTER.jsonl --edited oracle ORACLE_AFTER.jsonl
"""
import argparse
import json
import os
import random
from collections import defaultdict
from pathlib import Path

from oracle_instructions import image_key
from run_metadata import read_metadata

TASKS = ("single_object", "two_object", "counting", "colors", "position", "color_attr")


def rows(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def by_key(path):
    out = {}
    for r in rows(path):
        k = image_key(r["filename"])
        if k in out:
            raise SystemExit(f"Duplicate image {k} in {path}")
        out[k] = r
    return out


def load_ids(path):
    return {(int(c["prompt_id"]), int(c["sample_id"])) for c in json.loads(Path(path).read_text())}


def fresh(path):
    path = Path(path)
    if path.exists():
        raise SystemExit(f"Refusing to overwrite {path}")
    return path


def select(a):
    res = by_key(a.results)
    tag_of = {}
    for (pid, _), r in res.items():
        tag_of[pid] = r["tag"]
    prompts = defaultdict(list)
    for pid, tag in sorted(tag_of.items()):
        prompts[tag].append(pid)
    total = len(tag_of)
    rng = random.Random(a.seed)
    chosen = []
    for tag in sorted(prompts):
        k = max(1, round(a.prompts * len(prompts[tag]) / total))
        chosen += rng.sample(prompts[tag], min(k, len(prompts[tag])))
    chosen = set(chosen)
    keys = sorted(k for k in res if k[0] in chosen)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fresh(out / "ids.json").write_text(json.dumps([dict(prompt_id=p, sample_id=s) for p, s in keys], indent=1))
    with fresh(out / "original.jsonl").open("w") as f:
        for k in keys:
            f.write(json.dumps(res[k]) + "\n")
    print(f"{len(chosen)} prompts, {len(keys)} images -> {out}/ids.json, original.jsonl (seed {a.seed})")
    for tag in TASKS:
        ks = [k for k in keys if res[k]["tag"] == tag]
        if ks:
            print(f"  {tag:14s} {len(ks):4d} images, {sum(not res[k]['correct'] for k in ks):4d} failed")


def filt(a):
    ids = load_ids(a.ids)
    src, dst = Path(a.input), fresh(a.output)
    if src.suffix == ".jsonl":
        kept = [r for r in rows(src) if image_key(r["filename"]) in ids]
        dst.write_text("".join(json.dumps(r) + "\n" for r in kept))
    else:
        kept = [c for c in json.loads(src.read_text()) if (int(c["prompt_id"]), int(c["sample_id"])) in ids]
        dst.write_text(json.dumps(kept, indent=1))
    if len(kept) != len(ids):
        raise SystemExit(f"{src}: {len(kept)} of {len(ids)} selected images found")
    print(f"{len(kept)} images -> {dst}")


def resample_prep(a):
    ids = load_ids(a.ids)
    pids = sorted({p for p, _ in ids})
    samples = {len([s for p2, s in ids if p2 == p]) for p in pids}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with fresh(out / "metadata.jsonl").open("w") as f:
        for pid in pids:
            meta = read_metadata(Path(a.before_run) / f"{pid:05d}")
            f.write(json.dumps(meta) + "\n")
    fresh(out / "prompt_map.json").write_text(json.dumps({i: pid for i, pid in enumerate(pids)}, indent=1))
    print(f"{len(pids)} prompts -> {out}/metadata.jsonl; generate {max(samples)} samples per prompt")


def resample_view(a):
    mapping = {int(i): int(p) for i, p in json.loads(Path(a.map).read_text()).items()}
    view = Path(a.out)
    view.mkdir(parents=True, exist_ok=False)
    for i, pid in mapping.items():
        src = (Path(a.gen_run) / f"{i:05d}").resolve()
        if not (src / "metadata.jsonl").exists():
            raise SystemExit(f"Missing generated prompt folder {src}")
        dst = view / f"{pid:05d}"
        dst.mkdir()
        os.symlink(src / "metadata.jsonl", dst / "metadata.jsonl")
        os.symlink(src / "samples", dst / "samples")
    print(f"{len(mapping)} prompts linked under original ids -> {view}")


def score(before, after, keys):
    by = defaultdict(list)
    for k in keys:
        by[before[k]["tag"]].append(after[k])
    tasks = [t for t in TASKS if by[t]]
    up = sum(not before[k]["correct"] and after[k] for k in keys)
    down = sum(before[k]["correct"] and not after[k] for k in keys)
    return dict(macro=round(100 * sum(sum(by[t]) / len(by[t]) for t in tasks) / len(tasks), 1),
                micro=round(100 * sum(after[k] for k in keys) / len(keys), 1), repairs=up, regressions=down)


def resample_score(a):
    before = by_key(a.before)
    keys = sorted(before)
    new = by_key(a.resample)
    missing = [k for k in keys if k not in new]
    if missing:
        raise SystemExit(f"Resample results miss {len(missing)} images, e.g. {missing[:3]}")
    orig = {k: before[k]["correct"] for k in keys}
    rows_out = {"original": orig,
                "oracle-flagged resample": {k: new[k]["correct"] if not orig[k] else True for k in keys}}
    for name, path in a.decisions or []:
        cases = {(int(c["prompt_id"]), int(c["sample_id"])): c["decision"] for c in json.loads(Path(path).read_text())}
        rows_out[f"{name} resample"] = {k: new[k]["correct"] if cases[k] == "edit" else orig[k] for k in keys}
        edits = sum(cases[k] == "edit" for k in keys)
        rows_out[f"{name} edit rate"] = edits
    for name, path in a.edited or []:
        res = by_key(path)
        rows_out[f"{name} edit (VAREdit)"] = {k: res[k]["correct"] for k in keys}
    fails = [k for k in keys if not orig[k]]
    report = {"images": len(keys), "failures": len(fails)}
    print(f"{len(keys)} images, {len(fails)} failures\n{'':28s}{'macro':>7s}{'micro':>7s}{'rep':>6s}{'reg':>6s}")
    for name, after in rows_out.items():
        if isinstance(after, int):
            report[name] = after
            continue
        s = score(before, after, keys)
        s["repair_rate_by_task"] = {t: round(100 * sum(after[k] for k in fails if before[k]["tag"] == t)
                                             / max(1, sum(before[k]["tag"] == t for k in fails)), 1)
                                    for t in TASKS if any(before[k]["tag"] == t for k in fails)}
        report[name] = s
        print(f"{name:28s}{s['macro']:7.1f}{s['micro']:7.1f}{s['repairs']:6d}{s['regressions']:6d}")
    print("\nRepair rate among failures by task (%):")
    tasks = [t for t in TASKS if any(before[k]["tag"] == t for k in fails)]
    print(f"{'':28s}" + "".join(f"{t[:9]:>10s}" for t in tasks))
    for name, s in report.items():
        if isinstance(s, dict) and name != "original":
            print(f"{name:28s}" + "".join(f"{s['repair_rate_by_task'][t]:10.1f}" for t in tasks))
    if a.out:
        fresh(a.out).write_text(json.dumps(report, indent=1) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--results", required=True)
    s.add_argument("--prompts", type=int, default=150)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", required=True)
    s = sub.add_parser("filter")
    s.add_argument("--ids", required=True)
    s.add_argument("input")
    s.add_argument("output")
    s = sub.add_parser("resample-prep")
    s.add_argument("--before-run", required=True)
    s.add_argument("--ids", required=True)
    s.add_argument("--out", required=True)
    s = sub.add_parser("resample-view")
    s.add_argument("--gen-run", required=True)
    s.add_argument("--map", required=True)
    s.add_argument("--out", required=True)
    s = sub.add_parser("resample-score")
    s.add_argument("--before", required=True, help="original.jsonl from select")
    s.add_argument("--resample", required=True, help="GenEval JSONL of the resample view")
    s.add_argument("--decisions", nargs=2, action="append", metavar=("NAME", "CASES"))
    s.add_argument("--edited", nargs=2, action="append", metavar=("NAME", "AFTER_JSONL"))
    s.add_argument("--out")
    a = p.parse_args()
    {"select": select, "filter": filt, "resample-prep": resample_prep, "resample-view": resample_view,
     "resample-score": resample_score}[a.cmd](a)


if __name__ == "__main__":
    main()