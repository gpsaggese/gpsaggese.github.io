"""Reviewer checks computed from existing GenEval result files (CPU only, seconds).

For every method given (each a GenEval JSONL of the edited images, same 2,212 images):
  1. Macro / micro, repairs / regressions and exact McNemar p against the ORIGINAL images and,
     paired, against the BASELINE method (--baseline), i.e. the p-values a reviewer wants in Table 1.
  2. The same numbers split by whether the image's prompt uses objects seen in critic training
     (pilot classes): unseen (none), mixed (some), seen (all).
  3. Repairs the ORACLE misses: images a method repairs that the oracle's edit does not.
  4. Optionally everything restricted to a subset of images (e.g. the 2,077 Molmo processed).

  python paper_checks.py --before results/sd15_baseline_retry1.jsonl \
      --method qwen results/sd15_qwen_fixed_after_v1.jsonl \
      --method ours results/sd15_critic_lora400_after_v1.jsonl \
      --method oracle results/sd15_oracle_v1_after.jsonl \
      --baseline qwen --oracle oracle --pilot data/pilot_v3/train.jsonl data/pilot_v3/dev.jsonl \
      --out paper_checks_sd15.json
"""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from oracle_instructions import image_key

TASKS = ("single_object", "two_object", "counting", "colors", "position", "color_attr")


def load(path):
    out = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            meta = json.loads(r["metadata"]) if isinstance(r["metadata"], str) else r["metadata"]
            out[image_key(r["filename"])] = dict(correct=bool(r["correct"]), tag=r["tag"],
                                                 classes={i["class"] for i in meta["include"]})
    return out


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def scores(results, keys):
    by = defaultdict(list)
    for k in keys:
        by[results[k]["tag"]].append(results[k]["correct"])
    tasks = [t for t in TASKS if by[t]]
    return dict(macro=round(100 * sum(sum(by[t]) / len(by[t]) for t in tasks) / len(tasks), 2) if tasks else None,
                micro=round(100 * sum(results[k]["correct"] for k in keys) / len(keys), 2) if keys else None,
                images=len(keys))


def paired(a, b, keys):
    up = sum(not a[k]["correct"] and b[k]["correct"] for k in keys)
    down = sum(a[k]["correct"] and not b[k]["correct"] for k in keys)
    return dict(repairs=up, regressions=down, p=float(f"{mcnemar(up, down):.2e}"))


def report(before, methods, keys, baseline):
    out = {"original": scores(before, keys)}
    for name, res in methods.items():
        row = scores(res, keys) | {"vs_original": paired(before, res, keys)}
        if baseline and name != baseline:
            row["vs_baseline"] = paired(methods[baseline], res, keys)
        out[name] = row
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--before", required=True)
    p.add_argument("--method", nargs=2, action="append", required=True, metavar=("NAME", "RESULTS"))
    p.add_argument("--baseline", help="Method name to pair every other method against")
    p.add_argument("--oracle", help="Method name of the oracle (for missed-repair counts)")
    p.add_argument("--pilot", nargs="*", default=[], help="Pilot train/dev metadata JSONL (training classes)")
    p.add_argument("--subset", help="JSON list of {prompt_id, sample_id} to restrict to (e.g. Molmo's images)")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    before = load(a.before)
    methods = {name: load(path) for name, path in a.method}
    for name, res in methods.items():
        if set(res) != set(before):
            raise SystemExit(f"{name}: covers {len(res)} images, the original has {len(before)}")
    keys = sorted(before)
    if a.subset:
        sub = {(int(c["prompt_id"]), int(c["sample_id"])) for c in json.loads(Path(a.subset).read_text())}
        keys = [k for k in keys if k in sub]
    result = {"all": report(before, methods, keys, a.baseline)}

    if a.pilot:
        pilot = set()
        for f in a.pilot:
            for line in Path(f).read_text().splitlines():
                if line.strip():
                    pilot |= {i["class"] for i in json.loads(line).get("include", [])}
        split = defaultdict(list)
        for k in keys:
            cls = before[k]["classes"]
            split["unseen" if not cls & pilot else ("seen" if cls <= pilot else "mixed")].append(k)
        result["pilot_classes"] = len(pilot)
        result["by_object_split"] = {s: report(before, methods, ks, a.baseline) for s, ks in sorted(split.items())}

    if a.oracle:
        orc = methods[a.oracle]
        result["oracle_misses"] = {
            name: dict(repaired_by_method=sum(not before[k]["correct"] and res[k]["correct"] for k in keys),
                       not_repaired_by_oracle=sum(not before[k]["correct"] and res[k]["correct"] and not orc[k]["correct"]
                                                  for k in keys))
            for name, res in methods.items() if name != a.oracle}

    text = json.dumps(result, indent=1)
    print(text)
    if a.out:
        if a.out.exists():
            raise SystemExit(f"Refusing to overwrite {a.out}")
        a.out.write_text(text + "\n")


if __name__ == "__main__":
    main()