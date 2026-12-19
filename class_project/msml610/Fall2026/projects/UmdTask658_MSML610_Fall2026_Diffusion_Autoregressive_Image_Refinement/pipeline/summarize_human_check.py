"""Summarize human-check labels per method (unblinds with key.json), with Wilson 95% intervals.

"Confirmed" = satisfies the whole prompt AND acceptable image. "Unsure" answers count as not
confirmed in the strict rate and are dropped in the lenient rate; both are reported.
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * (c - h), 100 * (c + h))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--labels", type=Path, required=True, help="CSV downloaded from index.html")
    p.add_argument("--key", type=Path, required=True)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    key = {it["id"]: it for it in json.loads(a.key.read_text())["items"]}
    rows = {r["item"]: r for r in csv.DictReader(a.labels.open())}
    missing = [i for i in key if not rows.get(i, {}).get("satisfies_prompt") or not rows.get(i, {}).get("acceptable_image")]
    if missing:
        print(f"Warning: {len(missing)} items not fully labeled, e.g. {missing[:5]}; they are excluded")
    by = defaultdict(lambda: defaultdict(int))
    failures = defaultdict(list)
    for i, it in key.items():
        r = rows.get(i)
        if i in missing:
            continue
        m = by[it["method"]]
        m["n"] += 1
        m["prompt_yes"] += r["satisfies_prompt"] == "yes"
        m["prompt_unsure"] += r["satisfies_prompt"] == "unsure"
        m["quality_yes"] += r["acceptable_image"] == "yes"
        both = r["satisfies_prompt"] == "yes" and r["acceptable_image"] == "yes"
        m["confirmed"] += both
        if not both:
            failures[it["method"]].append(dict(item=i, tag=it["tag"], prompt=it["prompt"],
                                               satisfies=r["satisfies_prompt"], acceptable=r["acceptable_image"],
                                               note=r.get("note", "")))
    report = {}
    for name, m in sorted(by.items()):
        n, sure = m["n"], m["n"] - m["prompt_unsure"]
        report[name] = dict(
            labeled=n,
            confirmed_pct=round(100 * m["confirmed"] / n, 1), confirmed_ci95=[round(x, 1) for x in wilson(m["confirmed"], n)],
            satisfies_prompt_pct=round(100 * m["prompt_yes"] / n, 1),
            satisfies_prompt_excluding_unsure_pct=round(100 * m["prompt_yes"] / sure, 1) if sure else None,
            acceptable_image_pct=round(100 * m["quality_yes"] / n, 1), unsure=m["prompt_unsure"],
            not_confirmed=failures[name])
    text = json.dumps(report, indent=2)
    print(text)
    if a.out:
        if a.out.exists():
            raise SystemExit(f"Refusing to overwrite {a.out}")
        a.out.write_text(text + "\n")


if __name__ == "__main__":
    main()