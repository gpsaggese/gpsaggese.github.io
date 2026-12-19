"""Paired comparison of T2I-CompBench scores (original vs. edited conditions, and method vs. method).

Reads each condition's evaluator outputs:
  color     <dir>/color/annotation_blip/vqa_result.json                       (BLIP-VQA)
  spatial   <dir>/spatial/labels/annotation_obj_detection_2d/vqa_result.json  (UniDet)
  numeracy  <dir>/numeracy/annotation_num/vqa_result.json                     (UniDet)

Scores are continuous, so instead of GenEval's repairs/regressions it counts images whose score
went up or down, with an exact two-sided sign test (the continuous analogue of McNemar's test).
Mean is the unweighted mean of the category means (like GenEval macro).

--subset (a JSON list of prompt_id/sample_id) adds a second table restricted to those images, e.g.
the images the GenEval-derived oracle can check (compbench_geneval_oracle.py complete).

If --records is given for a method (its benchmark.py output folder), images the critic kept are
identical files; any score change on them is evaluator noise, reported as `retained_changed`.

  python compare_compbench.py --base compbench_eval/original \
      --method Generic compbench_eval/generic results/compbench_generic \
      --method Qwen compbench_eval/qwen results/compbench_qwen \
      --method Ours compbench_eval/ours results/compbench_ours \
      --pair Ours Qwen --out compbench_table.json
"""
import argparse
import json
import math
from pathlib import Path

RESULT = {"color": "annotation_blip/vqa_result.json",
          "spatial": "labels/annotation_obj_detection_2d/vqa_result.json",
          "numeracy": "annotation_num/vqa_result.json",
          "object": "annotation_blip/vqa_result.json"}  # GenEval single/two-object images (cross-judge)
EPS = 1e-6


def sign_test(up, down):
    n = up + down
    if n == 0:
        return 1.0
    k = min(up, down)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def load(root):
    scores, mappings = {}, {}
    for category, rel in RESULT.items():
        path = Path(root) / category / rel
        if not path.exists():
            continue
        mapping = json.loads((Path(root) / category / "mapping.json").read_text())
        rows = json.loads(path.read_text())
        got = {int(r["question_id"]): float(r["answer"]) for r in rows}
        if set(got) != {int(i) for i in mapping}:
            raise SystemExit(f"{path}: scored {len(got)} images but mapping has {len(mapping)}")
        mappings[category] = {int(i): (m["prompt_id"], m["sample_id"]) for i, m in mapping.items()}
        scores[category] = {mappings[category][i]: s for i, s in got.items()}
    if not scores:
        raise SystemExit(f"No evaluator outputs under {root}")
    return scores, mappings


def retained(records):
    keep = set()
    for f in Path(records).glob("*_*.json"):
        if f.name in ("settings.json", "cases.json"):
            continue
        r = json.loads(f.read_text())
        if r.get("action") == "retained_original":
            keep.add((int(r["prompt_id"]), int(r["sample_id"])))
    return keep


def paired(a, b, categories, keep=None):
    up = down = same = kept_changed = 0
    for c in categories:
        for key, sb in b[c].items():
            d = sb - a[c][key]
            if keep is not None and key in keep:
                kept_changed += abs(d) > EPS
            if d > EPS:
                up += 1
            elif d < -EPS:
                down += 1
            else:
                same += 1
    return dict(improved=up, worsened=down, unchanged=same, p_sign=sign_test(up, down),
                **({"retained_changed": kept_changed} if keep is not None else {}))


def means(scores, categories):
    per = {c: 100 * sum(scores[c].values()) / len(scores[c]) for c in categories if scores[c]}
    return per | {"mean": sum(per.values()) / len(per)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", required=True, help="Exported + evaluated folder of the original images")
    p.add_argument("--method", nargs="+", action="append", required=True, metavar="NAME DIR [RECORDS]",
                   help="Condition name, its exported + evaluated folder, optionally its benchmark.py output")
    p.add_argument("--pair", nargs=2, action="append", default=[], metavar=("A", "B"),
                   help="Also compare method A against method B on the same images")
    p.add_argument("--subset", type=Path, help="JSON list of prompt_id/sample_id for a second, restricted table")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    base, base_map = load(a.base)
    categories = sorted(base)
    loaded, records = {}, {}
    for spec in a.method:
        if len(spec) not in (2, 3):
            raise SystemExit("--method takes NAME DIR [RECORDS]")
        name, root = spec[0], spec[1]
        scores, mapping = load(root)
        if sorted(scores) != categories or mapping != {c: base_map[c] for c in categories}:
            raise SystemExit(f"{name}: categories or image mapping differ from the original")
        records[name] = retained(spec[2]) if len(spec) == 3 else None
        loaded[name] = scores
    report = {"all images": build(base, loaded, records, categories, a.pair)}
    if a.subset:
        keep = {(int(c["prompt_id"]), int(c["sample_id"])) for c in json.loads(a.subset.read_text())}
        cut = lambda sc: {c: {k: v for k, v in sc[c].items() if k in keep} for c in categories}
        report[f"subset ({a.subset.name})"] = build(cut(base), {n: cut(sc) for n, sc in loaded.items()},
                                                    records, categories, a.pair)
    for title, (table, pairs) in report.items():
        show(title, table, pairs, categories)
    if a.out:
        if a.out.exists():
            raise SystemExit(f"Refusing to overwrite {a.out}")
        a.out.write_text(json.dumps({t: dict(table=tb, pairs=pr) for t, (tb, pr) in report.items()}
                                    | {"categories": categories}, indent=2) + "\n")


def build(base, loaded, records, categories, pair_list):
    table = {"Original": means(base, categories) | {"images": sum(len(base[c]) for c in categories)}}
    for name, scores in loaded.items():
        table[name] = means(scores, categories) | paired(base, scores, categories, records[name])
    pairs = {f"{x} vs {y}": paired(loaded[y], loaded[x], categories) for x, y in pair_list}
    return table, pairs


def show(title, table, pairs, categories):
    print(f"\n== {title}: {table['Original']['images']} images")
    cols = categories + ["mean"]
    print(f"{'Instructions from':<20}" + "".join(f"{c:>10}" for c in cols) + f"{'Improved':>10}{'Worse':>8}{'p':>10}")
    for name, row in table.items():
        tail = (f"{row['improved']:>10}{row['worsened']:>8}{row['p_sign']:>10.1e}" if "improved" in row else "")
        print(f"{name:<20}" + "".join(f"{row[c]:>10.2f}" if c in row else f"{'--':>10}" for c in cols) + tail)
        if row.get("retained_changed"):
            print(f"{'':<20}note: {row['retained_changed']} retained (unedited) images changed score: evaluator noise")
    for name, row in pairs.items():
        print(f"{name}: {row['improved']} better / {row['worsened']} worse, sign test p = {row['p_sign']:.1e}")


if __name__ == "__main__":
    main()