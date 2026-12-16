"""Pool human-check rounds per method and report what the paper needs (CPU, seconds).

  --round LABELS KEY      one labeled round (CSV from index.html + its key.json); repeat for every round
                          of the same generator (method names must match across rounds)
  --method NAME BEFORE AFTER   GenEval JSONLs, to count each method's repairs/regressions (all images)
  --second LABELS KEY     a second annotator's labels for one of the rounds (agreement on that round)

Reports, per method: labeled repairs, confirmed rate with Wilson 95% interval, the rate expected
from its task mix alone (pooled per-task rates of all methods), and human-adjusted net corrections
= repairs x confirmed rate - regressions. Pairs: Fisher exact test on confirmed counts. Agreement:
raw agreement and Cohen's kappa on "confirmed". Confirmed = satisfies prompt AND acceptable image.

  python human_check_pool.py \
      --round $R/human_check_sd15/labels.csv $R/human_check_sd15/key.json \
      --round $R/human_check_sd15_v2/human_check_labels-2.csv $R/human_check_sd15_v2/key.json \
      --method qwen BEFORE.jsonl QWEN_AFTER.jsonl --method ours ... --method oracle ... \
      --pair ours qwen --out $R/human_check_pooled_sd15.json
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

from oracle_instructions import image_key


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


def fisher(a, b, c, d):
    """Two-sided exact test for [[a, b], [c, d]]."""
    n1, n2, k, n = a + b, c + d, a + c, a + b + c + d
    prob = lambda x: math.comb(n1, x) * math.comb(n2, k - x) / math.comb(n, k)
    p0 = prob(a)
    lo, hi = max(0, k - n2), min(k, n1)
    return min(1.0, sum(prob(x) for x in range(lo, hi + 1) if prob(x) <= p0 * (1 + 1e-9)))


def labeled(labels, key):
    items = {it["id"]: it for it in json.loads(Path(key).read_text())["items"]}
    rows = {r["item"]: r for r in csv.DictReader(Path(labels).open())}
    out = {}
    for i, it in items.items():
        r = rows.get(i, {})
        if r.get("satisfies_prompt") and r.get("acceptable_image"):
            out[(it["method"], tuple(it["key"]))] = dict(
                tag=it["tag"], confirmed=r["satisfies_prompt"] == "yes" and r["acceptable_image"] == "yes")
    return out, len(items)


def results(path):
    out = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            out[image_key(r["filename"])] = r["correct"]
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--round", nargs=2, action="append", required=True, metavar=("LABELS", "KEY"))
    p.add_argument("--method", nargs=3, action="append", default=[], metavar=("NAME", "BEFORE", "AFTER"))
    p.add_argument("--pair", nargs=2, action="append", default=[], metavar=("A", "B"))
    p.add_argument("--second", nargs=2, metavar=("LABELS", "KEY"))
    p.add_argument("--out", type=Path)
    a = p.parse_args()

    pool = {}
    for labels, key in a.round:
        got, total = labeled(labels, key)
        if len(got) < total:
            print(f"Warning: {labels}: {total - len(got)} of {total} items unlabeled (excluded)")
        dup = set(got) & set(pool)
        if dup:
            print(f"Warning: {len(dup)} images labeled in more than one round; the later label is used")
        pool.update(got)

    by = defaultdict(list)
    for (method, _), v in pool.items():
        by[method].append(v)
    task = defaultdict(lambda: [0, 0])
    for v in pool.values():
        task[v["tag"]][0] += v["confirmed"]
        task[v["tag"]][1] += 1
    task_rate = {t: k / n for t, (k, n) in task.items()}

    counts = {}
    for name, before, after in a.method:
        b, af = results(before), results(after)
        counts[name] = (sum(not b[k] and af[k] for k in b), sum(b[k] and not af[k] for k in b))

    report = {"per_task_confirmed_pct_all_methods": {t: dict(pct=round(100 * r, 1), n=task[t][1])
                                                     for t, r in sorted(task_rate.items())}}
    print(f"{'method':8s}{'n':>5s}{'conf%':>7s}{'95% CI':>15s}{'mix-expected%':>15s}{'repairs':>9s}{'reg':>5s}{'adj. net':>10s}")
    for m, vs in sorted(by.items()):
        k, n = sum(v["confirmed"] for v in vs), len(vs)
        expected = 100 * sum(task_rate[v["tag"]] for v in vs) / n
        row = dict(labeled=n, confirmed=k, confirmed_pct=round(100 * k / n, 1), ci95=wilson(k, n),
                   task_mix_expected_pct=round(expected, 1))
        if m in counts:
            rep, reg = counts[m]
            row |= dict(repairs=rep, regressions=reg, adjusted_net=round(rep * k / n - reg),
                        adjusted_net_ci95=[round(rep * x / 100 - reg) for x in wilson(k, n)], geneval_net=rep - reg)
        report[m] = row
        print(f"{m:8s}{n:5d}{row['confirmed_pct']:7.1f}{str(row['ci95']):>15s}{expected:15.1f}"
              + (f"{row['repairs']:9d}{row['regressions']:5d}{row['adjusted_net']:10d}" if m in counts else ""))
    for x, y in a.pair:
        kx, nx = sum(v["confirmed"] for v in by[x]), len(by[x])
        ky, ny = sum(v["confirmed"] for v in by[y]), len(by[y])
        pv = fisher(kx, nx - kx, ky, ny - ky)
        report[f"fisher_{x}_vs_{y}"] = round(pv, 4)
        print(f"Fisher {x} vs {y}: {kx}/{nx} vs {ky}/{ny}, p = {pv:.3g}")

    if a.second:
        first = {}
        for labels, key in a.round:
            if Path(key).resolve() == Path(a.second[1]).resolve():
                first, _ = labeled(labels, key)
        if not first:
            raise SystemExit("--second KEY must be one of the --round keys")
        second, _ = labeled(*a.second)
        both = sorted(set(first) & set(second))
        x = [first[i]["confirmed"] for i in both]
        y = [second[i]["confirmed"] for i in both]
        n = len(both)
        po = sum(i == j for i, j in zip(x, y)) / n
        px, py = sum(x) / n, sum(y) / n
        pe = px * py + (1 - px) * (1 - py)
        kappa = (po - pe) / (1 - pe) if pe < 1 else 1.0
        report["agreement"] = dict(images=n, raw_pct=round(100 * po, 1), cohen_kappa=round(kappa, 3),
                                   confirmed_pct_annotator1=round(100 * px, 1), confirmed_pct_annotator2=round(100 * py, 1))
        print(f"Agreement on {n} images: {100 * po:.1f}% raw, Cohen's kappa {kappa:.2f} "
              f"(confirmed {100 * px:.1f}% vs {100 * py:.1f}%)")
    if a.out:
        if a.out.exists():
            raise SystemExit(f"Refusing to overwrite {a.out}")
        a.out.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()