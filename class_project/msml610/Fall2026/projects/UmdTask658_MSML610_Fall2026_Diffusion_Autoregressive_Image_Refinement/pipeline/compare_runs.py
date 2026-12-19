"""Paired comparison of two GenEval result JSONLs on the same (prompt, sample) IDs.

compare: repairs/regressions, exact McNemar p, per-task deltas.
gate:    hybrid = AFTER where the critic decided 'edit', BEFORE elsewhere
         (valid because GenEval scores every image independently; no new images).
Standard library only.
"""
import argparse
import json
from collections import Counter, defaultdict
from math import comb
from pathlib import Path


def load(path):
    out = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        f = Path(r['filename'])
        key = (int(f.parent.parent.name), int(f.stem))
        assert key not in out, f'Duplicate result {key} in {path}'
        assert isinstance(r['correct'], bool)
        out[key] = (r['tag'], r['correct'])
    return out


def mcnemar(b, c):
    n, k = b + c, min(b, c)
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def summary(results):
    by = defaultdict(list)
    for tag, ok in results.values():
        by[tag].append(ok)
    tasks = {t: sum(v) / len(v) for t, v in sorted(by.items())}
    return {'macro': sum(tasks.values()) / len(tasks),
            'micro': sum(ok for _, ok in results.values()) / len(results), 'tasks': tasks}


def compare(before, after):
    assert before.keys() == after.keys(), 'ID sets differ; refuse partial comparison'
    for k in before:
        assert before[k][0] == after[k][0], f'Tag mismatch {k}'
    flips = Counter()
    for k in before:
        flips[(before[k][1], after[k][1])] += 1
    b, c = flips[(False, True)], flips[(True, False)]
    s0, s1 = summary(before), summary(after)
    return {'repairs': b, 'regressions': c, 'mcnemar_exact_p': mcnemar(b, c),
            'net_images': b - c, 'images': len(before),
            'delta_macro_pp': 100 * (s1['macro'] - s0['macro']),
            'delta_micro_pp': 100 * (s1['micro'] - s0['micro']),
            'delta_task_pp': {t: 100 * (s1['tasks'][t] - s0['tasks'][t]) for t in s0['tasks']},
            'before': s0, 'after': s1}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['compare', 'gate'])
    p.add_argument('--before', required=True, help='Original-image GenEval JSONL')
    p.add_argument('--after', required=True, help='Edited or fine-tuned GenEval JSONL')
    p.add_argument('--critic', help="Critic JSON list with prompt_id, sample_id, decision (gate mode)")
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    before, after = load(a.before), load(a.after)
    if a.mode == 'gate':
        assert a.critic, '--critic is required in gate mode'
        decisions = {(c['prompt_id'], c['sample_id']): c['decision'] for c in json.loads(Path(a.critic).read_text())}
        assert decisions.keys() == before.keys(), 'Critic must cover every image'
        after = {k: (after[k] if decisions[k] == 'edit' else before[k]) for k in before}
        print(f"Hybrid uses AFTER for {sum(d == 'edit' for d in decisions.values())} edited images")
    report = compare(before, after)
    text = json.dumps(report, indent=2)
    print(text)
    if a.out:
        assert not a.out.exists(), 'Choose a new output file'
        a.out.write_text(text + '\n')


if __name__ == '__main__':
    main()