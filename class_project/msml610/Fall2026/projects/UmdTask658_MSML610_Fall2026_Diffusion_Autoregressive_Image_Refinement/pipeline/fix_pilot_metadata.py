"""Rewrite pilot metadata to match official GenEval conventions.

- Position constraints always reference an EARLIER include entry (official form).
- 'exclude' (upper counts) kept only for prompts tagged counting, as in official GenEval.
- Retag: single colored object -> colors; two uncounted single objects -> two_object;
  position + color -> color_position (custom tag; not an official category).
Writes a NEW file; never edits the input in place.
"""
import argparse
import json
from collections import Counter
from pathlib import Path


def backward(include):
    include = [dict(o) for o in include]
    for i, o in enumerate(include):
        if 'position' in o and o['position'][1] > i:
            rel, j = o['position']
            # Move the referenced object in front; this object now references index 0.
            target = include[j]
            others = [x for k, x in enumerate(include) if k not in (i, j)]
            assert not others, 'Only two-object position prompts are supported'
            moved = dict(o)
            moved['position'] = [rel, 0]
            return [target, moved]
    return include


def retag(r):
    inc = r['include']
    colored = any('color' in o for o in inc)
    positioned = any('position' in o for o in inc)
    if positioned:
        return 'color_position' if colored else 'position'
    if r['tag'] == 'counting':
        if len(inc) == 1 and inc[0]['count'] == 1 and colored:
            return 'colors'
        if len(inc) == 2 and all(o['count'] == 1 for o in inc) and not colored:
            return 'two_object'
    return r['tag']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    assert not a.out.exists(), 'Choose a new output file'
    rows = [json.loads(s) for s in a.input.read_text().splitlines() if s.strip()]
    out, stats = [], Counter()
    for r in rows:
        new = {'tag': retag(r), 'include': backward(r['include']), 'prompt': r['prompt']}
        if new['tag'] == 'counting' and r.get('exclude'):
            new['exclude'] = r['exclude']
        for i, o in enumerate(new['include']):
            if 'position' in o:
                assert o['position'][1] < i, f'Forward index remains: {r["prompt"]}'
        stats[(r['tag'], new['tag'])] += 1
        stats['exclude_dropped'] += bool(r.get('exclude')) and 'exclude' not in new
        out.append(new)
    a.out.write_text(''.join(json.dumps(r) + '\n' for r in out))
    print(json.dumps({f'{k[0]}->{k[1]}' if isinstance(k, tuple) else k: v for k, v in stats.items()}, indent=2))


if __name__ == '__main__':
    main()