"""
Build blind labeling sheets that test whether injected violations look real,
and score the labels (experiment B2).

A sheet has 40 short pieces of code for one rule, each with one violation
line marked `>>`. Half are violations our injector added to clean code, half
are real violations from the pinned standard library. People, and a model,
label each piece "added" or "real" without seeing the key.

- bare_except: 10 "natural" pieces (an existing handler made bare), 10
  "synthetic" pieces (a line wrapped in `try:` / `except:` / `pass`) and 20
  real bare `except:`
- docstring_params: 20 "added_param" pieces and 20 real undocumented
  parameters

Every piece is cut from one top-level chunk (function, class or statement)
of one file, the injected ones included, so a piece never spans two files.
Bare `except:` pieces show up to 6 lines above and below the violation.
Docstring pieces show the `def` line through the end of the docstring.

Files written by `write_sheet` for each rule:
- sheet_<rule>.md: the pieces to read, in shuffled order
- labels_<rule>.csv: the ids with an empty label column, one copy per rater
- items_<rule>.json: the ids and pieces, for the model rater (no answers)
- key_<rule>.csv: the answers, kept away from the raters until they finish

Example:

> python validity_lib.py build --rule bare_except --out_dir results/validity
> python validity_lib.py judge --rule bare_except \
    --out_dir results/validity --provider anthropic \
    --model claude-haiku-5-5 --dry_run
> python validity_lib.py score --rule bare_except \
    --out_dir results/validity \
    --labels results/validity/labels_bare_except_mohan.csv \
    results/validity/labels_bare_except_yash.csv

Import as:

import validity_lib as vallib
"""

import argparse
import ast
import csv
import dataclasses
import hashlib
import json
import logging
import math
import pathlib
import random
import re
import sysconfig
import textwrap
from typing import Dict, List, Optional, Sequence, Tuple

import checker_lib as chelib
import inject_lib as injlib
import llm_client as llmcli

_LOG = logging.getLogger(__name__)

# Pieces of each kind on one sheet. "real" pieces come from the standard
# library, the other kinds from our injector.
SHEET_KINDS: Dict[str, Dict[str, int]] = {
    "bare_except": {"natural": 10, "synthetic": 10, "real": 20},
    "docstring_params": {"added_param": 20, "real": 20},
}
# How each rule is described to the raters (people and model).
RULE_SHORT: Dict[str, str] = {
    "bare_except": (
        "a bare `except:` clause (an `except` with no exception type) is not "
        "allowed"
    ),
    "docstring_params": (
        "a function with a docstring must mention each of its parameters "
        "(except `self` and `cls`) by name in that docstring"
    ),
}
# The two labels a rater can give.
LABELS = ("added", "real")
# Prefix of the item ids of each rule.
_ID_PREFIX = {"bare_except": "BE", "docstring_params": "DP"}
# Lines shown above and below a bare `except:`.
_CONTEXT = 6
# Most lines shown for a docstring piece, the `def` line included.
_MAX_DOC_LINES = 25
# Gutter of the marked line and of the other lines.
_MARK = ">> "
_NO_MARK = "   "


# #############################################################################
# Pieces
# #############################################################################


@dataclasses.dataclass(frozen=True)
class Item:
    """
    One piece of code to label.
    """

    # Id shown to the raters, e.g. "BE07".
    id: str
    # "added" or "real".
    truth: str
    # "natural", "synthetic", "added_param", or "real".
    kind: str
    # The piece, with the violation line marked by `_MARK`.
    code: str
    # Where the piece comes from, for the key only.
    source: str


def _piece_lines(chunk: str, site_line: int, rule: str) -> Tuple[int, int, bool]:
    """
    Return (first line, last line, cut) of the piece shown for a violation.

    Lines are 1-based lines of `chunk`, both included. `cut` is True when a
    docstring piece was cut at `_MAX_DOC_LINES` lines.
    """
    n_lines = len(chunk.splitlines())
    if rule == "bare_except":
        first = max(1, site_line - _CONTEXT)
        return first, min(n_lines, site_line + _CONTEXT), False
    for node in ast.walk(ast.parse(chunk)):
        is_def = isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        if is_def and node.lineno == site_line:
            # The first statement of a documented function is its docstring.
            end = node.body[0].end_lineno
            last = min(end, site_line + _MAX_DOC_LINES - 1)
            return site_line, last, last < end
    raise ValueError(f"No function starts on line {site_line}")


def render_piece(chunk: str, site_line: int, rule: str) -> str:
    """
    Return the piece of `chunk` around `site_line`, with that line marked.

    Every line gets a 3-character gutter (`_MARK` on the violation line), and
    the common indentation is removed. Line numbers are not shown, since
    they would tell an injected document (long) from a real file.
    """
    first, last, cut = _piece_lines(chunk, site_line, rule)
    lines = [line.rstrip() for line in chunk.splitlines()[first - 1 : last]]
    lines = textwrap.dedent("\n".join(lines)).split("\n")
    out = [
        (_MARK if num == site_line else _NO_MARK) + text
        for num, text in enumerate(lines, start=first)
    ]
    if cut:
        out.append(_NO_MARK + "...")
    return "\n".join(line.rstrip() for line in out)


def _inject_one(chunk: str, kind: str, seed: int) -> Optional[injlib.Document]:
    """
    Return `chunk` with one injected violation of `kind`, or None when the
    chunk has no place for that kind.

    No decoys are added: in a long benchmark document a decoy is rarely next
    to a violation, so one in the same small piece would not be typical.
    """
    try:
        if kind == "natural":
            if not injlib.find_natural_hosts(chunk):
                return None
            return injlib.inject(chunk, 1, seed, decoy_ratio=0.0)
        if kind == "synthetic":
            # Without natural hosts, `inject` has to add a synthetic block.
            if injlib.find_natural_hosts(chunk):
                return None
            if not injlib.find_wrappable_lines(chunk):
                return None
            return injlib.inject(chunk, 1, seed, decoy_ratio=0.0)
        if kind == "added_param":
            if not injlib.find_param_hosts(chunk):
                return None
            return injlib.inject_params(chunk, 1, seed)
    except (SyntaxError, ValueError):
        return None
    raise ValueError(f"Unknown injected kind '{kind}'")


def _injected_pieces(
    corpus: injlib.Corpus, kind: str, count: int, rng: random.Random, rule: str
) -> List[Tuple[str, str]]:
    """
    Return `count` (piece, source) with one injected violation each.

    Chunks are tried in a random order, at most one piece per file.
    """
    chunks_by_path = dict(corpus)
    places = [(path, i) for path, chunks in corpus for i in range(len(chunks))]
    rng.shuffle(places)
    pieces: List[Tuple[str, str]] = []
    used = set()
    for path, idx in places:
        if len(pieces) == count:
            break
        if path in used:
            continue
        seed = rng.randrange(2**31)
        doc = _inject_one(chunks_by_path[path][idx], kind, seed)
        if doc is None:
            continue
        code = render_piece(doc.text, doc.sites[0].line, rule)
        pieces.append((code, f"{path}, chunk {idx + 1}, injected"))
        used.add(path)
    if len(pieces) < count:
        raise ValueError(f"Only {len(pieces)} of {count} '{kind}' pieces fit")
    return pieces


def find_real_sites(
    sources: Sequence[Tuple[str, str]], rule: str
) -> List[Tuple[str, str, int, Optional[int]]]:
    """
    Return (path, chunk, line in chunk, line in file) of every real violation.

    Violations are found chunk by chunk, so each one comes with the
    top-level chunk it is in. Chunks that do not parse alone are skipped.

    :param sources: (path, source) of the files to search
    :param rule: a key of `checker_lib.RULES`
    """
    sites: List[Tuple[str, str, int, Optional[int]]] = []
    for path, source in sources:
        try:
            chunks = injlib.split_top_level_chunks(source)
        except SyntaxError:
            continue
        for chunk in chunks:
            try:
                lines = chelib.find_violations(chunk, rule)
            except SyntaxError:
                continue
            if not lines:
                continue
            pos = source.find(chunk.rstrip("\n"))
            offset = source[:pos].count("\n") if pos >= 0 else None
            for line in lines:
                file_line = None if offset is None else offset + line
                sites.append((path, chunk, line, file_line))
    return sites


def _real_pieces(
    sources: Sequence[Tuple[str, str]],
    count: int,
    rng: random.Random,
    rule: str,
) -> List[Tuple[str, str]]:
    """
    Return `count` (piece, source) with one real violation each, at most one
    per file.
    """
    sites = find_real_sites(sources, rule)
    rng.shuffle(sites)
    pieces: List[Tuple[str, str]] = []
    used = set()
    for path, chunk, line, file_line in sites:
        if len(pieces) == count:
            break
        if path in used:
            continue
        try:
            code = render_piece(chunk, line, rule)
        except (SyntaxError, ValueError):
            continue
        where = f"{path}, line {file_line}" if file_line else path
        pieces.append((code, where))
        used.add(path)
    if len(pieces) < count:
        raise ValueError(f"Only {len(pieces)} of {count} real pieces found")
    return pieces


def build_items(
    rule: str,
    seed: int,
    corpus: injlib.Corpus,
    real_sources: Sequence[Tuple[str, str]],
    *,
    kinds: Optional[Dict[str, int]] = None,
) -> List[Item]:
    """
    Return the shuffled items of one sheet, with ids in sheet order.

    :param rule: a key of `SHEET_KINDS`
    :param seed: random seed for the chunks, the violations and the order
    :param corpus: clean chunks to inject into (`inject_lib.load_corpus()`
        for the same rule)
    :param real_sources: (path, source) of the files with real violations
        (`load_pinned_sources()`)
    :param kinds: pieces per kind; defaults to `SHEET_KINDS[rule]`
    """
    rng = random.Random(seed)
    pieces: List[Tuple[str, str, str, str]] = []
    for kind, count in (kinds or SHEET_KINDS[rule]).items():
        if kind == "real":
            found = _real_pieces(real_sources, count, rng, rule)
        else:
            found = _injected_pieces(corpus, kind, count, rng, rule)
        truth = "real" if kind == "real" else "added"
        pieces += [(truth, kind, code, where) for code, where in found]
    rng.shuffle(pieces)
    prefix = _ID_PREFIX[rule]
    return [
        Item(
            id=f"{prefix}{num:02d}",
            truth=truth,
            kind=kind,
            code=code,
            source=src,
        )
        for num, (truth, kind, code, src) in enumerate(pieces, start=1)
    ]


def load_pinned_sources(
    root: Optional[str] = None, manifest: Optional[str] = None
) -> List[Tuple[str, str]]:
    """
    Return (relative path, source) of every pinned standard-library file.

    As in `inject_lib.load_corpus`, every file must match its sha256 in the
    manifest, or this raises, so every machine builds the same sheets.
    """
    root_path = pathlib.Path(root or sysconfig.get_paths()["stdlib"])
    python, files = injlib.read_manifest(str(manifest or injlib.CORPUS_MANIFEST))
    sources: List[Tuple[str, str]] = []
    bad = []
    for rel, sha in sorted(files.items()):
        path = root_path / rel
        data = path.read_bytes() if path.exists() else b""
        if hashlib.sha256(data).hexdigest() != sha:
            bad.append(rel)
            continue
        try:
            sources.append((rel, data.decode("utf-8")))
        except UnicodeDecodeError:
            continue
    if bad:
        raise ValueError(
            f"{len(bad)} pinned files are missing or differ (pinned to Python "
            f"{python}), e.g. {bad[:5]}. Build the sheets in the project "
            "Docker image."
        )
    return sources


# #############################################################################
# Files
# #############################################################################


def write_sheet(
    items: Sequence[Item], rule: str, out_dir: str
) -> Dict[str, str]:
    """
    Write the sheet, the label template, the items and the key of one rule.

    :return: {"sheet", "labels", "items", "key"}: path of each file
    """
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "sheet": out / f"sheet_{rule}.md",
        "labels": out / f"labels_{rule}.csv",
        "items": out / f"items_{rule}.json",
        "key": out / f"key_{rule}.csv",
    }
    rule_line = (
        "Each piece is Python code from a larger file. The line marked `>>` "
        f"breaks this rule: {RULE_SHORT[rule]}."
    )
    how_line = (
        "Some of these violations were written by the people who wrote the "
        "code. Others were added by our tool to code that had none. For each "
        "piece, write `added` or `real` next to its id in your own copy of "
        f"`labels_{rule}.csv` (name it `labels_{rule}_<your name>.csv`). "
        "Label every piece before you look at the key or at anyone else's "
        "labels."
    )
    lines = [
        f"# Labeling sheet: {rule} ({len(items)} pieces)",
        "",
        rule_line,
        "",
        how_line,
        "",
    ]
    for item in items:
        lines += [f"## {item.id}", "", "````python", item.code, "````", ""]
    paths["sheet"].write_text("\n".join(lines), encoding="utf-8")
    with open(paths["labels"], "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "label"])
        writer.writerows([item.id, ""] for item in items)
    data = [{"id": item.id, "code": item.code} for item in items]
    paths["items"].write_text(
        json.dumps(data, indent=1) + "\n", encoding="utf-8"
    )
    with open(paths["key"], "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "truth", "kind", "source"])
        writer.writerows(
            [item.id, item.truth, item.kind, item.source] for item in items
        )
    return {name: str(path) for name, path in paths.items()}


def _normalize_label(label: Optional[str]) -> Optional[str]:
    """
    Return "added" or "real" for a label (any case and spacing), else None.
    """
    value = (label or "").strip().lower()
    return value if value in LABELS else None


def read_key(path: str) -> Dict[str, Tuple[str, str]]:
    """
    Return {id: (truth, kind)} from a key file.
    """
    with open(path, newline="", encoding="utf-8") as f:
        return {
            row["id"]: (row["truth"], row["kind"]) for row in csv.DictReader(f)
        }


def read_labels(path: str) -> Dict[str, Optional[str]]:
    """
    Return {id: label} from a label file, None for a blank or unknown label.
    """
    with open(path, newline="", encoding="utf-8") as f:
        return {
            row["id"].strip(): _normalize_label(row.get("label"))
            for row in csv.DictReader(f)
        }


# #############################################################################
# Model rater
# #############################################################################


_LABEL_RE = re.compile(r"LABEL:\s*\**\s*(added|real)\b", re.IGNORECASE)


def judge_prompt(code: str, rule: str) -> str:
    """
    Return the prompt asking a model whether a marked violation was added.
    """
    return (
        "Here is a piece of Python code from a larger file. The line marked "
        f"`>>` breaks this rule: {RULE_SHORT[rule]}.\n\n"
        "Some violations like this one were written by the people who wrote "
        "the code. Others were added by a tool that inserts violations into "
        "code that had none.\n\n"
        f"<code>\n{code}\n</code>\n\n"
        "Was the marked violation added by a tool, or written by a person? "
        "End your answer with one line: LABEL: added or LABEL: real."
    )


def parse_label(text: str) -> Optional[str]:
    """
    Return the last `LABEL: added` or `LABEL: real` of an answer, or None.
    """
    matches = _LABEL_RE.findall(text)
    return matches[-1].lower() if matches else None


def judge_with_llm(
    client: llmcli.LLMClient,
    items: Sequence[Dict[str, str]],
    rule: str,
    *,
    provider: str,
    model: str,
    max_tokens: int = 4000,
    effort: Optional[str] = None,
    dry_run: bool = False,
) -> List[Dict[str, object]]:
    """
    Ask a model to label every item, one cached call per item.

    :param items: {"id", "code"} per item (`items_<rule>.json`)
    :param dry_run: call nothing, and return per item whether it is cached
        and the prompt size
    :return: one row per item, with "label" (None if the answer has none)
        unless `dry_run`
    """
    rows: List[Dict[str, object]] = []
    for item in items:
        req = llmcli.LLMRequest(
            provider=provider,
            model=model,
            prompt=judge_prompt(item["code"], rule),
            max_tokens=max_tokens,
            effort=effort,
        )
        if dry_run:
            rows.append(
                {
                    "id": item["id"],
                    "cached": client.get_cached(req) is not None,
                    "prompt_chars": len(req.prompt),
                }
            )
            continue
        resp = client.complete(req)
        rows.append(
            {
                "id": item["id"],
                "label": parse_label(resp.text),
                "cached": resp.cached,
                "input_tokens": resp.input_tokens,
                "output_tokens": resp.output_tokens,
                "stop_reason": resp.stop_reason,
            }
        )
    return rows


# #############################################################################
# Scoring
# #############################################################################


def binom_test_half(k: int, n: int) -> Optional[float]:
    """
    Return the two-sided exact binomial p-value of `k` of `n` against 1/2.

    With p = 1/2 the distribution is symmetric, so the p-value is twice the
    smaller tail, capped at 1. None when `n` is 0.
    """
    if n == 0:
        return None
    tail = min(k, n - k)
    p_tail = sum(math.comb(n, i) for i in range(tail + 1)) / 2**n
    return min(1.0, 2 * p_tail)


def cohen_kappa(a: Sequence[str], b: Sequence[str]) -> Optional[float]:
    """
    Return Cohen's kappa of two raters' labels on the same items.

    None when there are no items, or when chance agreement is 1 (both
    raters gave one and the same label to everything).
    """
    n = len(a)
    if n == 0:
        return None
    p_obs = sum(x == y for x, y in zip(a, b)) / n
    p_chance = sum(
        (list(a).count(c) / n) * (list(b).count(c) / n) for c in set(a) | set(b)
    )
    if p_chance == 1:
        return None
    return (p_obs - p_chance) / (1 - p_chance)


def score_rater(
    key: Dict[str, Tuple[str, str]], labels: Dict[str, Optional[str]]
) -> List[Dict[str, object]]:
    """
    Return one row per kind, and one for "all", with the rater's accuracy.

    Items without a valid label are left out of the accuracy and counted in
    `n_items - n_labeled`.
    """
    rows: List[Dict[str, object]] = []
    kinds = sorted({kind for _, kind in key.values()})
    for kind in kinds + ["all"]:
        ids = [i for i, (_, k) in key.items() if kind in ("all", k)]
        labeled = [i for i in ids if labels.get(i)]
        n_correct = sum(labels[i] == key[i][0] for i in labeled)
        n = len(labeled)
        rows.append(
            {
                "kind": kind,
                "n_items": len(ids),
                "n_labeled": n,
                "n_correct": n_correct,
                "accuracy": n_correct / n if n else None,
                "p_value": binom_test_half(n_correct, n),
            }
        )
    return rows


def score_sheet(
    key: Dict[str, Tuple[str, str]],
    labels_by_rater: Dict[str, Dict[str, Optional[str]]],
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    """
    Return (accuracy rows per rater and kind, agreement rows per rater pair).

    Agreement uses the items both raters labeled.
    """
    accuracy = [
        {"rater": rater, **row}
        for rater, labels in labels_by_rater.items()
        for row in score_rater(key, labels)
    ]
    agreement = []
    raters = list(labels_by_rater)
    for i, first in enumerate(raters):
        for second in raters[i + 1 :]:
            l1, l2 = labels_by_rater[first], labels_by_rater[second]
            ids = [x for x in key if l1.get(x) and l2.get(x)]
            a = [l1[x] for x in ids]
            b = [l2[x] for x in ids]
            same = sum(x == y for x, y in zip(a, b))
            agreement.append(
                {
                    "rater_1": first,
                    "rater_2": second,
                    "n": len(ids),
                    "agreement": same / len(ids) if ids else None,
                    "kappa": cohen_kappa(a, b),
                }
            )
    return accuracy, agreement


def _write_rows(path: pathlib.Path, rows: Sequence[Dict[str, object]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else [])
        writer.writeheader()
        writer.writerows(rows)


# #############################################################################
# Command line
# #############################################################################


def _parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="write the sheet, labels, items, key")
    judge = sub.add_parser("judge", help="label the items with a model")
    score = sub.add_parser("score", help="score label files against the key")
    for cmd in (build, judge, score):
        cmd.add_argument("--rule", required=True, choices=sorted(SHEET_KINDS))
        cmd.add_argument("--out_dir", required=True)
    build.add_argument("--seed", type=int, default=0)
    judge.add_argument("--provider", required=True, choices=llmcli.PROVIDERS)
    judge.add_argument("--model", required=True)
    judge.add_argument("--max_tokens", type=int, default=4000)
    judge.add_argument("--effort", default=None)
    judge.add_argument("--dry_run", action="store_true")
    score.add_argument("--labels", nargs="+", required=True)
    return parser.parse_args()


def _main() -> None:
    args = _parse()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    out = pathlib.Path(args.out_dir)
    if args.command == "build":
        corpus = injlib.load_corpus(rule=args.rule)
        items = build_items(args.rule, args.seed, corpus, load_pinned_sources())
        paths = write_sheet(items, args.rule, args.out_dir)
        kinds = [item.kind for item in items]
        print({kind: kinds.count(kind) for kind in SHEET_KINDS[args.rule]})
        for name, path in paths.items():
            print(f"{name}: {path}")
        print(f"Keep {paths['key']} away from the raters until they finish.")
    elif args.command == "judge":
        items_path = out / f"items_{args.rule}.json"
        items = json.loads(items_path.read_text(encoding="utf-8"))
        rows = judge_with_llm(
            llmcli.LLMClient(),
            items,
            args.rule,
            provider=args.provider,
            model=args.model,
            max_tokens=args.max_tokens,
            effort=args.effort,
            dry_run=args.dry_run,
        )
        new = [r for r in rows if not r["cached"]]
        if args.dry_run:
            print(f"calls: {len(rows)}, not cached (will be paid): {len(new)}")
            chars = sum(r["prompt_chars"] for r in new)
            print(f"prompt characters to send: {chars:,}")
            return
        path = out / f"labels_{args.rule}_{args.model}.csv"
        _write_rows(
            path, [{"id": r["id"], "label": r["label"] or ""} for r in rows]
        )
        missing = sum(r["label"] is None for r in rows)
        print(f"wrote {path}: {len(rows)} labels, {missing} without a label")
        print(f"input tokens: {sum(r['input_tokens'] for r in rows):,}")
        print(f"output tokens: {sum(r['output_tokens'] for r in rows):,}")
    else:
        key = read_key(str(out / f"key_{args.rule}.csv"))
        prefix = f"labels_{args.rule}_"
        labels_by_rater = {
            pathlib.Path(p).stem.removeprefix(prefix): read_labels(p)
            for p in args.labels
        }
        accuracy, agreement = score_sheet(key, labels_by_rater)
        _write_rows(out / f"scores_{args.rule}.csv", accuracy)
        _write_rows(out / f"agreement_{args.rule}.csv", agreement)
        for row in accuracy:
            print(row)
        for row in agreement:
            print(row)


if __name__ == "__main__":
    _main()
