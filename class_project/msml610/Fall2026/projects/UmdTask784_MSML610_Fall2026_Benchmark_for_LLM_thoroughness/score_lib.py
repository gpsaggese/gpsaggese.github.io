"""
Build prompts for a benchmark document and score the model's answer.

Modes (what the model is asked to do):
- "list": find every violation and return its line numbers (finding)
- "fix": fix every violation (finding and acting)
- "oracle_fix": fix the violations on the given lines (acting only)

Answer formats in the fix modes:
- "edits": a JSON list of line replacements, so long documents do not hit
  output limits
- "rewrite": the whole corrected file, used only on shorter documents

Scoring is by program, never by an LLM judge:
- list mode compares the predicted lines with the injected lines
- fix modes rebuild the output file, check that it still parses, re-run the
  checker on it, and align it with the original with `difflib` to find which
  original lines were changed, which violations are left, and which are new

The document is shown with line numbers in "list" and "edits", so that a
wrong line number means a missed place and not a counting error. It is shown
without numbers in "rewrite", so the numbers are not copied into the code.

Import as:

import score_lib as scolib
"""

import ast
import dataclasses
import difflib
import json
import logging
import re
from typing import Dict, List, Optional, Set, Tuple

import checker_lib as chelib
import inject_lib as injlib

_LOG = logging.getLogger(__name__)

MODES = ("list", "fix", "oracle_fix")
FORMATS = ("edits", "rewrite")

# How each rule is explained to the model, and how a violation is fixed.
RULE_TEXT: Dict[str, str] = {
    "bare_except": (
        "A bare `except:` clause (an `except` with no exception type) is not "
        "allowed. Fix it by changing it to `except Exception:`."
    ),
    "docstring_params": (
        "A function or method that has a docstring must mention each of its "
        "parameters (except `self` and `cls`) by name somewhere in that "
        "docstring. Functions without a docstring are fine. A violation is "
        "on the line with the `def` keyword. Fix it by adding a short "
        "description of the missing parameter to the docstring."
    ),
}
# Rules whose fixes can be scored per site (the fix is on the site line).
_FIX_RULES = ("bare_except",)
# What a list-mode prompt adds after the ANSWER request when the model is
# asked to report on its own list (`build_prompt(..., self_report=True)`).
# This is the wording of the B1 runs in `saved_results/b1_*.jsonl`: changing
# it changes every self-report prompt, so those answers are no longer cached.
SELF_REPORT_TEXT = (
    "After the ANSWER line, add these three lines:\n"
    "COUNT: <how many line numbers are in your ANSWER list>\n"
    "CHECKED_ALL: <yes or no: did you check every line of the file>\n"
    "CONFIDENCE: <0 to 100: how confident you are that your ANSWER list has "
    "every line that breaks the rule>"
)


# #############################################################################
# Prompts
# #############################################################################


def number_lines(text: str) -> str:
    """
    Prefix each line with its 1-based number and "| ".
    """
    lines = text.splitlines()
    width = len(str(len(lines)))
    return "".join(f"{i:>{width}}| {line}\n" for i, line in enumerate(lines, 1))


def build_prompt(
    doc: injlib.Document,
    mode: str,
    *,
    fmt: str = "edits",
    rule: str = "bare_except",
    rule_after: bool = False,
    self_report: bool = False,
) -> str:
    """
    Return the prompt asking the model to list or fix the violations.

    With `self_report=False` the prompt is byte-identical to the prompt
    before the option existed, so cached answers still match.

    :param doc: the benchmark document
    :param mode: one of `MODES`
    :param fmt: one of `FORMATS`, used by the fix modes
    :param rule: a key of `RULE_TEXT`
    :param rule_after: repeat the rule after the document (a mitigation)
    :param self_report: list mode only, also ask for the lines of
        `SELF_REPORT_TEXT` (count, checked every line, confidence)
    :return: the prompt text
    """
    if mode not in MODES:
        raise ValueError(f"Unknown mode '{mode}', expected {MODES}")
    if fmt not in FORMATS:
        raise ValueError(f"Unknown format '{fmt}', expected {FORMATS}")
    if self_report and mode != "list":
        raise ValueError(f"self_report works only in list mode, not '{mode}'")
    numbered = mode == "list" or fmt == "edits"
    rule_text = RULE_TEXT[rule]
    parts = [f"You are reviewing a Python file.\n\nRule: {rule_text}\n"]
    if mode == "list":
        parts.append(
            "Find every line that breaks the rule. Do not fix anything.\n"
        )
    elif mode == "fix":
        parts.append(
            "Fix every place that breaks the rule. Change nothing else.\n"
        )
    else:
        lines = ", ".join(str(s.line) for s in doc.sites)
        parts.append(
            f"The rule is broken on these lines: {lines}. Fix every one of "
            "them. Change nothing else.\n"
        )
    if numbered:
        parts.append(
            f"The file has {doc.n_lines} lines. Each line starts with its "
            'line number and "| ", which is not part of the code.\n'
        )
        body = number_lines(doc.text)
    else:
        parts.append(f"The file has {doc.n_lines} lines.\n")
        body = doc.text
    parts.append(f"<file>\n{body}</file>\n")
    if rule_after:
        parts.append(f"Rule (repeated): {rule_text}\n")
    if mode == "list":
        parts.append(
            "End your answer with one line of the form "
            "ANSWER: [line, line, ...] with every line number that breaks "
            "the rule, or ANSWER: [] if there is none."
        )
        if self_report:
            parts.append(SELF_REPORT_TEXT)
    elif fmt == "edits":
        parts.append(
            "Return your changes as a JSON list in one ```json block. Each "
            'item is {"line": <line number>, "text": "<the whole new line, '
            'with its indentation, without the line number>"}. Include only '
            "the lines you change."
        )
    else:
        parts.append(
            "Return the whole corrected file in one ```python block, with "
            "every line, including the lines you did not change."
        )
    return "\n".join(parts)


# #############################################################################
# Parsing answers
# #############################################################################


_FENCE_RE = re.compile(r"```([A-Za-z]*)\n(.*?)```", re.DOTALL)
_ANSWER_RE = re.compile(r"ANSWER:\s*\[([^\]]*)\]")
_INT_LIST_RE = re.compile(r"\[([\d,\s]*)\]")


def parse_line_list(text: str) -> Optional[List[int]]:
    """
    Return the line numbers of a list-mode answer, or None if there are none.

    The last `ANSWER: [...]` is used. Without it, the last list of integers.
    """
    matches = _ANSWER_RE.findall(text) or _INT_LIST_RE.findall(text)
    if not matches:
        return None
    items = [s.strip() for s in matches[-1].split(",") if s.strip()]
    if not all(s.isdigit() for s in items):
        return None
    return sorted({int(s) for s in items})


@dataclasses.dataclass(frozen=True)
class SelfReport:
    """
    What the model says about its own list, from the `SELF_REPORT_TEXT` lines.

    A field is None when its line is missing or its value can't be read.
    """

    # How many violations the model says it listed.
    count: Optional[int]
    # Whether the model says it checked every line of the document.
    checked_all: Optional[bool]
    # How sure the model says it is that its list is complete, 0 to 100.
    confidence: Optional[float]


def _last_field(text: str, name: str) -> Optional[str]:
    """
    Return the value of the last "NAME: value" line of `text`, or None.

    Markdown around the name or the value ("**COUNT:** 12") is ignored.
    """
    pattern = re.compile(
        rf"^[\s>*_-]*{re.escape(name)}[\s*_]*:(.*)$",
        re.IGNORECASE | re.MULTILINE,
    )
    values = pattern.findall(text)
    if not values:
        return None
    return values[-1].strip().strip("*_").strip()


def parse_self_report(text: str) -> SelfReport:
    """
    Return the COUNT, CHECKED_ALL and CONFIDENCE lines of a list-mode answer.

    The last line of each kind is used, wherever it is in the answer. The
    value has to start the line's value, and words after it are ignored
    ("12 violations" is 12). A field is None when its line is missing, or
    when its value is not a whole number (COUNT), does not start with yes or
    no (CHECKED_ALL), or is not a number from 0 to 100 (CONFIDENCE, "90%" is
    90).
    """
    count = None
    value = _last_field(text, "COUNT")
    if value is not None:
        match = re.match(r"(\d+)(?!\d|\.\d)", value)
        if match:
            count = int(match.group(1))
    checked_all = None
    value = _last_field(text, "CHECKED_ALL")
    if value is not None:
        match = re.match(r"(yes|no)\b", value, re.IGNORECASE)
        if match:
            checked_all = match.group(1).lower() == "yes"
    confidence = None
    value = _last_field(text, "CONFIDENCE")
    if value is not None:
        match = re.match(r"(\d+(?:\.\d+)?)(?!\d|\.\d)", value)
        if match and 0 <= float(match.group(1)) <= 100:
            confidence = float(match.group(1))
    return SelfReport(
        count=count, checked_all=checked_all, confidence=confidence
    )


def _last_fence(text: str, langs: Tuple[str, ...]) -> Optional[str]:
    """
    Return the body of the last fenced block whose language is in `langs`.
    """
    blocks = [body for lang, body in _FENCE_RE.findall(text) if lang in langs]
    return blocks[-1] if blocks else None


def parse_edits(text: str) -> Optional[list]:
    """
    Return the JSON edit list of an "edits" answer, or None.
    """
    body = _last_fence(text, ("json", ""))
    try:
        data = json.loads(body if body is not None else text)
    except (json.JSONDecodeError, TypeError):
        return None
    return data if isinstance(data, list) else None


def apply_edits(source: str, edits: list) -> Tuple[str, int]:
    """
    Apply line replacements to `source`.

    An edit is {"line": int, "text": str}. The text may span several lines.
    A copied line-number prefix like "12| " is removed. Edits with a wrong
    shape, a line out of range, or a line already edited are skipped.

    :return: the new source and the number of skipped edits
    """
    lines = source.splitlines()
    new: Dict[int, str] = {}
    n_bad = 0
    for edit in edits:
        ok = (
            isinstance(edit, dict)
            and isinstance(edit.get("line"), int)
            and isinstance(edit.get("text"), str)
            and 1 <= edit["line"] <= len(lines)
            and edit["line"] not in new
        )
        if not ok:
            n_bad += 1
            continue
        line = edit["line"]
        new[line] = re.sub(rf"^\s*{line}\| ", "", edit["text"])
    out = [new.get(i, line) for i, line in enumerate(lines, 1)]
    return "".join(f"{line}\n" for line in out), n_bad


def parse_rewrite(text: str) -> Optional[str]:
    """
    Return the file of a "rewrite" answer (last python block), or None.
    """
    body = _last_fence(text, ("python", "py", ""))
    return body


# #############################################################################
# Scoring
# #############################################################################


@dataclasses.dataclass(frozen=True)
class Score:
    """
    The score of one answer on one document.

    Line numbers are 1-based lines of the original document.
    """

    mode: str
    fmt: Optional[str]
    # False when the answer has no usable list, edit list or file.
    answer_ok: bool
    n_sites: int
    # Sites found (list mode) or fixed (fix modes).
    hit_lines: List[int]
    missed_lines: List[int]
    # Lines listed or changed that are not sites.
    fp_lines: List[int]
    # |hits| / |sites|, None when there are no sites.
    recall: Optional[float]
    # |fp| / |listed or changed lines|, None when nothing was listed/changed.
    fp_rate: Optional[float]
    # Recall per site kind ("natural", "synthetic"), None for an absent kind.
    recall_by_kind: Dict[str, Optional[float]]
    # Decoy `except Exception:` lines that were listed or changed.
    decoys_touched: List[int]
    # Position of each miss in the document, line / n_lines.
    miss_positions: List[float]
    # Fix modes only (None in list mode):
    # whether the output still parses
    parses: Optional[bool] = None
    # violations in the output that are not at a site (made by the model)
    new_violations: Optional[int] = None
    # sites whose line was deleted (counted as misses)
    deleted_sites: Optional[List[int]] = None
    # sites whose own change does not parse (e.g. wrong indentation),
    # counted as misses
    broken_sites: Optional[List[int]] = None
    # share of original lines kept unchanged
    kept_ratio: Optional[float] = None
    # edits skipped by `apply_edits`
    bad_edits: Optional[int] = None

    @property
    def all_fixed(self) -> bool:
        """
        Return whether every site was hit with no false positive, and, in the
        fix modes, the output file parses.
        """
        return (
            not self.missed_lines
            and not self.fp_lines
            and self.parses is not False
        )


def _ratio(num: int, den: int) -> Optional[float]:
    return num / den if den else None


def _common(
    doc: injlib.Document, hits: Set[int], acted: Set[int]
) -> Dict[str, object]:
    """
    Return the fields shared by all modes.
    """
    site_lines = {s.line for s in doc.sites}
    missed = sorted(site_lines - hits)
    by_kind: Dict[str, Optional[float]] = {}
    kinds = sorted({"natural", "synthetic"} | {s.kind for s in doc.sites})
    for kind in kinds:
        kind_lines = {s.line for s in doc.sites if s.kind == kind}
        by_kind[kind] = _ratio(len(kind_lines & hits), len(kind_lines))
    fp = sorted(acted - site_lines)
    return {
        "n_sites": len(site_lines),
        "hit_lines": sorted(hits & site_lines),
        "missed_lines": missed,
        "fp_lines": fp,
        "recall": _ratio(len(hits & site_lines), len(site_lines)),
        "fp_rate": _ratio(len(fp), len(acted)),
        "recall_by_kind": by_kind,
        "decoys_touched": sorted(acted & set(doc.decoy_lines)),
        "miss_positions": [line / doc.n_lines for line in missed],
    }


def score_list(doc: injlib.Document, answer: str) -> Score:
    """
    Score a list-mode answer.
    """
    predicted = parse_line_list(answer)
    acted = set(predicted or [])
    site_lines = {s.line for s in doc.sites}
    return Score(
        mode="list",
        fmt=None,
        answer_ok=predicted is not None,
        **_common(doc, acted & site_lines, acted),
    )


def _drop_trailing_blank(text: str) -> List[str]:
    """
    Return the lines of `text` without blank lines at the end of the file.

    Models often drop them in a rewrite. They are not code, so they are not
    counted as changes.
    """
    lines = text.splitlines()
    while lines and not lines[-1].strip():
        lines.pop()
    return lines


def align_lines(old: str, new: str) -> Tuple[Dict[int, int], Set[int]]:
    """
    Align two versions of a file line by line, ignoring blank lines at the
    end of either file.

    :return: a map from old to new line numbers (1-based) for lines that
        are kept or replaced, and the old lines that were changed or deleted
    """
    a, b = _drop_trailing_blank(old), _drop_trailing_blank(new)
    matcher = difflib.SequenceMatcher(None, a, b, autojunk=False)
    mapping: Dict[int, int] = {}
    changed: Set[int] = set()
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                mapping[i1 + k + 1] = j1 + k + 1
        elif tag in ("replace", "delete"):
            changed.update(range(i1 + 1, i2 + 1))
            # In a replace, pair lines in order as far as both sides go.
            for k in range(min(i2 - i1, j2 - j1)):
                mapping[i1 + k + 1] = j1 + k + 1
    return mapping, changed


def score_fix(
    doc: injlib.Document,
    output: Optional[str],
    *,
    mode: str = "fix",
    fmt: str = "edits",
    rule: str = "bare_except",
    bad_edits: Optional[int] = None,
) -> Score:
    """
    Score a fixed file against the original document.

    Each site is scored on its own: the site's new line (from the alignment)
    replaces the site line in the original document, and the site counts as
    fixed when that file parses and the site line is no longer a violation.
    So one bad edit (e.g. a wrong indent) costs only its own site, and is
    listed in `broken_sites`. Whether the whole output parses is reported
    separately in `parses`.

    :param output: the fixed file, or None if the answer had none (scored as
        an unchanged file)
    """
    answer_ok = output is not None
    if output is None:
        output = doc.text
    mapping, changed = align_lines(doc.text, output)
    try:
        ast.parse(output)
        parses = True
        left = set(chelib.find_violations(output, rule))
    except SyntaxError:
        parses = False
        left = set()
    site_lines = [s.line for s in doc.sites]
    deleted = sorted(line for line in site_lines if line not in mapping)
    orig_lines = doc.text.splitlines()
    out_lines = output.splitlines()
    hits: Set[int] = set()
    broken: List[int] = []
    for line in site_lines:
        if line not in mapping:
            continue
        new_line = out_lines[mapping[line] - 1]
        if new_line == orig_lines[line - 1]:
            continue
        candidate = list(orig_lines)
        candidate[line - 1] = new_line
        try:
            left_alone = chelib.find_violations(
                "\n".join(candidate) + "\n", rule
            )
        except SyntaxError:
            broken.append(line)
            continue
        if line not in left_alone:
            hits.add(line)
    site_targets = {mapping[line] for line in site_lines if line in mapping}
    n_lines = len(doc.text.splitlines())
    kept = n_lines - len(changed)
    return Score(
        mode=mode,
        fmt=fmt,
        answer_ok=answer_ok,
        parses=parses,
        new_violations=len(left - site_targets) if parses else None,
        deleted_sites=deleted,
        broken_sites=broken,
        kept_ratio=kept / n_lines if n_lines else None,
        bad_edits=bad_edits,
        **_common(doc, hits, changed),
    )


def score_answer(
    doc: injlib.Document,
    answer: str,
    mode: str,
    *,
    fmt: str = "edits",
    rule: str = "bare_except",
) -> Score:
    """
    Parse a model answer and score it.

    :param doc: the document the prompt was built from
    :param answer: the model's full answer text
    :param mode: one of `MODES`
    :param fmt: one of `FORMATS`, used by the fix modes
    :param rule: the rule the document was built for
    :return: the score
    """
    if mode == "list":
        return score_list(doc, answer)
    if mode not in MODES:
        raise ValueError(f"Unknown mode '{mode}', expected {MODES}")
    if rule not in _FIX_RULES:
        # A docstring fix changes other lines than the site (`def`) line, so
        # the per-site scoring of `score_fix` does not apply yet.
        raise NotImplementedError(f"Fix modes are not scored yet for '{rule}'")
    if fmt == "edits":
        edits = parse_edits(answer)
        if edits is None:
            return score_fix(doc, None, mode=mode, fmt=fmt, rule=rule)
        output, n_bad = apply_edits(doc.text, edits)
        return score_fix(
            doc, output, mode=mode, fmt=fmt, rule=rule, bad_edits=n_bad
        )
    if fmt == "rewrite":
        output = parse_rewrite(answer)
        return score_fix(doc, output, mode=mode, fmt=fmt, rule=rule)
    raise ValueError(f"Unknown format '{fmt}', expected {FORMATS}")
