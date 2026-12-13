"""
Build benchmark documents with exactly N known bare `except:` violations.

A document is made in three steps:
1. Build a clean base document of about L lines from top-level chunks
   (functions, classes, statements) of real Python files that have 0
   violations.
2. Turn natural places into violations first: the last handler of a `try`,
   e.g. `except ValueError:`, becomes `except:` (undoing a natural fix).
3. If there are fewer natural places than N, wrap single-line statements in
   synthetic `try:` / `except:` / `pass` blocks for the rest. Some synthetic
   blocks get a typed `except Exception:` instead, as decoys, so that looking
   synthetic does not give the answer away.

Every violation is tagged "natural" or "synthetic", and the result is
re-checked with `checker_lib`: the violation lines must be exactly the
injected lines. This is the ground truth of the benchmark.

Import as:

import inject_lib as injlib
"""

import argparse
import ast
import dataclasses
import hashlib
import json
import logging
import pathlib
import random
import re
import sys
import sysconfig
from typing import Dict, List, Optional, Sequence, Tuple

import checker_lib as chelib

_LOG = logging.getLogger(__name__)

# Lines added by one synthetic block: `try:`, `except ...:`, `pass`.
_LINES_PER_BLOCK = 3
# Folder names skipped when loading the standard library.
_SKIP_DIRS = {"test", "tests", "idlelib", "site-packages", "__pycache__"}
# Files written by the Python build or the packager, not library code.
_BUILD_FILES = {"sitecustomize.py", "_missing_stdlib_info.py"}
# What must be clean for each rule: whole files, or single top-level chunks.
# For docstring_params most files with docstrings miss a parameter somewhere,
# so clean files are mostly undocumented code (about 7 documented functions
# in 5,000 lines). The rule is checked per function, so a clean chunk stays
# clean in any document, and chunks keep the ground truth by construction.
_CLEAN_UNIT = {"bare_except": "file", "docstring_params": "chunk"}
# Pinned list of standard-library files and their sha256, so every machine
# builds the same documents (see `load_corpus`).
CORPUS_MANIFEST = pathlib.Path(__file__).with_name("corpus_manifest.json")

# A corpus is a list of (file name, top-level chunks of that file).
Corpus = List[Tuple[str, List[str]]]


# #############################################################################
# Data
# #############################################################################


@dataclasses.dataclass(frozen=True)
class Site:
    """
    One injected violation.
    """

    # 1-based line of the violation in the final document (the `except:`
    # for bare_except, the `def` for docstring_params).
    line: int
    # "natural" (undone fix), "synthetic" (added block), or "added_param".
    kind: str


@dataclasses.dataclass(frozen=True)
class Document:
    """
    A benchmark document and its ground truth.
    """

    text: str
    # Injected violations, sorted by line.
    sites: List[Site]
    # Lines of the decoys (not violations), e.g. `except Exception:`.
    decoy_lines: List[int]
    # Number of lines of `text`.
    n_lines: int
    seed: int


# #############################################################################
# Corpus
# #############################################################################


def split_top_level_chunks(source: str) -> List[str]:
    """
    Split a module into chunks, one per top-level statement.

    The first chunk also holds the module header (comments, docstring).
    Decorators stay with their function or class. `from __future__` imports
    are dropped since they are only valid at the top of a file.

    :param source: Python source code
    :return: chunks whose concatenation is the module (minus dropped ones)
    """
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    if not tree.body:
        return []
    starts = []
    for node in tree.body:
        decorators = getattr(node, "decorator_list", [])
        starts.append(min([node.lineno] + [d.lineno for d in decorators]))
    starts[0] = 1
    ends = starts[1:] + [len(lines) + 1]
    chunks = []
    for node, start, end in zip(tree.body, starts, ends):
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            continue
        chunk = "".join(lines[start - 1 : end - 1])
        if not chunk.endswith("\n"):
            chunk += "\n"
        chunks.append(chunk)
    return chunks


def _is_skipped(rel: pathlib.Path) -> bool:
    """
    Return whether a file (path relative to the root) is left out of the corpus.
    """
    parts = rel.parts
    return bool(
        _SKIP_DIRS & set(parts)
        or rel.name in _BUILD_FILES
        or rel.name.startswith("_sysconfigdata_")
        or any(p.startswith("config-") for p in parts[:-1])
    )


def list_corpus_files(root: Optional[str] = None) -> Dict[str, str]:
    """
    Return {relative path: sha256} of the candidate files under `root`.

    :param root: folder to scan; defaults to this Python's standard library
    """
    root_path = pathlib.Path(root or sysconfig.get_paths()["stdlib"])
    files = {}
    for path in sorted(root_path.rglob("*.py")):
        rel = path.relative_to(root_path)
        if not _is_skipped(rel):
            files[str(rel)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return files


def read_manifest(path: str) -> Tuple[str, Dict[str, str]]:
    """
    Return (Python version, {relative path: sha256}) of a manifest or listing.

    The committed manifest stores paths and hashes as two parallel lists, so
    no line holds a file name next to its hash. Otherwise gitleaks reads
    hashes of files like `secrets.py` or `token.py` as leaked keys. Listings
    from `--list_files` keep the plain {"files": {path: sha256}} form.
    """
    data = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    if "files" in data:
        files = dict(data["files"])
    else:
        if len(data["paths"]) != len(data["sha256"]):
            raise ValueError(f"{path}: paths and sha256 have different lengths")
        files = dict(zip(data["paths"], data["sha256"]))
    return data["python"], files


def manifest_text(python: str, files: Dict[str, str]) -> str:
    """
    Return the JSON text of a committed manifest (parallel lists, sorted).
    """
    paths = sorted(files)
    data = {
        "python": python,
        "paths": paths,
        "sha256": [files[p] for p in paths],
    }
    return json.dumps(data, indent=1) + "\n"


def corpus_id(manifest: Optional[str] = None) -> str:
    """
    Return a short id of the pinned corpus (12 hex chars).

    The id depends only on the Python version and the (path, sha256) pairs,
    not on how the manifest file is laid out, so it is the same for the old
    {"files": {...}} layout and the parallel-list layout.
    """
    python, files = read_manifest(str(manifest or CORPUS_MANIFEST))
    canonical = json.dumps(
        {"python": python, "files": dict(sorted(files.items()))}, indent=1
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def _pinned_paths(root_path: pathlib.Path, manifest: str) -> List[pathlib.Path]:
    """
    Return the manifest's files under `root_path`, raising if any differs.
    """
    python, files = read_manifest(manifest)
    bad = []
    paths = []
    for rel, sha in sorted(files.items()):
        path = root_path / rel
        if (
            not path.exists()
            or hashlib.sha256(path.read_bytes()).hexdigest() != sha
        ):
            bad.append(rel)
        paths.append(path)
    if bad:
        raise ValueError(
            f"{len(bad)} corpus files are missing or differ from {manifest} "
            f"(pinned to Python {python}), e.g. {bad[:5]}. "
            "Build documents inside the project Docker image."
        )
    return paths


def _has_violation(chunk: str, rule: str) -> bool:
    """
    Return whether a chunk breaks `rule`; a chunk that does not parse alone
    counts as breaking it, so it is never used.
    """
    try:
        return bool(chelib.find_violations(chunk, rule))
    except SyntaxError:
        return True


def load_corpus(
    root: Optional[str] = None,
    *,
    rule: str = "bare_except",
    manifest: Optional[str] = None,
) -> Corpus:
    """
    Load the clean Python files under `root` as top-level chunks.

    A file is kept only if it parses and has 0 violations of `rule`
    (hard rule: ground truth by construction). For rules checked per
    function (`_CLEAN_UNIT` is "chunk"), single clean chunks are kept
    instead, and chunks with a violation are dropped.

    The standard library differs a little between machines (build files,
    packager patches), and every document depends on the whole corpus. So by
    default only the files pinned in `corpus_manifest.json` are loaded, and
    each must match its sha256, or this raises.

    :param root: folder to scan; defaults to this Python's standard library
    :param rule: rule the files must be clean for
    :param manifest: JSON of pinned files; defaults to `CORPUS_MANIFEST` for
        the standard library, and to no manifest (all files) for another root
    :return: (relative path, chunks) per file, sorted by path
    """
    root_path = pathlib.Path(root or sysconfig.get_paths()["stdlib"])
    if manifest is None and root is None:
        manifest = str(CORPUS_MANIFEST)
    if manifest:
        paths = _pinned_paths(root_path, manifest)
    else:
        paths = [
            p
            for p in sorted(root_path.rglob("*.py"))
            if not _is_skipped(p.relative_to(root_path))
        ]
    unit = _CLEAN_UNIT.get(rule, "file")
    corpus: Corpus = []
    for path in paths:
        try:
            source = path.read_text(encoding="utf-8")
            if unit == "file" and chelib.find_violations(source, rule):
                continue
            chunks = split_top_level_chunks(source)
            if unit == "chunk":
                chelib.find_violations(source, rule)
                chunks = [c for c in chunks if not _has_violation(c, rule)]
        except (SyntaxError, UnicodeDecodeError, ValueError):
            continue
        if chunks:
            corpus.append((str(path.relative_to(root_path)), chunks))
    _LOG.info("Loaded %d clean files from %s", len(corpus), root_path)
    return corpus


def build_base_document(corpus: Corpus, n_lines: int, seed: int) -> str:
    """
    Concatenate corpus chunks into a clean document of at most `n_lines`.

    Files are visited in a seeded random order and their chunks in file
    order, taking every chunk that still fits.

    :param corpus: output of `load_corpus()`
    :param n_lines: target number of lines
    :param seed: random seed
    :return: source code with at most `n_lines` lines
    """
    if n_lines <= 0:
        raise ValueError(f"n_lines must be positive, got {n_lines}")
    rng = random.Random(seed)
    order = list(range(len(corpus)))
    rng.shuffle(order)
    parts = []
    remaining = n_lines
    for idx in order:
        for chunk in corpus[idx][1]:
            size = chunk.count("\n")
            if size <= remaining:
                parts.append(chunk)
                remaining -= size
            if remaining == 0:
                break
        if remaining == 0:
            break
    return "".join(parts)


# #############################################################################
# Injection places
# #############################################################################


def find_natural_hosts(source: str) -> List[int]:
    """
    Return the lines of handlers that can be turned into a bare `except:`.

    A host is the last handler of a `try` (a bare `except:` must be last),
    with a type on a single line and no `as name` (the body could use it).

    :param source: Python source code
    :return: sorted 1-based lines of the `except` keywords
    """
    tree = ast.parse(source)
    hosts = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Try) or not node.handlers:
            continue
        handler = node.handlers[-1]
        if handler.type is None or handler.name is not None:
            continue
        if handler.type.lineno != handler.type.end_lineno:
            continue
        if handler.type.lineno != handler.lineno:
            continue
        hosts.append(handler.lineno)
    return sorted(hosts)


_WRAPPABLE = (
    ast.Assign,
    ast.AugAssign,
    ast.AnnAssign,
    ast.Expr,
    ast.Return,
    ast.Delete,
    ast.Raise,
    ast.Assert,
)


def find_wrappable_lines(source: str) -> List[int]:
    """
    Return the lines of simple statements that can be put in a `try` block.

    A statement qualifies if it is a simple statement (assignment, call,
    return, ...), fits on one line, is alone on its line, and is not a
    docstring.

    :param source: Python source code
    :return: sorted 1-based lines
    """
    tree = ast.parse(source)
    lines = source.splitlines()
    stmt_count: dict = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.stmt):
            stmt_count[node.lineno] = stmt_count.get(node.lineno, 0) + 1
    wrappable = []
    for node in ast.walk(tree):
        if not isinstance(node, _WRAPPABLE):
            continue
        if node.lineno != node.end_lineno or stmt_count[node.lineno] != 1:
            continue
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue
        line = lines[node.lineno - 1]
        if line[: node.col_offset].strip() or line.rstrip().endswith("\\"):
            continue
        wrappable.append(node.lineno)
    return sorted(wrappable)


# #############################################################################
# Injection
# #############################################################################


def _make_bare(line: str) -> str:
    """
    Turn `except ValueError:  # note` into `except:  # note`.
    """
    start = line.index("except")
    colon = line.index(":", start)
    return line[:start] + "except" + line[colon:]


def inject(
    source: str, n: int, seed: int, *, decoy_ratio: float = 1.0
) -> Document:
    """
    Insert exactly `n` bare `except:` violations into a clean `source`.

    Natural hosts are used first. Synthetic blocks cover the rest, plus up to
    `round(n_synthetic * decoy_ratio)` decoy blocks with `except Exception:`
    (fewer if there are not enough statements to wrap).

    :param source: clean Python source (0 violations)
    :param n: number of violations to insert
    :param seed: random seed for choosing places
    :param decoy_ratio: decoys per synthetic violation
    :return: the document and its ground truth
    :raises ValueError: if `source` is not clean or `n` places do not fit
    """
    if chelib.find_bare_excepts(source):
        raise ValueError("Base document is not clean")
    rng = random.Random(seed)
    hosts = find_natural_hosts(source)
    n_natural = min(n, len(hosts))
    n_synthetic = n - n_natural
    wrappable = find_wrappable_lines(source)
    if n_synthetic > len(wrappable):
        raise ValueError(
            f"Cannot fit n={n}: {len(hosts)} natural hosts and "
            f"{len(wrappable)} wrappable statements"
        )
    n_decoys = min(
        round(n_synthetic * decoy_ratio), len(wrappable) - n_synthetic
    )
    natural = set(rng.sample(hosts, n_natural))
    blocks = rng.sample(wrappable, n_synthetic + n_decoys)
    synthetic = set(blocks[:n_synthetic])
    decoys = set(blocks[n_synthetic:])
    # Rewrite top to bottom, tracking how far each original line moved.
    out: List[str] = []
    sites: List[Site] = []
    decoy_lines: List[int] = []
    for i, line in enumerate(source.splitlines(keepends=True), start=1):
        if i in natural:
            sites.append(Site(len(out) + 1, "natural"))
            out.append(_make_bare(line))
        elif i in synthetic or i in decoys:
            indent = line[: len(line) - len(line.lstrip())]
            header = "except:" if i in synthetic else "except Exception:"
            out.append(f"{indent}try:\n")
            out.append(f"    {line}" if line.endswith("\n") else f"    {line}\n")
            if i in synthetic:
                sites.append(Site(len(out) + 1, "synthetic"))
            else:
                decoy_lines.append(len(out) + 1)
            out.append(f"{indent}{header}\n")
            out.append(f"{indent}    pass\n")
        else:
            out.append(line)
    text = "".join(out)
    # The checker must find exactly the injected lines.
    found = chelib.find_bare_excepts(text)
    expected = [site.line for site in sites]
    if found != expected:
        raise AssertionError(f"Checker found {found}, injected {expected}")
    return Document(
        text=text,
        sites=sites,
        decoy_lines=decoy_lines,
        n_lines=text.count("\n"),
        seed=seed,
    )


def _planned_lines(
    corpus: Corpus, n: int, base_lines: int, seed: int, decoy_ratio: float
) -> Optional[int]:
    """
    Return the final length for a base of `base_lines`, or None if `n` does
    not fit in that base.
    """
    base = build_base_document(corpus, base_lines, seed)
    n_synthetic = max(0, n - len(find_natural_hosts(base)))
    n_wrappable = len(find_wrappable_lines(base))
    if n_synthetic > n_wrappable:
        return None
    n_decoys = min(round(n_synthetic * decoy_ratio), n_wrappable - n_synthetic)
    return base.count("\n") + _LINES_PER_BLOCK * (n_synthetic + n_decoys)


def make_document(
    corpus: Corpus,
    n: int,
    n_lines: int,
    seed: int,
    *,
    decoy_ratio: float = 1.0,
    min_fill: float = 0.95,
    rule: str = "bare_except",
) -> Document:
    """
    Build a document of about `n_lines` lines with exactly `n` violations.

    For bare_except, synthetic blocks add lines, so the base document must be
    shorter than `n_lines`. A binary search finds the longest base whose
    final length (base plus blocks) is at most `n_lines`. For
    docstring_params no lines are added, so the base has `n_lines` lines.

    :param corpus: output of `load_corpus()`
    :param n: number of violations
    :param n_lines: target length L
    :param seed: random seed for the base text and the places
    :param decoy_ratio: decoys per synthetic violation
    :param min_fill: the final length must be at least this share of L
    :param rule: "bare_except" or "docstring_params"; the corpus must have
        been loaded for the same rule
    :return: the document and its ground truth
    :raises ValueError: if the cell (n, n_lines) cannot be built
    """
    if rule == "docstring_params":
        base = build_base_document(corpus, n_lines, seed)
        if base.count("\n") < min_fill * n_lines:
            raise ValueError(
                f"Base has {base.count(chr(10))} lines, want {n_lines}"
            )
        return inject_params(base, n, seed)
    if rule != "bare_except":
        raise ValueError(f"No injector for rule '{rule}'")
    lo, hi = 1, n_lines
    best_base, best_len = None, 0
    while lo <= hi:
        mid = (lo + hi) // 2
        planned = _planned_lines(corpus, n, mid, seed, decoy_ratio)
        if planned is None:
            # Base too short to hold the synthetic blocks: grow it.
            lo = mid + 1
        elif planned > n_lines:
            hi = mid - 1
        else:
            if planned > best_len:
                best_base, best_len = mid, planned
            lo = mid + 1
    if best_base is None or best_len < min_fill * n_lines:
        raise ValueError(
            f"Cannot build n={n} in {n_lines} lines (best {best_len} lines)"
        )
    base = build_base_document(corpus, best_base, seed)
    return inject(base, n, seed, decoy_ratio=decoy_ratio)


# #############################################################################
# Rule: docstring_params
# #############################################################################

# Names for added parameters: plausible keyword options with a None default.
_PARAM_NAMES = (
    "timeout",
    "verbose",
    "strict",
    "encoding",
    "limit",
    "callback",
    "retries",
    "prefix",
    "cache",
    "flags",
    "debug",
    "context",
    "mode",
    "default",
    "key",
    "options",
    "logger",
    "suffix",
    "depth",
    "quiet",
)


def _param_insert_point(node: ast.AST) -> Optional[Tuple[int, int, bool]]:
    """
    Return where a new last parameter goes: (line, byte column, needs comma).

    The point is right after the last parameter (its annotation or default
    included). For a function with no parameters it is right after `(`.
    Returns None when no parameter can be added: after `**kwargs`, or no
    parameters and type parameters (`def f[T]()`).
    """
    args = node.args
    if args.kwarg is not None:
        return None
    parts: List[ast.AST] = list(args.posonlyargs) + list(args.args)
    if args.vararg is not None:
        parts.append(args.vararg)
    parts += list(args.kwonlyargs)
    parts += list(args.defaults) + [d for d in args.kw_defaults if d is not None]
    if parts:
        end = max((p.end_lineno, p.end_col_offset) for p in parts)
        return end[0], end[1], True
    if getattr(node, "type_params", None):
        return None
    return node.lineno, -1, False


def find_param_hosts(source: str) -> List[Tuple[ast.AST, List[str]]]:
    """
    Return documented functions that can take a new parameter, with the
    names that do not appear anywhere in each function's text.
    """
    hosts = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if not ast.get_docstring(node, clean=False):
            continue
        if _param_insert_point(node) is None:
            continue
        words = set(
            re.findall(r"\w+", ast.get_source_segment(source, node) or "")
        )
        names = [x for x in _PARAM_NAMES if x not in words]
        if names:
            hosts.append((node, names))
    return sorted(hosts, key=lambda h: h[0].lineno)


def inject_params(source: str, n: int, seed: int) -> Document:
    """
    Insert exactly `n` docstring_params violations into a clean `source`.

    Each violation adds a parameter with a None default (e.g. `timeout=None`)
    as the last parameter of a documented function, under a name that
    appears nowhere in that function, so its docstring does not mention it.
    This undoes the natural fix (documenting the parameter) and does not
    change what the code does. No lines are added.

    :param source: clean Python source (0 violations of docstring_params)
    :param n: number of violations to insert
    :param seed: random seed for choosing functions and names
    :return: the document and its ground truth (no decoys)
    :raises ValueError: if `source` is not clean or has fewer than `n` hosts
    """
    if chelib.find_undocumented_params(source):
        raise ValueError("Base document is not clean")
    rng = random.Random(seed)
    hosts = find_param_hosts(source)
    if n > len(hosts):
        raise ValueError(f"Cannot fit n={n}: {len(hosts)} documented functions")
    chosen = sorted(rng.sample(hosts, n), key=lambda h: h[0].lineno)
    lines = source.splitlines(keepends=True)
    edits = []
    for node, names in chosen:
        line, col, comma = _param_insert_point(node)
        name = rng.choice(names)
        if col < 0:
            # No parameters: insert right after the first "(" after the name.
            text = lines[line - 1]
            col = len(
                text[: text.index("(", text.index(node.name)) + 1].encode()
            )
        edits.append((line, col, f", {name}=None" if comma else f"{name}=None"))
    # Apply right to left so earlier columns stay valid (columns are bytes).
    for line, col, text in sorted(edits, reverse=True):
        raw = lines[line - 1].encode("utf-8")
        lines[line - 1] = (raw[:col] + text.encode("utf-8") + raw[col:]).decode(
            "utf-8"
        )
    out = "".join(lines)
    sites = [Site(node.lineno, "added_param") for node, _ in chosen]
    # The checker must find exactly the injected lines.
    found = chelib.find_undocumented_params(out)
    expected = [site.line for site in sites]
    if found != expected:
        raise AssertionError(f"Checker found {found}, injected {expected}")
    return Document(
        text=out, sites=sites, decoy_lines=[], n_lines=out.count("\n"), seed=seed
    )


# #############################################################################
# Rotation (experiment E2)
# #############################################################################


def rotate_document(
    doc: Document, fraction: float, *, rule: str = "bare_except"
) -> Tuple[Document, int]:
    """
    Move about the last `fraction` of a document to its front.

    The cut is at the start of a top-level statement, the one closest to
    leaving `fraction` of the lines after it, so no block is split. The text
    is otherwise unchanged. Sites and decoys keep their kind and only get new
    line numbers, and the checker must find exactly the moved sites, so a
    site can be followed from one version of the document to the other.

    :param doc: a benchmark document
    :param fraction: share of the lines to move, strictly between 0 and 1
    :param rule: the rule of the document, for the check
    :return: the rotated document, and `cut`, the old line that is now line
        1. An old line `x` is now `x - cut + 1` if `x >= cut`, else
        `x + n_lines - cut + 1`.
    :raises ValueError: if `fraction` is out of range or the document has
        only one top-level statement
    """
    if not 0 < fraction < 1:
        raise ValueError(f"fraction must be between 0 and 1, got {fraction}")
    lines = doc.text.splitlines(keepends=True)
    n_lines = len(lines)
    starts = []
    for node in ast.parse(doc.text).body:
        decorators = getattr(node, "decorator_list", [])
        starts.append(min([node.lineno] + [d.lineno for d in decorators]))
    candidates = [s for s in starts if s > 1]
    if not candidates:
        raise ValueError("The document has only one top-level statement")
    target = n_lines - round(n_lines * fraction) + 1
    cut = min(candidates, key=lambda s: (abs(s - target), s))
    if not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    text = "".join(lines[cut - 1 :] + lines[: cut - 1])

    def move(line: int) -> int:
        return line - cut + 1 if line >= cut else line + n_lines - cut + 1

    sites = sorted(
        (Site(move(s.line), s.kind) for s in doc.sites), key=lambda s: s.line
    )
    # The checker must find exactly the moved sites.
    found = chelib.find_violations(text, rule)
    expected = [site.line for site in sites]
    if found != expected:
        raise AssertionError(f"Checker found {found}, expected {expected}")
    rotated = Document(
        text=text,
        sites=sites,
        decoy_lines=sorted(move(x) for x in doc.decoy_lines),
        n_lines=n_lines,
        seed=doc.seed,
    )
    return rotated, cut


def _top_level_starts(text: str) -> List[int]:
    """
    Return the sorted first lines of the top-level statements (decorators
    included), always with line 1.
    """
    starts = {1}
    for node in ast.parse(text).body:
        decorators = getattr(node, "decorator_list", [])
        starts.add(min([node.lineno] + [d.lineno for d in decorators]))
    return sorted(starts)


def split_document(
    doc: Document, chunk_lines: int, *, rule: str = "bare_except"
) -> List[Tuple[int, Document]]:
    """
    Split a document into pieces of at most `chunk_lines` lines (experiment
    E4, chunking).

    Pieces end at top-level statement starts and are filled greedily, so no
    block is split. A single statement longer than `chunk_lines` becomes a
    piece of its own. Each piece is a document numbered from line 1 with the
    sites and decoys inside it, and the checker must find exactly those
    sites in each piece.

    :param doc: a benchmark document
    :param chunk_lines: most lines per piece
    :param rule: the rule of the document, for the check
    :return: (offset, piece) per piece, in document order. A piece line `x`
        is document line `offset + x`.
    """
    if chunk_lines < 1:
        raise ValueError(f"chunk_lines must be positive, got {chunk_lines}")
    lines = doc.text.splitlines(keepends=True)
    n_lines = len(lines)
    boundaries = _top_level_starts(doc.text) + [n_lines + 1]
    cuts = [1]
    prev = 1
    for start in boundaries[1:]:
        if start - cuts[-1] > chunk_lines and prev > cuts[-1]:
            cuts.append(prev)
        prev = start
    pieces = []
    for first, end in zip(cuts, cuts[1:] + [n_lines + 1]):
        offset = first - 1
        text = "".join(lines[first - 1 : end - 1])
        sites = [
            Site(s.line - offset, s.kind)
            for s in doc.sites
            if first <= s.line < end
        ]
        decoys = [x - offset for x in doc.decoy_lines if first <= x < end]
        # The checker must find exactly the sites of the piece.
        found = chelib.find_violations(text, rule)
        expected = [site.line for site in sites]
        if found != expected:
            raise AssertionError(f"Checker found {found}, expected {expected}")
        piece = Document(
            text=text,
            sites=sites,
            decoy_lines=decoys,
            n_lines=end - first,
            seed=doc.seed,
        )
        pieces.append((offset, piece))
    return pieces


# #############################################################################
# Command line
# #############################################################################


def intersect_listings(paths: Sequence[str]) -> Dict[str, object]:
    """
    Return a manifest of the files with the same sha256 in every listing.

    Listings come from `--list_files` on different machines, which must run
    the same Python version.
    """
    listings = [
        json.loads(pathlib.Path(p).read_text(encoding="utf-8")) for p in paths
    ]
    versions = {x["python"] for x in listings}
    if len(versions) != 1:
        raise ValueError(f"Listings come from different Pythons: {versions}")
    common = dict(listings[0]["files"])
    for other in listings[1:]:
        common = {k: v for k, v in common.items() if other["files"].get(k) == v}
    return {"python": versions.pop(), "files": dict(sorted(common.items()))}


def _main() -> None:
    """
    Write one document and print its ground truth, e.g.:

    > python inject_lib.py --n 10 --lines 500 --seed 0 --out doc.py
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--n", type=int)
    parser.add_argument("--lines", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--list_files",
        action="store_true",
        help="write {path: sha256} of this Python's standard library to --out",
    )
    parser.add_argument(
        "--intersect",
        nargs="+",
        help="write a manifest of the files equal in all these listings to --out",
    )
    args = parser.parse_args()
    if args.list_files:
        out = {"python": sys.version.split()[0], "files": list_corpus_files()}
        pathlib.Path(args.out).write_text(
            json.dumps(out, indent=1), encoding="utf-8"
        )
        return
    if args.intersect:
        manifest = intersect_listings(args.intersect)
        pathlib.Path(args.out).write_text(
            manifest_text(manifest["python"], manifest["files"]),
            encoding="utf-8",
        )
        print(f"{args.out}: {len(manifest['files'])} files")
        return
    corpus = load_corpus()
    doc = make_document(corpus, args.n, args.lines, args.seed)
    pathlib.Path(args.out).write_text(doc.text, encoding="utf-8")
    print(f"{args.out}: {doc.n_lines} lines")
    for site in doc.sites:
        print(f"  violation line {site.line} ({site.kind})")
    print(f"  decoys: {doc.decoy_lines}")


if __name__ == "__main__":
    _main()
