"""
Find the places in a Python source that break a rule.

The checker is the ground truth of the benchmark:
- it verifies that every base file is clean (0 violations) before injection
- the injector uses it to prove it inserted exactly N violations
- the scorer re-runs it on the model output to see which places were fixed

Each rule maps a source string to the sorted 1-based line numbers of its
violations. Rules that need the syntax tree raise `SyntaxError` on code that
does not parse, so the scorer can count "the model broke the file" apart from
"0 violations left".

Import as:

import checker_lib as chelib
"""

import argparse
import ast
import logging
from typing import Callable, Dict, List

_LOG = logging.getLogger(__name__)


# #############################################################################
# Rules
# #############################################################################


def find_bare_excepts(source: str) -> List[int]:
    """
    Return the lines of every bare `except:` clause.

    `except Exception:`, `except BaseException:` and `except*` are not bare:
    the rule is syntactic and only flags a handler with no exception type.
    Text that looks like `except:` inside strings, comments or docstrings is
    ignored because the syntax tree only contains real code.

    :param source: Python source code
    :return: sorted 1-based line numbers of the `except` keywords
    :raises SyntaxError: if `source` is not valid Python
    """
    tree = ast.parse(source)
    lines = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.ExceptHandler) and node.type is None
    ]
    return sorted(lines)


# Rule name -> function. New rules (trailing whitespace, %-formatting,
# docstrings) are added here so the injector and scorer can pick them by name.
RULES: Dict[str, Callable[[str], List[int]]] = {
    "bare_except": find_bare_excepts,
}


def find_violations(source: str, rule: str) -> List[int]:
    """
    Return the violation lines of `source` for the rule called `rule`.

    :param source: Python source code
    :param rule: a key of `RULES`, e.g. "bare_except"
    :return: sorted 1-based line numbers
    """
    if rule not in RULES:
        raise ValueError(f"Unknown rule '{rule}', expected one of {sorted(RULES)}")
    return RULES[rule](source)


# #############################################################################
# Command line
# #############################################################################


def _main() -> None:
    """
    Print the violation lines of one or more files, e.g.:

    > python checker_lib.py --rule bare_except some_file.py
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("files", nargs="+", help="Python files to check")
    parser.add_argument("--rule", default="bare_except", choices=sorted(RULES))
    args = parser.parse_args()
    for path in args.files:
        with open(path, encoding="utf-8") as f:
            source = f.read()
        lines = find_violations(source, args.rule)
        print(f"{path}: {len(lines)} {args.rule} {lines}")


if __name__ == "__main__":
    _main()
