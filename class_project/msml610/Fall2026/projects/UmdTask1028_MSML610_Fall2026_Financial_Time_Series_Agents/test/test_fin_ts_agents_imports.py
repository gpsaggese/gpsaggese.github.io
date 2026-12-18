"""
Check the import rules of the benchmark modules (`ARCH1.3`).

The rules follow the import graphs of `docs/02.1-design.benchmark_cases.md` and
`docs/02.4-design.verification.md`:
- The shared leaf and the files copied into the task containers import no project
  module
- No benchmark module imports the course `helpers` packages, which the benchmark
  image does not have

Import as:

import test.test_fin_ts_agents_imports as ttfaimpo
"""

import ast
import fnmatch
import logging
import os
import re
from typing import Dict, List, Optional, Set, Tuple

_LOG = logging.getLogger(__name__)

_PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Course packages that only the course container has.
_COURSE_PACKAGES = {
    "helpers",
    "dev_scripts_helpers",
    "config_root",
    "class_project",
}

# Course template files, which run in the course container, generated dirs, and
# the Harbor pilot fixtures: a toy case and the attack submissions, which run only
# inside the task containers.
_EXCLUDED_PATTERNS = [
    "fin_ts_agents_utils.py",
    "fin_ts_agents.API.py",
    "fin_ts_agents.example.py",
    "test/test_docker_template.py",
    "tasks/*",
    "experiments/*",
    "data/*",
    "harbor/pilot/*",
]

# Ordered rules: the first pattern that matches a file gives the regexes of the
# project modules that the file may import.
# - `{case}` stands for the case of the file, e.g., `fts_01a`
_RULES: List[Tuple[str, List[str]]] = [
    # Shared leaf module.
    ("fin_ts_agents_types.py", []),
    # Copied alone into `/app` and into the verifier `tests/`.
    ("fin_ts_agents_check_format.py", []),
    ("fin_ts_agents_grading.py", []),
    # Business logic without I/O.
    ("fin_ts_agents_datagen.py", ["fin_ts_agents_types"]),
    ("fin_ts_agents_failures.py", ["fin_ts_agents_types"]),
    # Executables and their tests may use every shared module.
    ("fin_ts_agents_*.py", [r"fin_ts_agents_\w+"]),
    ("test/test_fin_ts_agents_*.py", [r"fin_ts_agents_\w+", r"test\..*"]),
    # Test helpers, e.g., the toy case.
    ("test/fin_ts_agents_*.py", [r"fin_ts_agents_\w+"]),
    # Case modules.
    ("cases/*/fts_*_spec.py", ["fin_ts_agents_types"]),
    (
        "cases/*/fts_*_data.py",
        ["fin_ts_agents_types", "fin_ts_agents_datagen", "{case}_spec"],
    ),
    ("cases/*/fts_*_verifier.py", ["fin_ts_agents_grading"]),
    # The reference, the check, the negatives, and the leaky pipeline run inside
    # the task containers, where only the submission interface exists.
    ("cases/*/fts_*_reference.py", []),
    ("cases/*/fts_*_check.py", []),
    ("cases/*/negatives/*.py", []),
    ("cases/*/pipeline/*.py", []),
    (
        "cases/*/test_fts_*_grader.py",
        [r"fin_ts_agents_\w+", r"{case}_\w+"],
    ),
    # Harbor code may use every shared module and its own modules.
    ("harbor/*.py", [r"fin_ts_agents_\w+", r"fin_ts_agents_harbor\w*"]),
    # The cohort config test checks the configs with the runner's code.
    ("harbor/cohort/*.py", [r"fin_ts_agents_\w+"]),
]


def _get_imports(code: str) -> Set[str]:
    """
    Return the full names of the modules that a source code imports.

    :param code: Python source code
    :return: module names, e.g., `{"os", "fin_ts_agents_types"}`
    """
    tree = ast.parse(code)
    names: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            names.add(node.module)
    return names


def _get_rule(rel_path: str) -> Optional[List[str]]:
    """
    Return the allowed project import regexes of a file, or None without a rule.

    :param rel_path: path of the file relative to the project dir
    :return: regexes with `{case}` replaced by the case of the file
    """
    match = re.search(r"cases/(fts_\d\d[ab])/", rel_path)
    case = match.group(1) if match else ""
    rule = None
    for pattern, regexes in _RULES:
        # `fnmatch` lets `*` match `/`, so also require the same dir depth.
        same_depth = rel_path.count("/") == pattern.count("/")
        if same_depth and fnmatch.fnmatch(rel_path, pattern):
            rule = [regex.replace("{case}", case) for regex in regexes]
            break
    return rule


def _find_violations(
    rel_path: str, code: str, project_modules: Set[str]
) -> List[str]:
    """
    Return the forbidden imports of one file.

    :param rel_path: path of the file relative to the project dir
    :param code: source code of the file
    :param project_modules: names of the modules of the project
    :return: one message per forbidden import
    """
    allowed = _get_rule(rel_path)
    violations = []
    if allowed is None:
        violations.append(f"{rel_path}: no import rule")
        allowed = []
    for name in sorted(_get_imports(code)):
        top = name.split(".")[0]
        is_project = top in project_modules or top == "test"
        is_allowed = any(re.fullmatch(regex, name) for regex in allowed)
        if top in _COURSE_PACKAGES:
            violations.append(f"{rel_path}: imports course package '{name}'")
        elif is_project and not is_allowed:
            violations.append(f"{rel_path}: imports project module '{name}'")
    return violations


def _get_project_files() -> Dict[str, str]:
    """
    Return the source code of every benchmark module, by relative path.
    """
    files: Dict[str, str] = {}
    for dir_path, dir_names, file_names in os.walk(_PROJECT_DIR):
        dir_names[:] = [d for d in dir_names if not d.startswith((".", "__"))]
        for file_name in file_names:
            if not file_name.endswith(".py"):
                continue
            path = os.path.join(dir_path, file_name)
            rel_path = os.path.relpath(path, _PROJECT_DIR)
            if any(fnmatch.fnmatch(rel_path, p) for p in _EXCLUDED_PATTERNS):
                continue
            with open(path, encoding="utf-8") as file:
                files[rel_path] = file.read()
    return files


# #############################################################################
# Test_find_violations
# #############################################################################


class Test_find_violations:
    """
    Check the import rules on the modules of the project and on toy sources.
    """

    def test1(self) -> None:
        """
        Check that every benchmark module of the project follows its rule.
        """
        # Prepare inputs.
        files = _get_project_files()
        project_modules = {
            os.path.splitext(os.path.basename(path))[0] for path in files
        }
        # Prepare outputs.
        expected: List[str] = []
        # Run test.
        violations = []
        for rel_path, code in sorted(files.items()):
            violations.extend(_find_violations(rel_path, code, project_modules))
        # Check outputs.
        assert violations == expected

    def test2(self) -> None:
        """
        Check that a reference that imports a project module is flagged.
        """
        # Prepare inputs.
        rel_path = "cases/fts_01a/fts_01a_reference.py"
        code = "import os\nimport fts_01a_spec\nimport pandas as pd\n"
        project_modules = {"fts_01a_spec", "fts_01a_reference"}
        # Prepare outputs.
        expected = [
            (
                "cases/fts_01a/fts_01a_reference.py: imports project module "
                "'fts_01a_spec'"
            )
        ]
        # Run test.
        actual = _find_violations(rel_path, code, project_modules)
        # Check outputs.
        assert actual == expected

    def test3(self) -> None:
        """
        Check that a data builder may import its own spec but not another one.
        """
        # Prepare inputs.
        rel_path = "cases/fts_01a/fts_01a_data.py"
        code = "import fts_01a_spec\nimport fts_02a_spec\n"
        project_modules = {"fts_01a_spec", "fts_02a_spec"}
        # Prepare outputs.
        expected = [
            "cases/fts_01a/fts_01a_data.py: imports project module 'fts_02a_spec'"
        ]
        # Run test.
        actual = _find_violations(rel_path, code, project_modules)
        # Check outputs.
        assert actual == expected

    def test4(self) -> None:
        """
        Check that the course packages and files without a rule are flagged.
        """
        # Prepare inputs.
        rel_path = "tools/fin_ts_agents_tool.py"
        code = "import helpers.hdbg as hdbg\n"
        # Prepare outputs.
        expected = [
            "tools/fin_ts_agents_tool.py: no import rule",
            "tools/fin_ts_agents_tool.py: imports course package 'helpers.hdbg'",
        ]
        # Run test.
        actual = _find_violations(rel_path, code, set())
        # Check outputs.
        assert actual == expected
