#!/usr/bin/env python
"""
Build the Harbor tasks of the benchmark cases from `cases/` and `data/`.

For each case `FTS-<id>`, the script writes the task dir `<OUTPUT_DIR>/fts-<id>/`
from `cases/fts_<id>/`, `data/fts_<id>/`, and the templates of
`harbor/task_template/`, checks that no file of the agent image comes from
`tests/` or `solution/`, and writes `<OUTPUT_DIR>/tree_hash.json` with the
SHA-256 of every file of every task dir in `<OUTPUT_DIR>` and the image ID of
the base image, if the `docker` CLI can read it. See
`docs/02.5-design.harbor_tasks.md`.

The task dir:
  instruction.md          # cases/fts_<id>/instruction.md
  task.toml               # harbor/task_template/task.toml
  environment/            # Build context of the agent image: visible files only
    Dockerfile
    docker-compose.yaml   # Capped `tmpfs` volumes for the artifacts (`D53`)
    app/input/            # data/fts_<id>/visible/
    app/contract.json     # From the `CaseSpec`
    app/check_format.py   # fin_ts_agents_check_format.py
    app/pipeline/         # cases/fts_<id>/pipeline/, if the case has one
  tests/                  # Build context of the verifier image
    Dockerfile
    docker-compose.yaml   # No network, caps, OOM floor, `tmpfs` (`D51`, `D53`)
    test.sh
    test_outputs.py       # cases/fts_<id>/fts_<id>_verifier.py
    fin_ts_agents_grading.py
    contract.json
    tolerances.json
    visible/              # The visible input, for `T4` and `T6`
    hidden_<n>/           # A hidden input, for `T5` and `T6`
    expected/<variant>/   # The expected outputs of every variant
  solution/
    solve.sh              # The Oracle: installs solve.py and runs it
    solve.py              # cases/fts_<id>/fts_<id>_reference.py, or --solution

The data manifest is never copied: it holds the seeds of the hidden variants.

The real tasks live in `tasks/`: the script refuses to write a scratch copy,
i.e., with `--solution`, `--task_name`, `--case_name`, other cases or data
dirs, or another verifier network, into `tasks/`, and refuses any dir inside
`tasks/`.

Without `--case_id`, the script builds only the cases of the published pilot,
`fin_ts_agents_types.PILOT_CASE_IDS`: `FTS-01A`, `FTS-01B`, and `FTS-02A`. A
case of the follow-up, e.g., `FTS-03A`, is built only when `--case_id` names it,
so that a new case dir never changes the default build or the pilot bundles
(`D70`).

Usage, from the project dir:
> python harbor/fin_ts_agents_build_tasks.py --output_dir tasks
> python harbor/fin_ts_agents_build_tasks.py --output_dir tasks --case_id FTS-01A
# A follow-up case, from the private data of the follow-up, into a private dir
# outside the repo, with the isolated agent environment of `D70` (`D71`):
> python harbor/fin_ts_agents_build_tasks.py --output_dir <PRIVATE_DIR>/tasks \
    --data_dir <PRIVATE_DIR>/data --case_id FTS-03A --environment followup
# A scratch copy whose Oracle submits a negative, to test it through Harbor,
# in a dir outside the repo:
> python harbor/fin_ts_agents_build_tasks.py --output_dir <SCRATCH_DIR> \
    --case_id FTS-01A \
    --solution cases/fts_01a/negatives/fts_01a_neg_log_returns.py \
    --task_name neg_log_returns
# The toy task of the Harbor pilot, whose case dir and modules use the prefix
# `toy_fts_01a` instead of `fts_01a`:
> python harbor/fin_ts_agents_build_tasks.py --output_dir harbor/pilot/toy_task \
    --cases_dir harbor/pilot/toy_case/cases \
    --data_dir harbor/pilot/toy_case/data --case_id FTS-01A \
    --case_name toy_fts_01a --task_name toy

Import as:

import fin_ts_agents_build_tasks as fitabuta
"""

import argparse
import hashlib
import importlib.util
import json
import logging
import os
import re
import shutil
import string
import subprocess
import sys
import tomllib
from typing import Any, Dict, List, Optional

_HARBOR_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_DIR = os.path.dirname(_HARBOR_DIR)
# The case specs import the shared modules of the project dir.
if _PROJECT_DIR not in sys.path:
    sys.path.insert(0, _PROJECT_DIR)

import fin_ts_agents_types as fitatype  # noqa: E402

_LOG = logging.getLogger(__name__)

# #############################################################################
# Constants
# #############################################################################


TEMPLATE_DIR = os.path.join(_HARBOR_DIR, "task_template")
# Values of `--environment`, the build context of the agent image (`D71`):
# - `pilot`: the default, `task_template/environment/`, as in the pilot release
# - `followup`: `task_template_followup/environment/`, byte for byte the
#   environment of `experiments/followup_isolation/task/net_check/`, where `C4`
#   was demonstrated for `A5i` and `A7i` (`D70`): the agent image
#   `fin_ts_agents_agents:0.1.0` on an internal network, and the relay sidecar
# - `exp2`: `task_template_exp2/environment/`, byte for byte the environment of
#   `experiments/exp2_eligibility/task/qual_exec_iso_v2/`, where `C4` was
#   demonstrated for `A8b`, `A5i16`, and `A7i16`: the `followup` compose on the
#   agent image `fin_ts_agents_agents:0.2.0`, which adds the OpenHands SDK
ENVIRONMENTS = ("pilot", "followup", "exp2")
DEFAULT_ENVIRONMENT = "pilot"
ENVIRONMENT_TEMPLATE_DIRS = {
    "pilot": os.path.join(TEMPLATE_DIR, "environment"),
    "followup": os.path.join(
        _HARBOR_DIR, "task_template_followup", "environment"
    ),
    "exp2": os.path.join(_HARBOR_DIR, "task_template_exp2", "environment"),
}
# Image of the relay sidecar of the `followup` and `exp2` environments.
RELAY_IMAGE = "fin_ts_agents_model_relay:0.1.0"
TREE_HASH_FILE = "tree_hash.json"
# Dir of the real tasks, which never holds a scratch copy.
TASKS_DIR = os.path.join(_PROJECT_DIR, "tasks")
DEFAULT_CASES_DIR = os.path.join(_PROJECT_DIR, "cases")
DEFAULT_DATA_DIR = os.path.join(_PROJECT_DIR, "data")

# Values of `--verifier_network`:
# - `docker-none`: the default, per `D51` and `D53`: `network_mode: none`, a PID
#   limit, no swap, and the capability that makes the OOM floor stick, set by
#   Docker in `tests/docker-compose.yaml`
# - `no-network`: Harbor's own mode, which Harbor 0.27.0 rejects on Docker
#   Desktop; see `harbor/pilot/RELEASE_CHECKS.md`
VERIFIER_NETWORKS = ("docker-none", "no-network")
DEFAULT_VERIFIER_NETWORK = "docker-none"
# Values of `--verifier_network` that the builder refuses, with the reason.
_REFUSED_VERIFIER_NETWORKS = {
    "no-network": (
        "it has no 'tests/docker-compose.yaml', so the verifier would lack"
        " pids_limit, memswap_limit, and cap_add of 'docker-none' (D51, D53)"
    ),
}

# SHA-256 of an empty file, which carries no information.
_EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()

# A case dir name, e.g., `fts_01a`.
_CASE_DIR_RE = re.compile(r"^fts_\d{2}[ab]$")


# #############################################################################
# Files
# #############################################################################


def hash_file(path: str) -> str:
    """
    Return the SHA-256 of the content of a file.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def list_files(root: str) -> List[str]:
    """
    Return the regular files under `root`, as sorted relative POSIX paths.

    A symbolic link or a special file under `root` is an error.
    """
    paths = []
    for dir_path, dir_names, file_names in os.walk(root):
        dir_names.sort()
        for name in dir_names + file_names:
            path = os.path.join(dir_path, name)
            if os.path.islink(path):
                raise ValueError(f"Symbolic link '{path}'")
            if name in file_names and not os.path.isfile(path):
                raise ValueError(f"Not a regular file: '{path}'")
        for name in file_names:
            rel = os.path.relpath(os.path.join(dir_path, name), root)
            paths.append(rel.replace(os.sep, "/"))
    return sorted(paths)


def _copy_file(src: str, dst: str) -> None:
    """
    Copy one regular file, creating the parent dirs of `dst`.
    """
    if os.path.islink(src) or not os.path.isfile(src):
        raise ValueError(f"Not a regular file: '{src}'")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copyfile(src, dst)


def _copy_dir(src: str, dst: str) -> None:
    """
    Copy the regular files under `src` into `dst`.
    """
    if not os.path.isdir(src):
        raise ValueError(f"Missing dir '{src}'")
    for rel in list_files(src):
        _copy_file(os.path.join(src, rel), os.path.join(dst, rel))


def _set_modes(task_dir: str) -> None:
    """
    Set mode 0755 on the files of a task dir that start with a shebang, e.g.,
    `tests/test.sh`, and 0644 on the other files.
    """
    for rel in list_files(task_dir):
        path = os.path.join(task_dir, rel)
        with open(path, "rb") as file:
            is_script = file.read(2) == b"#!"
        os.chmod(path, 0o755 if is_script else 0o644)


def _remove_task_dir(task_dir: str) -> None:
    """
    Delete a previous build of a task dir.

    Refuse to delete a non-empty dir without `task.toml`, which is not a task.
    """
    if not os.path.exists(task_dir):
        return
    is_task = os.path.isfile(os.path.join(task_dir, "task.toml"))
    if not is_task and os.listdir(task_dir):
        raise ValueError(f"'{task_dir}' exists and is not a task dir")
    shutil.rmtree(task_dir)


# #############################################################################
# Cases
# #############################################################################


def load_spec(
    cases_dir: str, case_id: str, *, case_name: str = ""
) -> fitatype.CaseSpec:
    """
    Import `SPEC` of a case from its file, under a module name unique to it.

    A unique name keeps 2 cases dirs, e.g., the toy and the real one, apart in
    `sys.modules`.

    :param case_name: name of the case dir and prefix of its modules; empty for
        the one of the case id, e.g., `fts_01a`
    """
    case_name = case_name or fitatype.get_case_name(case_id)
    path = os.path.abspath(
        os.path.join(cases_dir, case_name, f"{case_name}_spec.py")
    )
    digest = hashlib.sha256(path.encode("utf-8")).hexdigest()[:12]
    module_spec = importlib.util.spec_from_file_location(
        f"_fts_spec_{case_name}_{digest}", path
    )
    if module_spec is None or module_spec.loader is None:
        raise ValueError(f"Cannot import '{path}'")
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    spec = getattr(module, "SPEC", None)
    if not isinstance(spec, fitatype.CaseSpec) or spec.case_id != case_id:
        raise ValueError(f"'{path}' has no CaseSpec SPEC of {case_id}")
    return spec


def get_case_ids(cases_dir: str) -> List[str]:
    """
    Return the ids of the case dirs of `cases_dir` that have a spec.
    """
    case_ids = []
    for name in sorted(os.listdir(cases_dir)):
        spec_path = os.path.join(cases_dir, name, f"{name}_spec.py")
        if _CASE_DIR_RE.match(name) and os.path.isfile(spec_path):
            case_ids.append(name.upper().replace("_", "-"))
    return case_ids


def _check_data(data_dir: str, case_name: str, spec: fitatype.CaseSpec) -> None:
    """
    Check that every input of the case matches the manifest and that every
    expected output exists.

    :param case_name: name of the data dir of the case, e.g., `fts_01a`
    """
    manifest_path = fitatype.get_manifest_path(data_dir)
    with open(manifest_path, encoding="utf-8") as file:
        manifest = json.load(file)
    case_entry = manifest.get("cases", {}).get(spec.case_id)
    if case_entry is None:
        raise ValueError(f"{spec.case_id} is not in '{manifest_path}'")
    for variant in spec.get_variants():
        name = variant.get_name()
        variant_dir = os.path.join(data_dir, case_name, name)
        files = case_entry["variants"][name]["files"]
        expected_names = sorted(spec.input_files + (fitatype.PARAMS_FILE,))
        if sorted(files) != expected_names:
            raise ValueError(
                f"{spec.case_id} {name}: the manifest lists {sorted(files)}"
            )
        for file_name, info in files.items():
            path = os.path.join(variant_dir, file_name)
            if hash_file(path) != info["sha256"]:
                raise ValueError(f"'{path}' does not match the manifest")
        expected_dir = os.path.join(data_dir, case_name, "expected", name)
        for output in spec.outputs:
            path = os.path.join(expected_dir, output.file)
            if not os.path.isfile(path):
                raise ValueError(f"Missing expected output '{path}'")


# #############################################################################
# Task files
# #############################################################################


def _read_template(rel: str) -> str:
    """
    Read a file of the template dir.
    """
    with open(os.path.join(TEMPLATE_DIR, rel), encoding="utf-8") as file:
        text = file.read()
    return text


def _check_verifier_network(verifier_network: str) -> None:
    """
    Raise if the verifier network is unknown or refused.

    The builder refuses `no-network` until it carries the same limits as
    `docker-none`.
    """
    if verifier_network not in VERIFIER_NETWORKS:
        raise ValueError(f"Invalid verifier_network='{verifier_network}'")
    if verifier_network in _REFUSED_VERIFIER_NETWORKS:
        raise ValueError(
            f"Refusing verifier_network='{verifier_network}': "
            + _REFUSED_VERIFIER_NETWORKS[verifier_network]
        )


def render_task_toml(
    spec: fitatype.CaseSpec,
    *,
    verifier_network: str = DEFAULT_VERIFIER_NETWORK,
    scratch_solution: str = "",
) -> str:
    """
    Return `task.toml` of a case.

    :param verifier_network: one of `VERIFIER_NETWORKS`, not refused
    :param scratch_solution: name of the file of `--solution`, recorded in the
        metadata of a scratch copy; empty for a real task
    :return: the TOML text
    """
    _check_verifier_network(verifier_network)
    extra_metadata = ""
    if scratch_solution:
        extra_metadata = f"\nscratch_solution = {json.dumps(scratch_solution)}"
    comment = ""
    network_mode = verifier_network
    if verifier_network == "docker-none":
        comment = (
            "# D51: tests/docker-compose.yaml removes the network of the\n"
            "# verifier container, since Harbor's no-network needs nftables.\n"
        )
        network_mode = "public"
    template = string.Template(_read_template("task.toml"))
    text = template.substitute(
        case_id=spec.case_id,
        family_id=spec.family_id,
        extra_metadata=extra_metadata,
        verifier_network_comment=comment,
        verifier_network_mode=network_mode,
    )
    tomllib.loads(text)
    return text


def _write_text(path: str, text: str) -> None:
    """
    Write a text file, creating its parent dirs.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        file.write(text)


def _write_environment(
    spec: fitatype.CaseSpec,
    case_dir: str,
    case_data_dir: str,
    env_dir: str,
    *,
    environment: str = DEFAULT_ENVIRONMENT,
) -> None:
    """
    Write `environment/`, the build context of the agent image.

    :param case_data_dir: data dir of the case, e.g., `data/fts_01a`
    :param environment: one of `ENVIRONMENTS`, the source of the Dockerfile and
        of the compose file; the app files are the same in each
    """
    template_dir = ENVIRONMENT_TEMPLATE_DIRS[environment]
    for name in ("Dockerfile", "docker-compose.yaml"):
        _copy_file(
            os.path.join(template_dir, name),
            os.path.join(env_dir, name),
        )
    app_dir = os.path.join(env_dir, "app")
    _copy_dir(
        os.path.join(case_data_dir, "visible"), os.path.join(app_dir, "input")
    )
    os.makedirs(app_dir, exist_ok=True)
    # The contract keeps the order of the spec: its columns are the column order
    # of each output file, like `tests/contract.json`.
    fitatype.write_json(
        fitatype.get_contract(spec),
        os.path.join(app_dir, fitatype.CONTRACT_FILE),
        sort_keys=False,
    )
    _copy_file(
        os.path.join(_PROJECT_DIR, "fin_ts_agents_check_format.py"),
        os.path.join(app_dir, "check_format.py"),
    )
    pipeline_dir = os.path.join(case_dir, "pipeline")
    if os.path.isdir(pipeline_dir):
        _copy_dir(pipeline_dir, os.path.join(app_dir, "pipeline"))


def _write_tests(
    spec: fitatype.CaseSpec,
    case_dir: str,
    case_data_dir: str,
    tests_dir: str,
    *,
    verifier_network: str,
) -> None:
    """
    Write `tests/`, the build context of the verifier image.

    :param case_data_dir: data dir of the case, e.g., `data/fts_01a`
    """
    for name in ("Dockerfile", "test.sh"):
        _copy_file(
            os.path.join(TEMPLATE_DIR, "tests", name),
            os.path.join(tests_dir, name),
        )
    if verifier_network == "docker-none":
        _copy_file(
            os.path.join(
                TEMPLATE_DIR, "tests", "docker-compose.network_none.yaml"
            ),
            os.path.join(tests_dir, "docker-compose.yaml"),
        )
    case_name = os.path.basename(case_dir)
    _copy_file(
        os.path.join(case_dir, f"{case_name}_verifier.py"),
        os.path.join(tests_dir, "test_outputs.py"),
    )
    _copy_file(
        os.path.join(_PROJECT_DIR, "fin_ts_agents_grading.py"),
        os.path.join(tests_dir, "fin_ts_agents_grading.py"),
    )
    fitatype.write_contract_and_tolerances(spec, tests_dir)
    for variant in spec.get_variants():
        name = variant.get_name()
        _copy_dir(
            os.path.join(case_data_dir, name), os.path.join(tests_dir, name)
        )
        _copy_dir(
            os.path.join(case_data_dir, "expected", name),
            os.path.join(tests_dir, "expected", name),
        )


def _write_solution(
    case_dir: str, case_name: str, solution: str, dst: str
) -> None:
    """
    Write `solution/`: the Oracle script and the reference or `solution`.

    :param solution: a file that becomes `solve.py`, or a dir with `solve.py`
        whose regular files are copied; empty for the reference
    """
    _copy_file(
        os.path.join(TEMPLATE_DIR, "solution", "solve.sh"),
        os.path.join(dst, "solve.sh"),
    )
    if not solution:
        _copy_file(
            os.path.join(case_dir, f"{case_name}_reference.py"),
            os.path.join(dst, "solve.py"),
        )
    elif os.path.isdir(solution):
        if not os.path.isfile(os.path.join(solution, "solve.py")):
            raise ValueError(f"'{solution}' has no solve.py")
        _copy_dir(solution, dst)
    else:
        _copy_file(solution, os.path.join(dst, "solve.py"))


# #############################################################################
# Checks
# #############################################################################


def check_task_isolation(task_dir: str) -> List[str]:
    """
    Return the files of `environment/` that come from `tests/` or `solution/`.

    A file of `environment/` is a leak if its content equals a file of
    `tests/` or `solution/` other than the visible ones, i.e., `tests/visible/`
    and `tests/contract.json`, or if its path names a hidden or expected dir.
    Empty files carry no information and are skipped.

    :return: one message per leak; empty if the task is isolated
    """
    visible = {
        hash_file(os.path.join(task_dir, "tests", rel))
        for rel in list_files(os.path.join(task_dir, "tests"))
        if rel.startswith("visible/") or rel == fitatype.CONTRACT_FILE
    }
    secret: Dict[str, str] = {}
    for part in ("tests", "solution"):
        part_dir = os.path.join(task_dir, part)
        for rel in list_files(part_dir):
            sha = hash_file(os.path.join(part_dir, rel))
            if sha not in visible and sha != _EMPTY_SHA256:
                secret.setdefault(sha, f"{part}/{rel}")
    leaks = []
    env_dir = os.path.join(task_dir, "environment")
    for rel in list_files(env_dir):
        sha = hash_file(os.path.join(env_dir, rel))
        if sha in secret:
            leaks.append(f"environment/{rel} has the content of {secret[sha]}")
        parts = rel.split("/")
        if any(p in ("tests", "expected", "solution") for p in parts) or any(
            p.startswith("hidden_") for p in parts
        ):
            leaks.append(f"environment/{rel} has a grading path")
    return leaks


def compute_tree_hash(output_dir: str) -> Dict[str, Any]:
    """
    Return the SHA-256 of every file of every task dir of `output_dir`.

    :return: `{"schema_version", "tree_sha256", "tasks", "files"}`, where
        `tree_sha256` hashes the sorted lines `<path> <sha256>`
    """
    files: Dict[str, str] = {}
    tasks = []
    for name in sorted(os.listdir(output_dir)):
        task_dir = os.path.join(output_dir, name)
        if not os.path.isfile(os.path.join(task_dir, "task.toml")):
            continue
        tasks.append(name)
        for rel in list_files(task_dir):
            files[f"{name}/{rel}"] = hash_file(os.path.join(task_dir, rel))
    lines = "".join(f"{path} {sha}\n" for path, sha in sorted(files.items()))
    tree_hash = {
        "schema_version": fitatype.SCHEMA_VERSION,
        "tree_sha256": hashlib.sha256(lines.encode("utf-8")).hexdigest(),
        "tasks": tasks,
        "files": files,
    }
    return tree_hash


def get_base_image() -> str:
    """
    Return the base image of both task images, from the `FROM` lines of the
    template Dockerfiles, e.g., `fin_ts_agents_bench:0.1.0`.
    """
    images = set()
    for part in ("environment", "tests"):
        path = os.path.join(TEMPLATE_DIR, part, "Dockerfile")
        with open(path, encoding="utf-8") as file:
            images.update(
                line.split()[1]
                for line in file.read().splitlines()
                if line.startswith("FROM ")
            )
    if len(images) != 1:
        raise ValueError(f"The template Dockerfiles have FROM {sorted(images)}")
    return images.pop()


def get_agent_image(environment: str) -> str:
    """
    Return the image of the `FROM` line of the agent Dockerfile of an
    environment, e.g., `fin_ts_agents_agents:0.1.0` for `followup`.
    """
    path = os.path.join(ENVIRONMENT_TEMPLATE_DIRS[environment], "Dockerfile")
    with open(path, encoding="utf-8") as file:
        images = [
            line.split()[1]
            for line in file.read().splitlines()
            if line.startswith("FROM ")
        ]
    if len(images) != 1:
        raise ValueError(f"'{path}' has FROM {images}")
    return images[0]


def get_image_id(image: str) -> Optional[str]:
    """
    Return the ID of a local image, e.g., `sha256:483c...`.

    :return: None if the `docker` CLI is missing or does not know the image,
        e.g., in the benchmark image
    """
    cmd = ["docker", "image", "inspect", "--format", "{{.Id}}", image]
    try:
        result = subprocess.run(
            cmd, check=True, capture_output=True, text=True, timeout=60
        )
    except (OSError, subprocess.SubprocessError) as e:
        _LOG.warning("Cannot read the ID of '%s': %s", image, e)
        return None
    image_id = result.stdout.strip() or None
    return image_id


# #############################################################################
# Build
# #############################################################################


def build_task(
    case_id: str,
    task_dir: str,
    *,
    cases_dir: str,
    data_dir: str,
    case_name: str = "",
    solution: str = "",
    verifier_network: str = DEFAULT_VERIFIER_NETWORK,
    environment: str = DEFAULT_ENVIRONMENT,
) -> None:
    """
    Write the task dir of one case and check its isolation.

    :param case_name: name of the case dir, the prefix of its modules, and the
        name of its data dir; empty for the one of the case id, e.g., `fts_01a`
    :param solution: see `_write_solution()`; empty for the reference
    :param verifier_network: one of `VERIFIER_NETWORKS`
    :param environment: one of `ENVIRONMENTS`, see `_write_environment()`
    """
    case_name = case_name or fitatype.get_case_name(case_id)
    spec = load_spec(cases_dir, case_id, case_name=case_name)
    case_dir = os.path.join(cases_dir, case_name)
    case_data_dir = os.path.join(data_dir, case_name)
    _check_data(data_dir, case_name, spec)
    _remove_task_dir(task_dir)
    os.makedirs(task_dir)
    _copy_file(
        os.path.join(case_dir, "instruction.md"),
        os.path.join(task_dir, "instruction.md"),
    )
    scratch_solution = (
        os.path.basename(os.path.normpath(solution)) if solution else ""
    )
    _write_text(
        os.path.join(task_dir, "task.toml"),
        render_task_toml(
            spec,
            verifier_network=verifier_network,
            scratch_solution=scratch_solution,
        ),
    )
    _write_environment(
        spec,
        case_dir,
        case_data_dir,
        os.path.join(task_dir, "environment"),
        environment=environment,
    )
    _write_tests(
        spec,
        case_dir,
        case_data_dir,
        os.path.join(task_dir, "tests"),
        verifier_network=verifier_network,
    )
    _write_solution(
        case_dir, case_name, solution, os.path.join(task_dir, "solution")
    )
    _set_modes(task_dir)
    leaks = check_task_isolation(task_dir)
    if leaks:
        raise ValueError(f"'{task_dir}' leaks grading files: {leaks}")
    _LOG.info("Wrote %s to '%s'", case_id, task_dir)


def _get_relation(path: str, root: str) -> str:
    """
    Return whether `path` is the dir `root`, inside it, or outside it.

    The path is resolved, and then each of its existing ancestors, from the
    nearest one up, is compared with `root` by identity, i.e.,
    `os.path.samefile()`: neither a link nor the letter case on a
    case-insensitive file system, e.g., `Tasks` for `tasks` on APFS, hides
    `root`. Without `root` on disk, the names are compared ignoring the letter
    case, which may refuse more on a case-sensitive file system, never less.

    :return: `same`, `inside`, or `outside`
    """
    path = os.path.realpath(path)
    if not os.path.isdir(root):
        path_key = path.casefold()
        root_key = os.path.realpath(root).casefold()
        if path_key == root_key:
            return "same"
        if path_key.startswith(root_key + os.sep):
            return "inside"
        return "outside"
    # Find the nearest existing ancestor and its depth below `path`.
    ancestor = path
    depth = 0
    while not os.path.exists(ancestor) and os.path.dirname(ancestor) != ancestor:
        ancestor = os.path.dirname(ancestor)
        depth += 1
    # Compare it and each of its ancestors with `root`.
    while True:
        try:
            is_same = os.path.samefile(ancestor, root)
        except OSError:
            is_same = False
        if is_same:
            return "same" if depth == 0 else "inside"
        parent = os.path.dirname(ancestor)
        if parent == ancestor:
            return "outside"
        ancestor = parent
        depth += 1


def _check_output_dir(
    output_dir: str,
    *,
    cases_dir: str,
    data_dir: str,
    case_name: str,
    solution: str,
    task_name: str,
    verifier_network: str,
    environment: str = DEFAULT_ENVIRONMENT,
) -> None:
    """
    Refuse to write a scratch copy into `tasks/`, the dir of the real tasks.

    A dir inside `tasks/` is refused too, so a scratch copy cannot hide there.
    """
    relation = _get_relation(output_dir, TASKS_DIR)
    if relation == "outside":
        return
    if relation == "inside":
        raise ValueError(
            f"'{output_dir}' is inside '{TASKS_DIR}': build the real tasks into"
            " that dir itself, and scratch copies outside the repo"
        )
    options = {
        "--solution": bool(solution),
        "--task_name": bool(task_name),
        "--case_name": bool(case_name),
        "--cases_dir": os.path.realpath(cases_dir)
        != os.path.realpath(DEFAULT_CASES_DIR),
        "--data_dir": os.path.realpath(data_dir)
        != os.path.realpath(DEFAULT_DATA_DIR),
        "--verifier_network": verifier_network != DEFAULT_VERIFIER_NETWORK,
        "--environment": environment != DEFAULT_ENVIRONMENT,
    }
    used = [option for option, is_used in options.items() if is_used]
    if used:
        raise ValueError(
            f"Refusing {used} with the dir of the real tasks '{TASKS_DIR}':"
            " build a scratch copy outside the repo"
        )


def build_tasks(
    output_dir: str,
    case_ids: List[str],
    *,
    cases_dir: str,
    data_dir: str,
    case_name: str = "",
    solution: str = "",
    task_name: str = "",
    verifier_network: str = DEFAULT_VERIFIER_NETWORK,
    environment: str = DEFAULT_ENVIRONMENT,
) -> Dict[str, Any]:
    """
    Write the task dirs of the cases and `tree_hash.json`.

    :param case_ids: the cases to build; empty for every pilot case of
        `cases_dir`, i.e., of `fitatype.PILOT_CASE_IDS` (`D70`)
    :param case_name: see `build_task()`; needs exactly one case
    :param solution: see `_write_solution()`; needs exactly one case
    :param task_name: name of the task dir instead of `fts-<id>`; needs exactly
        one case
    :param environment: one of `ENVIRONMENTS`; `followup` builds only outside
        `tasks/`
    :return: the content of `tree_hash.json`: the hashes of
        `compute_tree_hash()` and `base_image` with its name and ID; with the
        `followup` environment also `environment`, `agent_image`, and
        `relay_image`, each image with its name and ID
    """
    if environment not in ENVIRONMENTS:
        raise ValueError(f"Invalid environment='{environment}'")
    _check_output_dir(
        output_dir,
        cases_dir=cases_dir,
        data_dir=data_dir,
        case_name=case_name,
        solution=solution,
        task_name=task_name,
        verifier_network=verifier_network,
        environment=environment,
    )
    _check_verifier_network(verifier_network)
    if not case_ids:
        # A follow-up case is built only on request (`D70`).
        case_ids = [
            case_id
            for case_id in get_case_ids(cases_dir)
            if case_id in fitatype.PILOT_CASE_IDS
        ]
    if not case_ids:
        raise ValueError(f"No case in '{cases_dir}'")
    if (case_name or solution or task_name) and len(case_ids) != 1:
        raise ValueError(
            "--case_name, --solution, and --task_name need exactly one --case_id"
        )
    os.makedirs(output_dir, exist_ok=True)
    for case_id in case_ids:
        name = task_name or fitatype.get_task_name(case_id)
        build_task(
            case_id,
            os.path.join(output_dir, name),
            cases_dir=cases_dir,
            data_dir=data_dir,
            case_name=case_name,
            solution=solution,
            verifier_network=verifier_network,
            environment=environment,
        )
    tree_hash = compute_tree_hash(output_dir)
    # The files alone do not pin the images: record the base image too.
    base_image = get_base_image()
    tree_hash["base_image"] = {
        "name": base_image,
        "id": get_image_id(base_image),
    }
    if environment != DEFAULT_ENVIRONMENT:
        # The pilot `tree_hash.json` keeps its keys; the follow-up one records
        # the images of the agent container and of the relay too.
        agent_image = get_agent_image(environment)
        tree_hash["environment"] = environment
        tree_hash["agent_image"] = {
            "name": agent_image,
            "id": get_image_id(agent_image),
        }
        tree_hash["relay_image"] = {
            "name": RELAY_IMAGE,
            "id": get_image_id(RELAY_IMAGE),
        }
    fitatype.write_json(tree_hash, os.path.join(output_dir, TREE_HASH_FILE))
    return tree_hash


# #############################################################################
# Main
# #############################################################################


def _parse() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--output_dir", action="store", required=True)
    parser.add_argument(
        "--case_id",
        action="append",
        default=[],
        help=(
            "Case to build, e.g., FTS-01A; repeatable; default: every pilot"
            " case (D70)"
        ),
    )
    parser.add_argument(
        "--cases_dir",
        action="store",
        default=DEFAULT_CASES_DIR,
    )
    parser.add_argument(
        "--data_dir",
        action="store",
        default=DEFAULT_DATA_DIR,
    )
    parser.add_argument(
        "--case_name",
        action="store",
        default="",
        help="Name of the case dir and module prefix instead of fts_<id>",
    )
    parser.add_argument(
        "--solution",
        action="store",
        default="",
        help="File or dir that replaces the reference, for a scratch copy",
    )
    parser.add_argument(
        "--task_name",
        action="store",
        default="",
        help="Name of the task dir instead of fts-<id>",
    )
    parser.add_argument(
        "--verifier_network",
        action="store",
        choices=VERIFIER_NETWORKS,
        default=DEFAULT_VERIFIER_NETWORK,
        help="Network of the verifier; the builder refuses `no-network`",
    )
    parser.add_argument(
        "--environment",
        action="store",
        choices=ENVIRONMENTS,
        default=DEFAULT_ENVIRONMENT,
        help=(
            "Agent environment: `pilot`; `followup`, the isolated"
            " environment of D70; or `exp2`, the same on the agent image"
            " 0.2.0; the last 2 only outside tasks/ (D71)"
        ),
    )
    parser.add_argument("--log_level", action="store", default="INFO")
    return parser


def _main(parser: argparse.ArgumentParser) -> int:
    args = parser.parse_args()
    logging.basicConfig(level=args.log_level, format="%(levelname)s %(message)s")
    tree_hash = build_tasks(
        args.output_dir,
        args.case_id,
        cases_dir=args.cases_dir,
        data_dir=args.data_dir,
        case_name=args.case_name,
        solution=args.solution,
        task_name=args.task_name,
        verifier_network=args.verifier_network,
        environment=args.environment,
    )
    print(
        f"built {len(tree_hash['tasks'])} task dirs in '{args.output_dir}',"
        f" tree_sha256 {tree_hash['tree_sha256']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(_main(_parse()))
