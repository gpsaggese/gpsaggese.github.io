#!/usr/bin/env python

"""
Snapshot, record and freeze Tukey runs so every result has immutable provenance.

Every job runs from `runs/<run_id>/src/`, a `git archive` copy of the project
directory at a committed SHA, so edits to the working tree during a run cannot
leak into it. `provenance.json` records what produced the run and
`SHA256SUMS` fixes its outputs; its files are made read-only at the end.

Confirmatory runs (the single evaluation on a sealed test set) additionally
require a clean tree and Docker image that match a freeze record: HEAD may
differ from the frozen commit only by the committed freeze record itself.

Code imported from outside the project dir (the prototype and the `helpers`
package) is read from the mounted repository, not the snapshot. `prepare`
records whether it equals the committed code (and confirmatory runs refuse to
start otherwise), and `finalize` records whether it changed during the run.
Runs made before this record existed hold only the helpers commit that the
superproject points to.

The script runs on the host (stdlib + helpers only) and is called by
`run_job.sh`. With `--dry_run`, `prepare`, `finalize` and `freeze` log what
they would write and write nothing but the script's own log file
(`tukey_runs.py.log`); the other actions only read.

# Usage Example

- Snapshot the current commit for a new run:
> tukey_runs.py prepare --run_id m3_seed0

- Close a run after its command finished with exit code 0:
> tukey_runs.py finalize --run_id m3_seed0 --exit_code 0

- Re-check the hashes of a finished run:
> tukey_runs.py verify --run_id m3_seed0

- Freeze the current commit for confirmatory testing, then commit the record:
> tukey_runs.py freeze --freeze_name m3 --files configs/m3_confirmatory.json

- List every run that was allowed to load sealed sets:
> tukey_runs.py audit

- Log the run directory `prepare` would create, without creating it:
> tukey_runs.py prepare --run_id m3_seed0 --dry_run
"""

import argparse
import datetime
import hashlib
import json
import logging
import os
import re
import stat
import subprocess
from typing import Any, Dict, List

import helpers.hdbg as hdbg
import helpers.hparser as hparser

_LOG = logging.getLogger(__name__)

# Docker image every job runs in, unless `docker_name.sh` names another one
# (`run_job.sh` runs the image that file names).
_IMAGE_NAME = "gpsaggese/umd_project_tukey"
# Files outside the project dir that its modules import from the live
# repository (relative to the repo root; `research` is a namespace package).
# The `helpers` package comes from the `helpers_root` submodule checkout.
_EXTERNAL_IMPORTS = (
    "research/agentic_data_science/RL_for_auto_EDA_prototype.py",
)


# #############################################################################
# Helpers
# #############################################################################


def _run(cmd: List[str], *, cwd: str) -> str:
    """
    Run a command and return its stripped standard output.

    :param cmd: command and arguments
    :param cwd: working directory
    :return: standard output
    """
    # An argument list, not `hsystem` (a shell string): paths are data.
    output = subprocess.run(
        cmd, cwd=cwd, check=True, capture_output=True, text=True
    ).stdout
    return output.strip()


def _sha256_file(path: str) -> str:
    """
    Compute the SHA256 digest of a file.

    :param path: file to hash
    :return: hex digest
    """
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _list_files(root: str) -> List[str]:
    """
    List every file under a directory, as sorted paths relative to it.

    :param root: directory to walk
    :return: sorted relative file paths
    """
    paths = []
    for dir_path, _, file_names in os.walk(root):
        for file_name in file_names:
            full_path = os.path.join(dir_path, file_name)
            paths.append(os.path.relpath(full_path, root))
    return sorted(paths)


def _hash_tree(root: str) -> str:
    """
    Hash a directory's content (file paths and bytes) into one digest.

    :param root: directory to hash
    :return: hex digest that changes if any file or name changes
    """
    digest = hashlib.sha256()
    for rel_path in _list_files(root):
        digest.update(rel_path.encode())
        digest.update(_sha256_file(os.path.join(root, rel_path)).encode())
    return digest.hexdigest()


def image_name(project_dir: str) -> str:
    """
    Return the image `run_job.sh` runs, as `docker_name.sh` names it.

    :param project_dir: project directory
    :return: `REPO_NAME/IMAGE_NAME` from `docker_name.sh`, else the default
    """
    names = {}
    path = os.path.join(project_dir, "docker_name.sh")
    if os.path.exists(path):
        with open(path) as fh:
            for line in fh:
                key, _, value = line.strip().partition("=")
                if key in ("REPO_NAME", "IMAGE_NAME") and value:
                    names[key] = value
    name = _IMAGE_NAME
    if len(names) == 2:
        name = f"{names['REPO_NAME']}/{names['IMAGE_NAME']}"
    return name


def _get_image_id(project_dir: str) -> str:
    """
    Get the ID of the image the project's jobs run in.

    :param project_dir: project directory
    :return: image ID (e.g., "sha256:3a4c...")
    """
    image_id = _run(
        [
            "docker",
            "image",
            "inspect",
            "--format",
            "{{.Id}}",
            image_name(project_dir),
        ],
        cwd=".",
    )
    return image_id


def _get_git_state(project_dir: str) -> Dict[str, Any]:
    """
    Describe the commit and cleanliness of the project directory.

    :param project_dir: project directory inside the git repo
    :return: commit SHA, helpers submodule SHA and dirty flag
    """
    commit = _run(["git", "rev-parse", "HEAD"], cwd=project_dir)
    helpers_sha = _run(
        ["git", "rev-parse", "HEAD:helpers_root"], cwd=project_dir
    )
    # A non-empty porcelain status under the project dir means uncommitted work.
    status = _run(["git", "status", "--porcelain", "--", "."], cwd=project_dir)
    git_state = {
        "commit": commit,
        "helpers_root_commit": helpers_sha,
        "dirty": bool(status),
    }
    return git_state


def _get_dependency_state(project_dir: str) -> Dict[str, Any]:
    """
    Describe the repository code a job imports from outside its snapshot.

    Jobs run from a `git archive` snapshot of the project dir, but import the
    prototype and the `helpers` package from the mounted repository. This records
    whether those files equal the committed ones: each external file's
    committed blob against the working copy, and the `helpers_root` checkout
    against the commit the superproject records.

    :param project_dir: project directory inside the git repo
    :return: per external file its committed blob and whether the working copy
        matches it; the helpers checkout commit, whether it matches the
        recorded one and whether it has local changes; and `verified` (all
        clean and matching)
    """
    repo_root = _run(["git", "rev-parse", "--show-toplevel"], cwd=project_dir)
    files = {}
    for rel_path in _EXTERNAL_IMPORTS:
        blob = _run(["git", "rev-parse", f"HEAD:{rel_path}"], cwd=repo_root)
        working = _run(["git", "hash-object", rel_path], cwd=repo_root)
        files[rel_path] = {"blob": blob, "clean": working == blob}
    helpers_dir = os.path.join(repo_root, "helpers_root")
    recorded = _run(["git", "rev-parse", "HEAD:helpers_root"], cwd=repo_root)
    checkout = _run(["git", "rev-parse", "HEAD"], cwd=helpers_dir)
    helpers_status = _run(["git", "status", "--porcelain"], cwd=helpers_dir)
    helpers = {
        "commit": checkout,
        "matches_recorded": checkout == recorded,
        "dirty": bool(helpers_status),
    }
    state = {
        "external_files": files,
        "helpers_root_checkout": helpers,
        "verified": all(f["clean"] for f in files.values())
        and helpers["matches_recorded"]
        and not helpers["dirty"],
    }
    return state


def _changed_files(project_dir: str, commit: str) -> List[str]:
    """
    List the project files that differ between a commit and HEAD.

    :param project_dir: project directory inside the git repo
    :param commit: commit to compare with HEAD
    :return: sorted paths relative to the project directory
    """
    output = _run(
        ["git", "diff", "--name-only", "--relative", commit, "HEAD", "--", "."],
        cwd=project_dir,
    )
    return sorted(output.splitlines())


def _now_utc() -> str:
    """
    Return the current UTC time in ISO format.

    :return: timestamp (e.g., "2026-10-13T05:46:15+00:00")
    """
    now = datetime.datetime.now(datetime.timezone.utc).isoformat(
        timespec="seconds"
    )
    return now


def _write_json(path: str, obj: Dict[str, Any]) -> None:
    """
    Write a JSON object with sorted keys.

    :param path: destination file
    :param obj: JSON-serializable dictionary
    """
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True)
        fh.write("\n")


def _check_run_id(run_id: str) -> None:
    """
    Refuse a run id that is not a plain folder name under `runs/`.

    :param run_id: run name (e.g., "m3_main_s0")
    """
    # No `/` and no leading `.`, so `runs/<run_id>` stays inside `runs/`.
    hdbg.dassert(
        re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id) is not None,
        "Run id '%s' must start with a letter or digit and hold only "
        "letters, digits, '_', '.' and '-'",
        run_id,
    )
    hdbg.dassert_not_in("..", run_id, "Run id '%s' holds '..'", run_id)


# #############################################################################
# Freeze records
# #############################################################################


def _freeze_path(project_dir: str, freeze_name: str) -> str:
    """
    Return the path of a freeze record.

    :param project_dir: project directory
    :param freeze_name: freeze name (e.g., "m3")
    :return: path of `results/<freeze_name>/FREEZE.json`
    """
    path = os.path.join(project_dir, "results", freeze_name, "FREEZE.json")
    return path


def _freeze(project_dir: str, freeze_name: str, files: List[str]) -> None:
    """
    Record the commit, image and file hashes that a confirmatory run must match.

    :param project_dir: project directory
    :param freeze_name: freeze name (e.g., "m3")
    :param files: files to pin (configs, checkpoints, sealed-set manifests),
        relative to the project directory
    """
    git_state = _get_git_state(project_dir)
    hdbg.dassert(
        not git_state["dirty"],
        "Commit all changes before freezing '%s'",
        freeze_name,
    )
    # Freezes from the noise-level study on also pin the imported prototype
    # and helpers, which confirmatory runs compare against.
    dependencies = _get_dependency_state(project_dir)
    hdbg.dassert(
        dependencies["verified"],
        "Imported repository code differs from the commit: %s",
        dependencies,
    )
    for rel_path in files:
        hdbg.dassert(
            os.path.isfile(os.path.join(project_dir, rel_path)),
            "Protected file '%s' does not exist",
            rel_path,
        )
    record = {
        "freeze_name": freeze_name,
        "created_utc": _now_utc(),
        "commit": git_state["commit"],
        "helpers_root_commit": git_state["helpers_root_commit"],
        "image_id": _get_image_id(project_dir),
        "dependencies": dependencies,
        "files": {
            rel_path: _sha256_file(os.path.join(project_dir, rel_path))
            for rel_path in sorted(files)
        },
    }
    path = _freeze_path(project_dir, freeze_name)
    hdbg.dassert(
        not os.path.exists(path), "Freeze record '%s' already exists", path
    )
    os.makedirs(os.path.dirname(path), exist_ok=True)
    _write_json(path, record)
    _LOG.info("Wrote freeze record '%s' at commit '%s'", path, record["commit"])


def _check_confirmatory(project_dir: str, freeze_name: str) -> None:
    """
    Check the current state against a freeze record.

    Compared: a clean project tree; no file changed since the frozen commit
    except the record itself; the Docker image id; the hash of every file the
    record lists; and, for a record with a `dependencies` entry, the imported
    prototype files and the helpers checkout. A record written before that
    entry existed (the Milestone 3 record) holds a helpers commit, which is
    not compared.

    :param project_dir: project directory
    :param freeze_name: freeze name to check against
    """
    path = _freeze_path(project_dir, freeze_name)
    hdbg.dassert_file_exists(path, "A confirmatory run needs a freeze record")
    with open(path) as fh:
        record = json.load(fh)
    git_state = _get_git_state(project_dir)
    hdbg.dassert(not git_state["dirty"], "Confirmatory runs need a clean tree")
    # Committing the record moves HEAD past the frozen commit, so the record
    # is the only change allowed between the two.
    changed = _changed_files(project_dir, record["commit"])
    hdbg.dassert_is_subset(
        changed,
        [os.path.relpath(path, project_dir)],
        "Files changed since the freeze at '%s'",
        record["commit"],
    )
    hdbg.dassert_eq(
        _get_image_id(project_dir),
        record["image_id"],
        "The Docker image differs from the frozen one",
    )
    if "dependencies" in record:
        # The imported prototype and helpers must be the ones frozen, not
        # merely clean against the current commit.
        current = _get_dependency_state(project_dir)
        hdbg.dassert(current["verified"], "Imported code changed: %s", current)
        frozen = record["dependencies"]
        hdbg.dassert_eq(
            {k: v["blob"] for k, v in current["external_files"].items()},
            {k: v["blob"] for k, v in frozen["external_files"].items()},
            "Imported prototype files differ from the freeze",
        )
        hdbg.dassert_eq(
            current["helpers_root_checkout"]["commit"],
            frozen["helpers_root_checkout"]["commit"],
            "The helpers checkout differs from the freeze",
        )
    for rel_path, digest in record["files"].items():
        full_path = os.path.join(project_dir, rel_path)
        hdbg.dassert(
            os.path.isfile(full_path),
            "Protected file '%s' is missing",
            rel_path,
        )
        actual = _sha256_file(full_path)
        hdbg.dassert_eq(
            actual, digest, "File '%s' changed since freeze", rel_path
        )


# #############################################################################
# Run lifecycle
# #############################################################################


def _prepare(
    project_dir: str,
    run_id: str,
    confirmatory: str,
    command: str,
) -> None:
    """
    Create `runs/<run_id>/` with a source snapshot and the initial provenance.

    :param project_dir: project directory
    :param run_id: unique run name
    :param confirmatory: freeze name the run must match; "" for exploratory runs
    :param command: the command the job runs inside the snapshot
    """
    run_dir = os.path.join(project_dir, "runs", run_id)
    hdbg.dassert(not os.path.exists(run_dir), "Run dir '%s' exists", run_dir)
    if confirmatory:
        _check_confirmatory(project_dir, confirmatory)
    git_state = _get_git_state(project_dir)
    dependencies = _get_dependency_state(project_dir)
    if confirmatory:
        hdbg.dassert(
            dependencies["verified"],
            "Imported repository code differs from the commit: %s",
            dependencies,
        )
    elif not dependencies["verified"]:
        _LOG.warning(
            "Run '%s' imports changed repository code: %s", run_id, dependencies
        )
    # Export the committed project directory (not the working tree). The
    # `<commit>:<dir>` tree-ish archives that subtree with paths relative to
    # it. `git archive` must run from the repo root: from a subdirectory it
    # also limits the output to that subdirectory, which yields an empty tar.
    rel_dir = _run(["git", "rev-parse", "--show-prefix"], cwd=project_dir)
    repo_root = _run(["git", "rev-parse", "--show-toplevel"], cwd=project_dir)
    tree_ish = f"{git_state['commit']}:{rel_dir.rstrip('/')}"
    # Argument lists, not `hsystem` (a shell string): the tar bytes go through
    # stdin and stdout, and paths are data.
    archive = subprocess.run(
        ["git", "archive", "--format=tar", tree_ish],
        cwd=repo_root,
        check=True,
        capture_output=True,
    ).stdout
    # An empty tar is 10240 bytes of zeros: refuse to start from no source.
    hdbg.dassert_lt(
        10240, len(archive), "Empty source archive for '%s'", tree_ish
    )
    # Create the run dir only once the archive exists, so a failure leaves
    # nothing behind.
    src_dir = os.path.join(run_dir, "src")
    os.makedirs(src_dir)
    subprocess.run(["tar", "-x", "-C", src_dir], input=archive, check=True)
    provenance = {
        "run_id": run_id,
        "command": command,
        "created_utc": _now_utc(),
        "confirmatory": confirmatory,
        "commit": git_state["commit"],
        "helpers_root_commit": git_state["helpers_root_commit"],
        "dirty_working_tree": git_state["dirty"],
        "source_sha256": _hash_tree(src_dir),
        # Checked at launch; `finalize` checks again at the end.
        "dependencies": dependencies,
        "image_id": _get_image_id(project_dir),
        "host_cpu_count": os.cpu_count(),
    }
    _write_json(os.path.join(run_dir, "provenance.json"), provenance)
    _LOG.info("Prepared run '%s' from commit '%s'", run_id, provenance["commit"])


def _finalize(project_dir: str, run_id: str, exit_code: int) -> None:
    """
    Record the end of a run, hash its outputs and make its files read-only.

    Directories stay writable: the template's `docker_build.sh` copies the
    whole project dir (`cp -Lr`) and must be able to delete the copy, which
    read-only directories prevent. `verify` detects added or removed files.

    :param project_dir: project directory
    :param run_id: run name
    :param exit_code: exit code of the job's command
    """
    run_dir = os.path.join(project_dir, "runs", run_id)
    path = os.path.join(run_dir, "provenance.json")
    with open(path) as fh:
        provenance = json.load(fh)
    provenance["finished_utc"] = _now_utc()
    provenance["exit_code"] = exit_code
    if "dependencies" in provenance:
        at_finish = _get_dependency_state(project_dir)
        provenance["dependencies_unchanged"] = (
            at_finish == provenance["dependencies"]
        )
    _write_json(path, provenance)
    # Hash every file so later tampering or truncation is detectable.
    lines = [
        f"{_sha256_file(os.path.join(run_dir, rel_path))}  {rel_path}"
        for rel_path in _list_files(run_dir)
        if rel_path != "SHA256SUMS"
    ]
    with open(os.path.join(run_dir, "SHA256SUMS"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    # Remove write permission from every file in the run.
    for dir_path, _, file_names in os.walk(run_dir):
        for name in file_names:
            target = os.path.join(dir_path, name)
            mode = os.stat(target).st_mode
            os.chmod(
                target, mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)
            )
    _LOG.info("Finalized run '%s' with exit code %s", run_id, exit_code)


def _verify(project_dir: str, run_id: str) -> None:
    """
    Check every file of a finished run against its `SHA256SUMS`.

    The run must hold exactly the listed files (macOS `.DS_Store` aside).

    :param project_dir: project directory
    :param run_id: run name
    """
    run_dir = os.path.join(project_dir, "runs", run_id)
    with open(os.path.join(run_dir, "SHA256SUMS")) as fh:
        lines = [line for line in fh.read().splitlines() if line]
    listed = sorted(line.split("  ", 1)[1] for line in lines)
    present = [
        rel_path
        for rel_path in _list_files(run_dir)
        if rel_path != "SHA256SUMS" and os.path.basename(rel_path) != ".DS_Store"
    ]
    hdbg.dassert_eq(
        present, listed, "Files added to or removed from run '%s'", run_id
    )
    for line in lines:
        digest, rel_path = line.split("  ", 1)
        actual = _sha256_file(os.path.join(run_dir, rel_path))
        hdbg.dassert_eq(actual, digest, "File '%s' changed", rel_path)
    _LOG.info("Run '%s' verified: %s files unchanged", run_id, len(lines))


def _audit(project_dir: str) -> List[Dict[str, Any]]:
    """
    List the confirmatory runs, the only runs allowed to load sealed sets.

    :param project_dir: project directory
    :return: run id, freeze name, commit, creation time, exit code and command
        of each confirmatory run
    """
    runs_dir = os.path.join(project_dir, "runs")
    rows = []
    run_ids = sorted(os.listdir(runs_dir)) if os.path.isdir(runs_dir) else []
    for run_id in run_ids:
        path = os.path.join(runs_dir, run_id, "provenance.json")
        if not os.path.exists(path):
            continue
        with open(path) as fh:
            provenance = json.load(fh)
        if provenance.get("confirmatory"):
            rows.append(
                {
                    key: provenance.get(key)
                    for key in (
                        "run_id",
                        "confirmatory",
                        "commit",
                        "created_utc",
                        "exit_code",
                        "command",
                    )
                }
            )
    return rows


# #############################################################################


def _parse() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=hparser.CustomHelpFormatter,
    )
    parser.add_argument(
        "action",
        choices=[
            "prepare",
            "finalize",
            "verify",
            "freeze",
            "check_confirmatory",
            "audit",
        ],
        help="Step of the run lifecycle to execute",
    )
    parser.add_argument("--run_id", action="store", default="", help="Run name")
    parser.add_argument(
        "--exit_code", action="store", type=int, default=0, help="Job exit code"
    )
    parser.add_argument(
        "--confirmatory",
        action="store",
        default="",
        help="Freeze name a confirmatory run must match",
    )
    parser.add_argument(
        "--freeze_name", action="store", default="", help="Freeze record name"
    )
    parser.add_argument(
        "--command",
        action="store",
        default="",
        help="Command the job runs (recorded in the provenance)",
    )
    parser.add_argument(
        "--files", action="store", nargs="*", default=[], help="Files to freeze"
    )
    parser.add_argument(
        "--project_dir",
        action="store",
        default=".",
        help="Project directory (run from it by default)",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Log what `prepare`, `finalize` or `freeze` would write, without "
        "writing it",
    )
    hparser.add_verbosity_arg(parser)
    return parser


def _main(parser: argparse.ArgumentParser) -> None:
    args = parser.parse_args()
    hdbg.init_logger(verbosity=args.log_level, use_exec_path=True)
    project_dir = os.path.abspath(args.project_dir)
    if args.action in ("prepare", "finalize", "verify"):
        hdbg.dassert_ne(args.run_id, "", "--run_id is required")
        _check_run_id(args.run_id)
    run_dir = os.path.join(project_dir, "runs", args.run_id)
    if args.action == "prepare":
        if args.dry_run:
            _LOG.warning(
                "[DRY_RUN] Would create '%s' with a source snapshot and its "
                "provenance",
                run_dir,
            )
        else:
            _prepare(
                project_dir,
                args.run_id,
                args.confirmatory,
                args.command,
            )
    elif args.action == "finalize":
        if args.dry_run:
            _LOG.warning(
                "[DRY_RUN] Would record exit code %s in '%s', hash its files "
                "and make them read-only",
                args.exit_code,
                run_dir,
            )
        else:
            _finalize(project_dir, args.run_id, args.exit_code)
    elif args.action == "verify":
        _verify(project_dir, args.run_id)
    elif args.action == "freeze":
        hdbg.dassert_ne(args.freeze_name, "", "--freeze_name is required")
        if args.dry_run:
            _LOG.warning(
                "[DRY_RUN] Would write '%s' with the hashes of %s files",
                _freeze_path(project_dir, args.freeze_name),
                len(args.files),
            )
        else:
            _freeze(project_dir, args.freeze_name, args.files)
    elif args.action == "audit":
        print(json.dumps(_audit(project_dir), indent=2))
    else:
        hdbg.dassert_ne(args.freeze_name, "", "--freeze_name is required")
        _check_confirmatory(project_dir, args.freeze_name)


if __name__ == "__main__":
    _main(_parse())
