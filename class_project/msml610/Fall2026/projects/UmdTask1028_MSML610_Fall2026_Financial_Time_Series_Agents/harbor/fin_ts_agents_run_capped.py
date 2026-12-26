#!/usr/bin/env python
"""
Run one Harbor job with its jobs dir on a size-capped disk image of its own.

Harbor copies the artifacts of the agent container to the jobs dir on the host,
and stages a second copy there before the upload to the verifier. The `tmpfs`
volumes of the agent cap the allocated bytes and the entries of the artifacts,
but not the size of a sparse file, whose holes `docker cp` copies as data
(`D53`). This launcher bounds what a job can write on the host:
- Before the job, it checks the free space of the host disk and of the disk of
  the Docker VM, and fails closed if either is below its threshold
- It creates a sparse disk image of a fixed size with `hdiutil` (4 GiB by
  default), attaches it without showing it in the Finder, and runs the job with
  `harbor/fin_ts_agents_harbor.sh run ... --jobs-dir <IMAGE> --job-name <JOB>`
- It copies the job dir back to `--jobs_dir`, without following a link or
  copying a special file, then detaches the image, with `-force` if needed, and
  deletes it, also after a failure or an interrupt
- It writes `<JOBS_DIR>/<JOB>.capped.json` with the exit code of Harbor, the
  artifacts that Harbor marked `failed` in `artifacts/manifest.json`, whether
  `finished_at` of the job is null, and the size of the image; a job with any of
  them gets the label `infra_or_agent_review`, for the collector to decide with
  evidence (`D57`)

A full image makes Harbor fail the download of the artifact, then the trial, and
can make the `harbor` process exit before it writes `result.json`; the job is
then left with `finished_at` null, which the label catches.

It needs only the standard library, `hdiutil` of macOS, and the `docker` CLI, and
runs on the Mac host as a normal user.

Usage, from the project dir; the arguments after `--` go to `harbor run`:
> python3 harbor/fin_ts_agents_run_capped.py \
    --jobs_dir experiments/pilot_m2/jobs --job_name toy.r5.oracle -- \
    run -p harbor/pilot/toy_task/toy -a oracle -n 1

Exit code: the one of Harbor, 2 for invalid arguments, 3 for low free space, 4
for a failed copy back or cleanup, 130 after an interrupt.

Import as:

import fin_ts_agents_run_capped as fitarca
"""

import argparse
import dataclasses
import json
import logging
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional

_LOG = logging.getLogger(__name__)

_HARBOR_DIR = os.path.dirname(os.path.abspath(__file__))
_TEMPLATE_DOCKERFILE = os.path.join(
    _HARBOR_DIR, "task_template", "environment", "Dockerfile"
)

# Label of a job that needs a review before it counts: the collector decides
# whether the agent or the infrastructure caused it.
REVIEW_LABEL = "infra_or_agent_review"
# Size of the disk image, and the free space required besides it.
DEFAULT_IMAGE_MB = 4096
DEFAULT_MIN_HOST_FREE_MB = 20 * 1024
DEFAULT_MIN_VM_FREE_MB = 20 * 1024
# File system and file names of the disk image.
_IMAGE_FS = "HFS+"
_IMAGE_TYPE = "SPARSE"
_IMAGE_FILE = "jobs.sparseimage"
_VOLUME_NAME = "fts_jobs"
_MOUNT_DIR = "mnt"
# Manifest of the artifacts of a trial, written by Harbor.
_MANIFEST = os.path.join("artifacts", "manifest.json")
# Suffix of the record of a job, next to the job dir.
RECORD_SUFFIX = ".capped.json"
# A job name is a single path component.
_JOB_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
# Flags of `harbor run` that the launcher sets itself.
_RESERVED_FLAGS = ("--jobs-dir", "--job-name")
_RESERVED_SHORT_FLAG = "-o"
# Detach attempts, the first without `-force`, and the seconds between them.
_DETACH_ATTEMPTS = 3
_DETACH_WAIT_S = 2.0
# Seconds that Harbor gets to stop after an interrupt, before it is killed.
_STOP_TIMEOUT_S = 60.0
# Exit codes of the launcher itself.
_RC_ARGS = 2
_RC_LOW_SPACE = 3
_RC_CLEANUP = 4
_RC_INTERRUPTED = 130


@dataclasses.dataclass(frozen=True)
class Commands:
    """
    Executables that the launcher runs; tests replace them with fakes.
    """

    wrapper: str = os.path.join(_HARBOR_DIR, "fin_ts_agents_harbor.sh")
    hdiutil: str = "/usr/bin/hdiutil"
    docker: str = "docker"


_DEFAULT_COMMANDS = Commands()


# #############################################################################
# Checks
# #############################################################################


def _run(cmd: List[str]) -> subprocess.CompletedProcess:
    _LOG.debug("cmd=%s", cmd)
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return result


def check_job_name(job_name: str) -> None:
    """
    Check that a job name is a single path component, e.g., `toy.r5.oracle`.
    """
    if not _JOB_NAME_RE.fullmatch(job_name):
        raise ValueError(f"Invalid job name '{job_name}'")


def check_harbor_args(harbor_args: List[str]) -> None:
    """
    Check the arguments of Harbor: a `run` without the flags of the jobs dir and
    of the job name, which the launcher sets.
    """
    if not harbor_args or harbor_args[0] != "run":
        raise ValueError(f"Expected 'run ...', got {harbor_args}")
    for arg in harbor_args[1:]:
        is_reserved = any(
            arg == flag or arg.startswith(flag + "=") for flag in _RESERVED_FLAGS
        )
        # `-o <DIR>` or `-o<DIR>`.
        is_reserved |= arg.startswith(_RESERVED_SHORT_FLAG) and not (
            arg.startswith("--")
        )
        if is_reserved:
            raise ValueError(f"Refusing '{arg}': the launcher sets it")


def get_vm_image() -> str:
    """
    Return the base image of the tasks, e.g., `fin_ts_agents_bench:0.1.0`, which
    runs `df` in the Docker VM.
    """
    with open(_TEMPLATE_DOCKERFILE, encoding="utf-8") as file:
        images = [
            line.split()[1]
            for line in file.read().splitlines()
            if line.startswith("FROM ")
        ]
    if len(images) != 1:
        raise ValueError(f"Expected one FROM line, got {images}")
    return images[0]


def get_vm_free_bytes(commands: Commands, image: str) -> int:
    """
    Return the free bytes of the root file system of a container of `image`,
    i.e., of the disk of the Docker VM, without pulling the image.

    :raises RuntimeError: if `df` fails or prints no number
    """
    cmd = [
        commands.docker,
        "run",
        "--rm",
        "--pull",
        "never",
        "--network",
        "none",
        "--entrypoint",
        "df",
        image,
        "-Pk",
        "/",
    ]
    result = _run(cmd)
    try:
        if result.returncode != 0:
            raise ValueError(result.stderr.strip())
        # `Filesystem 1024-blocks Used Available Capacity Mounted on`.
        line = result.stdout.strip().splitlines()[-1]
        free_bytes = int(line.split()[3]) * 1024
    except (ValueError, IndexError) as exc:
        # Fail closed: an unknown free space is a low one.
        raise RuntimeError(
            f"Cannot read the free space of the Docker VM: {exc}"
        ) from exc
    return free_bytes


def check_free_space(
    paths: List[str],
    min_host_free_bytes: int,
    vm_free_bytes: int,
    min_vm_free_bytes: int,
) -> Dict[str, int]:
    """
    Check the free space of the host file systems of `paths` and of the VM.

    :param paths: dirs on the host, e.g., the work dir and the jobs dir
    :return: the free bytes of the host, the lowest of `paths`, and of the VM
    :raises RuntimeError: if a free space is below its threshold
    """
    host_free_bytes = min(shutil.disk_usage(path).free for path in paths)
    free = {"host": host_free_bytes, "docker_vm": vm_free_bytes}
    if host_free_bytes < min_host_free_bytes:
        raise RuntimeError(
            f"Host free {host_free_bytes} bytes < {min_host_free_bytes}"
        )
    if vm_free_bytes < min_vm_free_bytes:
        raise RuntimeError(
            f"Docker VM free {vm_free_bytes} bytes < {min_vm_free_bytes}"
        )
    return free


# #############################################################################
# Disk image
# #############################################################################


def create_image(commands: Commands, image_path: str, image_mb: int) -> None:
    """
    Create a sparse disk image of `image_mb` MiB at most.
    """
    cmd = [
        commands.hdiutil,
        "create",
        "-size",
        f"{image_mb}m",
        "-type",
        _IMAGE_TYPE,
        "-fs",
        _IMAGE_FS,
        "-volname",
        _VOLUME_NAME,
        image_path,
    ]
    result = _run(cmd)
    if result.returncode != 0 or not os.path.isfile(image_path):
        raise RuntimeError(f"hdiutil create failed: {result.stderr.strip()}")


def attach_image(commands: Commands, image_path: str, mount_dir: str) -> None:
    """
    Attach the image at `mount_dir`, hidden from the Finder.
    """
    cmd = [
        commands.hdiutil,
        "attach",
        "-nobrowse",
        "-noautoopen",
        "-mountpoint",
        mount_dir,
        image_path,
    ]
    result = _run(cmd)
    if result.returncode != 0:
        raise RuntimeError(f"hdiutil attach failed: {result.stderr.strip()}")


def detach_image(commands: Commands, mount_dir: str) -> List[str]:
    """
    Detach the image at `mount_dir`; retry with `-force`.

    :return: one line per attempt, e.g., `detach -force rc=0`
    :raises RuntimeError: if every attempt fails
    """
    attempts = []
    for idx in range(_DETACH_ATTEMPTS):
        flags = [] if idx == 0 else ["-force"]
        result = _run([commands.hdiutil, "detach", *flags, mount_dir])
        attempts.append(" ".join(["detach", *flags, f"rc={result.returncode}"]))
        if result.returncode == 0:
            return attempts
        time.sleep(_DETACH_WAIT_S)
    raise RuntimeError(f"Cannot detach the image: {attempts}")


def get_allocated_bytes(path: str) -> int:
    """
    Return the bytes that a file takes on its disk.
    """
    allocated_bytes = os.stat(path).st_blocks * 512
    return allocated_bytes


# #############################################################################
# Job
# #############################################################################


def run_harbor(
    commands: Commands, harbor_args: List[str], jobs_dir: str, job_name: str
) -> int:
    """
    Run the job through the wrapper; stop Harbor if the launcher is interrupted.

    :return: the exit code of Harbor
    """
    cmd = [
        commands.wrapper,
        *harbor_args,
        "--jobs-dir",
        jobs_dir,
        "--job-name",
        job_name,
    ]
    _LOG.info("cmd=%s", cmd)
    proc = subprocess.Popen(cmd)
    try:
        rc = proc.wait()
    except KeyboardInterrupt:
        # Harbor stops its trials on `SIGINT`, as after Ctrl-C.
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=_STOP_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        raise
    return rc


def _read_json(path: str) -> Optional[Any]:
    """
    Read a regular JSON file, never through a link; None if it is not one.
    """
    if os.path.islink(path) or not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as file:
            data = json.load(file)
    except (OSError, ValueError):
        return None
    return data


def inspect_job(job_dir: str) -> Dict[str, Any]:
    """
    Return the trials of a job, whether its `finished_at` is null, the artifacts
    that Harbor marked `failed`, as `<TRIAL>:<SOURCE>`, and the files missing in
    a trial dir.

    A full image can stop Harbor before it writes `result.json` or
    `artifacts/manifest.json` of a trial, so a missing file counts too.
    """
    result = _read_json(os.path.join(job_dir, "result.json"))
    is_finished_at_null = not (
        isinstance(result, dict) and result.get("finished_at")
    )
    trials = []
    failed_artifacts = []
    missing_files = []
    if os.path.isdir(job_dir) and not os.path.islink(job_dir):
        for entry in sorted(os.scandir(job_dir), key=lambda e: e.name):
            if not entry.is_dir(follow_symlinks=False):
                continue
            trials.append(entry.name)
            for rel_path in ("result.json", _MANIFEST):
                if _read_json(os.path.join(entry.path, rel_path)) is None:
                    missing_files.append(f"{entry.name}/{rel_path}")
            manifest = _read_json(os.path.join(entry.path, _MANIFEST))
            for item in manifest if isinstance(manifest, list) else []:
                if isinstance(item, dict) and item.get("status") != "ok":
                    failed_artifacts.append(f"{entry.name}:{item.get('source')}")
    info = {
        "trials": trials,
        "is_finished_at_null": is_finished_at_null,
        "failed_artifacts": failed_artifacts,
        "missing_files": missing_files,
    }
    return info


def copy_job(src_dir: str, dst_dir: str) -> List[str]:
    """
    Copy a job dir without following a link or copying a special file.

    :return: the skipped special files, relative to `src_dir`
    """
    skipped = []

    def _ignore(dir_path: str, names: List[str]) -> List[str]:
        ignored = []
        for name in names:
            mode = os.lstat(os.path.join(dir_path, name)).st_mode
            if not (
                stat.S_ISDIR(mode) or stat.S_ISREG(mode) or stat.S_ISLNK(mode)
            ):
                ignored.append(name)
                skipped.append(
                    os.path.relpath(os.path.join(dir_path, name), src_dir)
                )
        return ignored

    shutil.copytree(src_dir, dst_dir, symlinks=True, ignore=_ignore)
    return skipped


def get_label_reasons(record: Dict[str, Any]) -> List[str]:
    """
    Return why a job needs a review: a non-zero exit of Harbor, an interrupt, a
    failed artifact, `finished_at` null, no trial, a missing file of a trial, or
    a failed copy back.
    """
    reasons = []
    # None after an interrupt.
    if record["harbor_rc"] not in (0, None):
        reasons.append(f"harbor_rc={record['harbor_rc']}")
    if record["is_interrupted"]:
        reasons.append("interrupted")
    reasons += [f"failed artifact {a}" for a in record["failed_artifacts"]]
    if record["is_finished_at_null"]:
        reasons.append("finished_at is null")
    if not record["trials"]:
        reasons.append("no trial dir")
    reasons += [f"missing {path}" for path in record["missing_files"]]
    if not record["is_copied_back"]:
        reasons.append("job dir not copied back")
    return reasons


def run_capped(
    job_name: str,
    jobs_dir: str,
    harbor_args: List[str],
    *,
    image_mb: int = DEFAULT_IMAGE_MB,
    min_host_free_mb: int = DEFAULT_MIN_HOST_FREE_MB,
    min_vm_free_mb: int = DEFAULT_MIN_VM_FREE_MB,
    work_dir: Optional[str] = None,
    commands: Commands = _DEFAULT_COMMANDS,
) -> Dict[str, Any]:
    """
    Run one Harbor job on its own disk image and write its record.

    The host needs `min_host_free_mb` free besides twice the image: the image
    file and the copy back.

    :param job_name: name of the job, a single path component
    :param jobs_dir: dir that receives the job dir and its record
    :param harbor_args: arguments of `harbor`, from `run`
    :param image_mb: size of the disk image in MiB
    :param work_dir: dir of the temp dir of the image; None for the default
    :return: the record, also in `<JOBS_DIR>/<JOB>.capped.json`
    :raises ValueError: if an argument is invalid
    :raises RuntimeError: if the free space is low; nothing was created then
    """
    check_job_name(job_name)
    check_harbor_args(harbor_args)
    if image_mb <= 0:
        raise ValueError(f"Invalid image size {image_mb} MiB")
    job_dir = os.path.join(jobs_dir, job_name)
    record_path = job_dir + RECORD_SUFFIX
    for path in (job_dir, record_path):
        if os.path.lexists(path):
            raise ValueError(f"'{path}' exists")
    os.makedirs(jobs_dir, exist_ok=True)
    temp_parent = work_dir or tempfile.gettempdir()
    image_bytes = image_mb * 1024**2
    vm_free_bytes = get_vm_free_bytes(commands, get_vm_image())
    free_bytes = check_free_space(
        [temp_parent, jobs_dir],
        min_host_free_mb * 1024**2 + 2 * image_bytes,
        vm_free_bytes,
        min_vm_free_mb * 1024**2,
    )
    record: Dict[str, Any] = {
        "job_name": job_name,
        "harbor_args": harbor_args,
        "harbor_rc": None,
        "is_interrupted": False,
        "image": {
            "type": _IMAGE_TYPE,
            "fs": _IMAGE_FS,
            "size_bytes": image_bytes,
            "file_allocated_bytes_after_job": None,
            "volume_used_bytes_after_job": None,
        },
        "free_bytes_before": free_bytes,
        "trials": [],
        "is_finished_at_null": True,
        "failed_artifacts": [],
        "missing_files": [],
        "is_copied_back": False,
        "skipped_special_files": [],
        "errors": [],
        "detach_attempts": [],
        "is_image_deleted": False,
    }
    temp_dir = tempfile.mkdtemp(prefix="fts_capped_", dir=temp_parent)
    image_path = os.path.join(temp_dir, _IMAGE_FILE)
    mount_dir = os.path.join(temp_dir, _MOUNT_DIR)
    os.mkdir(mount_dir)
    is_attached = False
    try:
        create_image(commands, image_path, image_mb)
        attach_image(commands, image_path, mount_dir)
        is_attached = True
        try:
            record["harbor_rc"] = run_harbor(
                commands, harbor_args, mount_dir, job_name
            )
        except KeyboardInterrupt:
            record["is_interrupted"] = True
        # The job dir on the image, bounded by its size.
        image_job_dir = os.path.join(mount_dir, job_name)
        record.update(inspect_job(image_job_dir))
        record["image"]["file_allocated_bytes_after_job"] = get_allocated_bytes(
            image_path
        )
        stats = os.statvfs(mount_dir)
        record["image"]["volume_used_bytes_after_job"] = (
            stats.f_blocks - stats.f_bfree
        ) * stats.f_frsize
        if os.path.isdir(image_job_dir):
            try:
                record["skipped_special_files"] = copy_job(
                    image_job_dir, job_dir
                )
                record["is_copied_back"] = True
            except (OSError, shutil.Error) as exc:
                record["errors"].append(f"copy back: {exc}")
    except KeyboardInterrupt:
        record["is_interrupted"] = True
    except (OSError, RuntimeError) as exc:
        record["errors"].append(str(exc))
    finally:
        if is_attached:
            try:
                record["detach_attempts"] = detach_image(commands, mount_dir)
                is_attached = False
            except RuntimeError as exc:
                record["errors"].append(str(exc))
        if not is_attached:
            # The mount point is empty once the image is detached.
            for path in (image_path, mount_dir, temp_dir):
                try:
                    if os.path.isdir(path):
                        os.rmdir(path)
                    elif os.path.lexists(path):
                        os.remove(path)
                except OSError as exc:
                    record["errors"].append(f"cleanup: {exc}")
            record["is_image_deleted"] = not os.path.lexists(image_path)
        if record["harbor_rc"] is None and not record["is_interrupted"]:
            record["harbor_rc"] = -1
        reasons = get_label_reasons(record)
        record["label"] = REVIEW_LABEL if reasons else None
        record["label_reasons"] = reasons
        with open(record_path, "w", encoding="utf-8") as file:
            json.dump(record, file, indent=2, sort_keys=True)
            file.write("\n")
        _LOG.info("Wrote '%s': label=%s", record_path, record["label"])
    return record


# #############################################################################
# Command line
# #############################################################################


def _raise_interrupt(signum: int, frame: Any) -> None:
    raise KeyboardInterrupt(f"signal {signum}")


def _parse() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--jobs_dir", required=True, help="Dir that receives the job dir"
    )
    parser.add_argument("--job_name", required=True, help="Name of the job")
    parser.add_argument(
        "--image_mb",
        type=int,
        default=DEFAULT_IMAGE_MB,
        help="Size of the disk image in MiB",
    )
    parser.add_argument(
        "--min_host_free_mb",
        type=int,
        default=DEFAULT_MIN_HOST_FREE_MB,
        help="Free MiB of the host required besides twice the image",
    )
    parser.add_argument(
        "--min_vm_free_mb",
        type=int,
        default=DEFAULT_MIN_VM_FREE_MB,
        help="Free MiB of the Docker VM required",
    )
    parser.add_argument(
        "--work_dir",
        default=None,
        help="Dir of the temp dir of the image; default: the system temp dir",
    )
    parser.add_argument(
        "harbor_args",
        nargs=argparse.REMAINDER,
        help="After `--`: the arguments of Harbor, from `run`",
    )
    parser.add_argument("--log_level", action="store", default="INFO")
    return parser


def _main(
    parser: argparse.ArgumentParser, commands: Commands = _DEFAULT_COMMANDS
) -> int:
    args = parser.parse_args()
    logging.basicConfig(level=args.log_level, format="%(levelname)s %(message)s")
    harbor_args = list(args.harbor_args)
    if harbor_args[:1] == ["--"]:
        harbor_args = harbor_args[1:]
    for signum in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(signum, _raise_interrupt)
    try:
        record = run_capped(
            args.job_name,
            args.jobs_dir,
            harbor_args,
            image_mb=args.image_mb,
            min_host_free_mb=args.min_host_free_mb,
            min_vm_free_mb=args.min_vm_free_mb,
            work_dir=args.work_dir,
            commands=commands,
        )
    except ValueError as exc:
        _LOG.error("%s", exc)
        return _RC_ARGS
    except RuntimeError as exc:
        _LOG.error("Not started: %s", exc)
        return _RC_LOW_SPACE
    print(
        f"job={record['job_name']} harbor_rc={record['harbor_rc']}"
        f" label={record['label']} reasons={record['label_reasons']}"
    )
    if record["is_interrupted"]:
        rc = _RC_INTERRUPTED
    elif record["errors"] or not record["is_image_deleted"]:
        rc = _RC_CLEANUP
    else:
        rc = record["harbor_rc"]
    return rc


if __name__ == "__main__":
    sys.exit(_main(_parse()))
