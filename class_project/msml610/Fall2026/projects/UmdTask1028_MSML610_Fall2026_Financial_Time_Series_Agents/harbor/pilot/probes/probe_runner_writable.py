"""
Print every place where the current user can write in a kept verifier
container, and whether a bounded `tmpfs` holds it (`D53`).

`harbor/pilot/collect_evidence.sh` runs the file as `runner` with `python -I -`
in the verifier container of a finished Oracle job, from stdin. The script
walks the whole tree from `/` without following a link, skips `/proc`
and `/sys`, and lists:
- Each dir where the user can create a file, which it then tries: a file
  created on a mount that is not a bounded `tmpfs` is a finding
- Each file of another user that the user can write: a write there would grow
  a file outside the bounded mounts, so it is a finding too; it is not written
- The `tmpfs` mounts with their caps

It needs only the standard library.

Usage, from the host:
> docker exec -i -u runner <CONTAINER> python -I - < probe_runner_writable.py

Import as:

import probe_runner_writable as prruwr
"""

import os
import stat
from typing import Dict, List, Tuple

# Kernel trees: not storage.
_SKIPPED_DIRS = ("/proc", "/sys")
# Name of the file that the probe creates and removes in a writable dir.
_PROBE_FILE = ".fts_probe_runner_writable"


def _read_mounts() -> List[Tuple[str, str, str]]:
    """
    Return the mount point, the type, and the options of each mount.
    """
    mounts = []
    with open("/proc/self/mounts", encoding="utf-8") as file:
        for line in file:
            fields = line.split()
            mounts.append((fields[1], fields[2], fields[3]))
    return mounts


def _is_bounded(fstype: str, options: str) -> bool:
    """
    Return whether a mount is a `tmpfs` with a size cap and an inode cap.
    """
    parts = options.split(",")
    has_size = any(p.startswith("size=") and p != "size=0" for p in parts)
    has_inodes = any(
        p.startswith("nr_inodes=") and p != "nr_inodes=0" for p in parts
    )
    return fstype == "tmpfs" and has_size and has_inodes


def _get_mount(path: str, mounts: List[Tuple[str, str, str]]) -> Tuple[str, str]:
    """
    Return the mount point and the type of the mount that holds a path.
    """
    best = ("/", "", "")
    for mount in mounts:
        point = mount[0]
        is_under = path == point or path.startswith(point.rstrip("/") + "/")
        # The longest mount point wins; the last line of a point is on top.
        if is_under and len(point) >= len(best[0]):
            best = mount
    return best[
        0
    ], f"{best[1]} {'bounded' if _is_bounded(best[1], best[2]) else 'UNBOUNDED'}"


def _try_create(dir_path: str) -> str:
    """
    Create and remove an empty file in a dir; return the outcome.
    """
    path = os.path.join(dir_path, _PROBE_FILE)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except OSError as exc:
        return f"create refused {type(exc).__name__}"
    os.close(fd)
    os.unlink(path)
    return "created"


def _walk() -> Tuple[List[str], List[str]]:
    """
    Return the writable dirs and the writable files of other users.
    """
    uid = os.getuid()
    dirs: List[str] = []
    files: List[str] = []
    stack = ["/"]
    while stack:
        dir_path = stack.pop()
        if dir_path.startswith(_SKIPPED_DIRS):
            continue
        if os.access(dir_path, os.W_OK | os.X_OK):
            dirs.append(dir_path)
        try:
            entries = list(os.scandir(dir_path))
        except OSError:
            continue
        for entry in entries:
            try:
                info = entry.stat(follow_symlinks=False)
            except OSError:
                continue
            if stat.S_ISDIR(info.st_mode):
                stack.append(entry.path)
            elif (
                stat.S_ISREG(info.st_mode)
                and info.st_uid != uid
                and os.access(entry.path, os.W_OK)
            ):
                files.append(entry.path)
    return sorted(dirs), sorted(files)


def _main() -> None:
    print(f"uid: {os.getuid()} home: {os.path.expanduser('~')}")
    mounts = _read_mounts()
    print("## tmpfs mounts")
    for point, fstype, options in mounts:
        if fstype == "tmpfs":
            state = "bounded" if _is_bounded(fstype, options) else "UNBOUNDED"
            print(f"{point} {state} {options}")
    dirs, files = _walk()
    findings: Dict[str, str] = {}
    print("## Writable dirs")
    for dir_path in dirs:
        point, kind = _get_mount(dir_path, mounts)
        outcome = _try_create(dir_path)
        print(f"{dir_path}: mount {point} {kind}; {outcome}")
        if outcome == "created" and not kind.endswith(" bounded"):
            findings[dir_path] = f"created a file on {point} {kind}"
    print("## Writable files of other users")
    for path in files:
        point, kind = _get_mount(path, mounts)
        print(f"{path}: mount {point} {kind}")
        if not kind.endswith(" bounded"):
            findings[path] = f"writable file on {point} {kind}"
    print("## Findings")
    for path, finding in findings.items():
        print(f"FINDING {path}: {finding}")
    print(f"findings={len(findings)}")


if __name__ == "__main__":
    _main()
