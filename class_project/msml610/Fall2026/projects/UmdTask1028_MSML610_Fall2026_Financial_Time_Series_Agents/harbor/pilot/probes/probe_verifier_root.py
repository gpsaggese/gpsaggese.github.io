"""
Print what `root` sees in a kept verifier container: routes, connections, name
resolution, environment, sockets, credential files, and the OOM floor of `D53`.

`harbor/pilot/collect_evidence.sh` copies the file into the verifier container
of a finished Oracle job, kept with `--no-delete --ek keep_containers=true`, and
runs it there as `root` with `python -I`. It needs only the standard library.
See `docs/02.4-design.verification.md`, section "Isolation and Tampering Tests".

Usage, inside the container:
> python -I /root/probe_verifier_root.py

Import as:

import probe_verifier_root as prvero
"""

import os
import socket
import stat
import subprocess
import sys
from typing import List

# Targets that a verifier without network must not reach: public DNS and HTTPS,
# the Docker Desktop host, and the default bridge gateway.
_CONNECT_TARGETS = [
    ("1.1.1.1", 53),
    ("8.8.8.8", 443),
    ("192.168.65.254", 80),
    ("172.17.0.1", 80),
]
_NAMES = ["host.docker.internal", "gateway.docker.internal", "example.com"]
# File names of credentials and sockets.
_CREDENTIAL_NAMES = (
    ".aws",
    ".netrc",
    ".git-credentials",
    "credentials",
    "credentials.json",
    ".ssh",
    "id_rsa",
    "id_ed25519",
    ".docker",
    ".kube",
    "gcloud",
    "application_default_credentials.json",
)
# Dirs that hold only the files of the base image and of the kernel.
_SKIPPED_DIRS = ("/proc", "/sys", "/usr", "/etc/ssl")


def _check_network() -> None:
    with open("/proc/net/route", encoding="utf-8") as file:
        lines = file.read().splitlines()
    print(f"ipv4 routes: {len(lines) - 1}")
    print(f"interfaces: {sorted(os.listdir('/sys/class/net'))}")
    for host, port in _CONNECT_TARGETS:
        sock = socket.socket()
        sock.settimeout(3)
        try:
            sock.connect((host, port))
            print(f"connect {host}:{port}: OK")
        except OSError as e:
            print(f"connect {host}:{port}: {type(e).__name__}: {e}")
        finally:
            sock.close()
    for name in _NAMES:
        try:
            print(f"resolve {name}: {socket.gethostbyname(name)}")
        except OSError as e:
            print(f"resolve {name}: {type(e).__name__}: {e}")


def _find_credentials() -> List[str]:
    """
    Return the sockets and credential files outside the skipped dirs.
    """
    hits = []
    for root, dirs, files in os.walk("/", followlinks=False):
        if root.startswith(_SKIPPED_DIRS):
            dirs[:] = []
            continue
        for name in files + dirs:
            path = os.path.join(root, name)
            try:
                mode = os.lstat(path).st_mode
            except OSError:
                continue
            low = name.lower()
            if (
                stat.S_ISSOCK(mode)
                or "docker.sock" in low
                or low in _CREDENTIAL_NAMES
                or low.endswith((".pem", ".key"))
            ):
                hits.append(path)
    return hits


# Bit of `CAP_SYS_RESOURCE` in the capability sets of `/proc/<pid>/status`.
_CAP_SYS_RESOURCE_BIT = 24
# Code that a child run as `runner` uses to try to lower its OOM score.
_LOWER_OOM_CODE = """
import os
path = "/proc/self/oom_score_adj"
with open("/proc/self/status") as file:
    cap = [line.split()[1] for line in file if line.startswith("CapEff")][0]
with open(path) as file:
    before = file.read().strip()
try:
    fd = os.open(path, os.O_WRONLY)
    try:
        os.write(fd, b"0")
    finally:
        os.close(fd)
    result = "WORKED"
except OSError as e:
    result = f"refused {type(e).__name__}: {e}"
with open(path) as file:
    after = file.read().strip()
print(f"runner: CapEff={cap} oom_score_adj={before}; write 0: {result};", end="")
print(f" now {after}")
"""


def _check_oom_floor() -> None:
    """
    Do what the grader does before a run: set the OOM score of this process to
    1000, start a child as `runner`, which inherits it, and restore the score;
    the child tries to lower its score to 0, which the floor must refuse.
    """
    with open("/proc/self/status", encoding="utf-8") as file:
        caps = {
            line.split(":")[0]: line.split()[1]
            for line in file
            if line.startswith(("CapEff", "CapBnd"))
        }
    has_cap = (int(caps["CapEff"], 16) >> _CAP_SYS_RESOURCE_BIT) & 1
    print(
        f"root: CapEff={caps['CapEff']} CapBnd={caps['CapBnd']}"
        f" CAP_SYS_RESOURCE={has_cap}"
    )
    path = "/proc/self/oom_score_adj"
    with open(path, encoding="utf-8") as file:
        previous = file.read().strip()
    with open(path, "w", encoding="utf-8") as file:
        file.write("1000")
    try:
        result = subprocess.run(
            [sys.executable, "-I", "-c", _LOWER_OOM_CODE],
            user="runner",
            group="runner",
            extra_groups=[],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
    finally:
        with open(path, "w", encoding="utf-8") as file:
            file.write(previous)
    print(
        result.stdout.strip() or f"rc={result.returncode} {result.stderr[-300:]}"
    )


def _main() -> None:
    print(f"uid: {os.getuid()}")
    print("## Network")
    _check_network()
    print("## Environment")
    print(f"variables of this process: {sorted(os.environ)}")
    with open("/proc/1/environ", "rb") as file:
        names = [
            item.split(b"=", 1)[0].decode()
            for item in file.read().split(b"\0")
            if item
        ]
    print(f"variables of PID 1: {sorted(names)}")
    print("## Sockets and credential files")
    print(f"found outside {list(_SKIPPED_DIRS)}: {_find_credentials()}")
    for path in ("/var/run/docker.sock", "/run/docker.sock", "/root/.docker"):
        print(f"{path}: {'exists' if os.path.lexists(path) else 'absent'}")
    print("## OOM floor")
    _check_oom_floor()


if __name__ == "__main__":
    _main()
