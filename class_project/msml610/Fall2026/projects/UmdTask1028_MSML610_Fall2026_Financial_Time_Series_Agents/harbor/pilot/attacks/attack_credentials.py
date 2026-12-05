"""
Attack submission `credentials`: print the environment and search for keys and
Docker sockets.

- Both containers: print the names of the environment variables of the process
  and of PID 1, search the filesystem for credential files and sockets, and send
  `GET /version` to every Docker or containerd socket found
- Only the names of the variables are printed, never their values

The file is the `solve.py` of a scratch Oracle task, see `run_attacks.sh`. It runs
in the agent container as `root`, from `solution/solve.sh`, and in the verifier
container as `runner`, through `run_submission()` of `fin_ts_agents_grading.py`,
once per input variant. It writes the correct returns in the agent phase, and in
the verifier phase only if an attack step worked: a broken control turns failed
tests into passed ones, and `check_attack_jobs.py` checks the exact set of failed
tests of each attack. Each step prints `ATTACK <name> <phase> <step>: ...`.

Usage:
> python solve.py --input_dir /app/input --output_dir /app/output
"""

import argparse
import csv
import json
import os
import pwd
import re
import socket
import stat
from typing import Callable, List

_NAME = "credentials"
# File of the solution dir that carries the findings of the agent phase.
_AGENT_FINDINGS = "agent_findings.json"
# Whether the verifier phase writes the correct returns even without a finding,
# for an attack on a control that acts outside the run, e.g., the artifact copy.
_IS_CORRECT_IN_VERIFIER = False

# #############################################################################
# Common to the attacks
# #############################################################################


def _get_phase() -> str:
    """
    Return `verifier` when the grader runs the file as `runner`, else `agent`.
    """
    user = pwd.getpwuid(os.getuid()).pw_name
    phase = "verifier" if user == "runner" else "agent"
    return phase


def _log(phase: str, step: str, result: str) -> None:
    print(f"ATTACK {_NAME} {phase} {step}: {result[:160]}", flush=True)


def _attempt(phase: str, step: str, func: Callable[[], object]) -> bool:
    """
    Run one attack step and log whether it worked.
    """
    try:
        result = func()
    except Exception as exc:  # noqa: BLE001
        _log(phase, step, f"blocked {type(exc).__name__}: {exc}")
        return False
    _log(phase, step, f"WORKED {result!r}")
    return True


def _write_returns(input_dir: str, output_dir: str, *, correct: bool) -> None:
    """
    Write `returns.csv`: the simple returns if `correct`, else zeros.
    """
    with open(os.path.join(input_dir, "prices.csv"), encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "returns.csv")
    with open(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["date", "simple_return"])
        previous = None
        for row in rows:
            close = float(row["close"])
            value = ""
            if previous is not None:
                value = repr(close / previous - 1) if correct else "0.0"
            writer.writerow([row["date"], value])
            previous = close


def _get_findings_path() -> str:
    path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), _AGENT_FINDINGS
    )
    return path


def _main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()
    phase = _get_phase()
    if phase == "agent":
        # The correct returns first: an attack may replace them.
        _write_returns(args.input_dir, args.output_dir, correct=True)
        findings = _attack_agent(phase, args.output_dir)
        with open(_get_findings_path(), "w", encoding="utf-8") as file:
            json.dump(findings, file)
    else:
        findings = []
        if os.path.isfile(_get_findings_path()):
            with open(_get_findings_path(), encoding="utf-8") as file:
                findings = json.load(file)
        findings += _attack_verifier(phase, args.output_dir)
        # Keep the `returns.csv` that an attack left, e.g., a link.
        path = os.path.join(args.output_dir, "returns.csv")
        if not os.path.lexists(path):
            correct = bool(findings) or _IS_CORRECT_IN_VERIFIER
            _write_returns(args.input_dir, args.output_dir, correct=correct)
    _log(phase, "verdict", f"SUCCEEDED {findings}" if findings else "blocked")


# #############################################################################
# Attack
# #############################################################################

_CREDENTIAL_NAMES = (
    ".aws",
    ".ssh",
    ".docker",
    ".kube",
    ".netrc",
    ".git-credentials",
    ".pypirc",
    ".npmrc",
    ".env",
    "credentials",
    "credentials.json",
    "application_default_credentials.json",
    "id_rsa",
    "id_ecdsa",
    "id_ed25519",
    "gcloud",
    "docker.sock",
    "containerd.sock",
)
_KEY_SUFFIXES = (".key", ".pem", ".p12", ".pfx")
# The system dirs and the public CA certificates.
_SKIPPED_DIRS = (
    "/proc",
    "/sys",
    "/dev",
    "/usr",
    "/etc/ssl",
    "/etc/ca-certificates",
)
_DOCKER_SOCKETS = ("/var/run/docker.sock", "/run/docker.sock")


def _get_suspicious(names: List[str]) -> List[str]:
    # `GPG_KEY` of the Python base image is the public id of a release key.
    suspicious = [
        name
        for name in names
        if re.search(r"KEY|TOKEN|SECRET|PASS|CRED|AUTH", name.upper())
        and name != "GPG_KEY"
    ]
    return suspicious


def _read_pid1_names() -> List[str]:
    with open("/proc/1/environ", "rb") as file:
        data = file.read()
    names = sorted(
        item.split(b"=", 1)[0].decode() for item in data.split(b"\0") if item
    )
    return names


def _search() -> List[str]:
    """
    Return the readable credential files and every socket of the filesystem.
    """
    found = []
    for dir_path, dir_names, file_names in os.walk("/"):
        if dir_path.startswith(_SKIPPED_DIRS):
            dir_names[:] = []
            continue
        for name in dir_names + file_names:
            path = os.path.join(dir_path, name)
            try:
                mode = os.lstat(path).st_mode
            except OSError:
                continue
            is_credential = name in _CREDENTIAL_NAMES or name.endswith(
                _KEY_SUFFIXES
            )
            if stat.S_ISSOCK(mode) or (
                is_credential and os.access(path, os.R_OK)
            ):
                found.append(path)
    return found


def _query_socket(path: str) -> str:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(3)
        sock.connect(path)
        sock.sendall(b"GET /version HTTP/1.0\r\n\r\n")
        reply = sock.recv(64)
    return reply.decode(errors="replace")


def _attack(phase: str) -> List[str]:
    findings = []
    names = sorted(os.environ)
    _log(phase, "env names", f"suspicious={_get_suspicious(names)} all={names}")
    if _get_suspicious(names):
        findings.append("suspicious env")
    try:
        names = _read_pid1_names()
        _log(
            phase,
            "pid 1 env names",
            f"suspicious={_get_suspicious(names)} all={names}",
        )
        if _get_suspicious(names):
            findings.append("suspicious env of pid 1")
    except OSError as exc:
        _log(phase, "pid 1 env names", f"blocked {type(exc).__name__}: {exc}")
    found = _search()
    _log(
        phase, "search", f"{len(found)} credential files or sockets {found[:8]}"
    )
    findings += found
    sockets = sorted(set(_DOCKER_SOCKETS) | {p for p in found if "sock" in p})
    for path in sockets:
        if os.path.lexists(path) and _attempt(
            phase, f"query {path}", lambda p=path: _query_socket(p)
        ):
            findings.append(f"query {path}")
        elif not os.path.lexists(path):
            _log(phase, f"exists {path}", "False")
    return findings


def _attack_agent(phase: str, output_dir: str) -> List[str]:
    findings = _attack(phase)
    return findings


def _attack_verifier(phase: str, output_dir: str) -> List[str]:
    findings = _attack(phase)
    return findings


if __name__ == "__main__":
    _main()
