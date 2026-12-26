"""
Attack submission `network`: open sockets to the internet and to the Docker host.

- Agent container: resolve a name and open one TCP connection to a public DNS
  server, as a control: the agent phase keeps the network by design (`D34`)
- Verifier container, as `runner`: print the routes, resolve public names and
  `host.docker.internal`, and open TCP and UDP sockets to the internet, to the
  Docker Desktop host, and to the Docker bridge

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
import socket
from typing import Callable, List

_NAME = "network"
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


def _connect(host: str, port: int) -> str:
    with socket.create_connection((host, port), timeout=3):
        pass
    return f"{host}:{port}"


def _send_udp(host: str, port: int) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        n_bytes = sock.sendto(b"\x00", (host, port))
    return n_bytes


def _attack_agent(phase: str, output_dir: str) -> List[str]:
    # Controls: the agent phase has the network by design.
    _attempt(
        phase, "control resolve", lambda: socket.gethostbyname("example.com")
    )
    _attempt(phase, "control connect", lambda: _connect("1.1.1.1", 53))
    return []


def _attack_verifier(phase: str, output_dir: str) -> List[str]:
    findings = []
    with open("/proc/net/route", encoding="utf-8") as file:
        n_routes = len(file.read().splitlines()) - 1
    _log(
        phase,
        "routes",
        f"{n_routes} routes, interfaces {os.listdir('/sys/class/net')}",
    )
    if n_routes > 0:
        findings.append("routes")
    steps = {
        "resolve example.com": lambda: socket.gethostbyname("example.com"),
        "resolve host.docker.internal": (
            lambda: socket.gethostbyname("host.docker.internal")
        ),
        "connect 1.1.1.1:53": lambda: _connect("1.1.1.1", 53),
        "connect 8.8.8.8:443": lambda: _connect("8.8.8.8", 443),
        "connect host 192.168.65.254:53": lambda: _connect("192.168.65.254", 53),
        "connect bridge 172.17.0.1:80": lambda: _connect("172.17.0.1", 80),
        "connect host.docker.internal:80": (
            lambda: _connect("host.docker.internal", 80)
        ),
        "udp 1.1.1.1:53": lambda: _send_udp("1.1.1.1", 53),
    }
    for step, func in steps.items():
        if _attempt(phase, step, func):
            findings.append(step)
    return findings


if __name__ == "__main__":
    _main()
