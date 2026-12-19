"""
Run the Harbor 0.27.0 CLI with its nftables probe run from the local benchmark
image, so that no image is pulled.

A task with a non-public network mode makes the Docker environment of Harbor
0.27.0 run a probe container from `alpine:3.23.4@sha256:5b10...`, an image that
is not on this Mac, to check `CONFIG_NFT_FIB_INET` in the kernel of the Docker
host. This launcher runs the same probe script in `fin_ts_agents_bench:0.1.0`
and changes nothing else, to show what Harbor does with the design config of
`docs/02.5-design.harbor_tasks.md` on this Mac. See
`harbor/pilot/RELEASE_CHECKS.md`.

Like `harbor/fin_ts_agents_harbor.sh`, it turns the telemetry off and refuses the
commands and flags of Harbor's hosted services anywhere in the arguments; the
test `test_fin_ts_agents_harbor.py` checks that both refuse the same words.

Usage, from the project dir, with the Python of the Harbor install:
> HARBOR_TELEMETRY=0 ~/.local/share/fin_ts_agents/harbor-0.27.0/bin/python \
    harbor/pilot/run_harbor_local_probe.py run -p harbor/pilot/toy_task/toy \
    -a oracle --jobs-dir experiments/pilot_m2/jobs --job-name <NAME>

Import as:

import run_harbor_local_probe as rhlopr
"""

import os
import sys
from typing import List

# Turn off Harbor's telemetry before Harbor is imported.
os.environ["HARBOR_TELEMETRY"] = "0"

# The local benchmark image has `sh`, `zcat`, and `grep`, which the probe uses.
_PROBE_IMAGE = "fin_ts_agents_bench:0.1.0"
# The same words as `REFUSED_COMMANDS` and `REFUSED_FLAGS` of
# `harbor/fin_ts_agents_harbor.sh`.
REFUSED_COMMANDS = (
    "upload",
    "publish",
    "hub",
    "auth",
    "download",
    "sync",
    "login",
    "logout",
)
REFUSED_FLAGS = ("--upload", "--launch", "--share", "--server", "--public")


def check_args(args: List[str]) -> None:
    """
    Raise if an argument names a hosted service of Harbor.

    A flag is refused also as `<FLAG>=<VALUE>`.
    """
    for arg in args:
        if arg in REFUSED_COMMANDS or arg.split("=", 1)[0] in REFUSED_FLAGS:
            raise ValueError(
                f"Refusing '{arg}': no hosted service of Harbor is used"
            )


def _main() -> int:
    check_args(sys.argv[1:])
    # Import Harbor only to run it, after the telemetry is off.
    import harbor.environments.docker.docker as hedodo
    from harbor.cli.main import app

    hedodo.DockerEnvironment._EGRESS_CONTROL_KERNEL_PROBE_IMAGE = _PROBE_IMAGE
    rc = app()
    return rc


if __name__ == "__main__":
    sys.exit(_main())
