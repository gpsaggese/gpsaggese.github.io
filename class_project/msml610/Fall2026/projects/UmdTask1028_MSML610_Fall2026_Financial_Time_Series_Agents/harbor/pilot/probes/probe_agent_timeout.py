"""
Probe of the agent timeout of Harbor: a toy solution that never ends in time.

- Agent container, as `root`: print the variable `FTS_PROBE_ENV` that
  `harbor run --ae FTS_PROBE_ENV=<VALUE>` sets, write it to
  `/app/output/probe_env.txt`, then sleep for 10 minutes
- Verifier container, as `runner`: exit with 1 at once

Run it as the scratch Oracle solution of the toy task with a short agent timeout,
e.g., `--agent-timeout-multiplier 0.05` for 30 seconds: the trial must end with
`AgentTimeoutError`, still run the verifier, and get the reward 0.

Usage:
> python solve.py --input_dir /app/input --output_dir /app/output
"""

import argparse
import os
import pwd
import sys
import time


def _main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()
    if pwd.getpwuid(os.getuid()).pw_name == "runner":
        print("PROBE verifier phase: exit 1", flush=True)
        sys.exit(1)
    value = os.environ.get("FTS_PROBE_ENV", "<unset>")
    print(f"PROBE agent FTS_PROBE_ENV={value}", flush=True)
    os.makedirs(args.output_dir, exist_ok=True)
    path = os.path.join(args.output_dir, "probe_env.txt")
    with open(path, "w", encoding="utf-8") as file:
        file.write(f"FTS_PROBE_ENV={value}\n")
    print(f"PROBE agent sleeping from {time.time():.0f}", flush=True)
    time.sleep(600)


if __name__ == "__main__":
    _main()
