#!/usr/bin/env python

"""
Run a list of `run_job.sh` jobs in parallel and fail if any job fails.

The job list is a JSON file of `{"run_id", "command"}` objects, optionally
with `"confirmatory"` (a freeze name). At
most `--parallel` jobs run at once; the dispatcher waits for every job,
records each one's exit status (from the process and from the run's
`provenance.json`), writes a summary, and exits with status 1 when any job
failed, did not record an exit code, or did not start.

# Usage Example

- Run the noise study's development evaluation, four jobs at a time:
> tukey_batch.py --jobs noise_dev_jobs.json --parallel 4 \
    --out noise_dev_batch.json

- Log the jobs that would run and the summary that would be written, without
  running or writing anything:
> tukey_batch.py --jobs noise_dev_jobs.json --out noise_dev_batch.json \
    --dry_run

Import as:

import tukey_batch as tbatch
"""

import argparse
import concurrent.futures
import datetime
import json
import logging
import os
import shlex
import subprocess
import sys
from typing import Any, Dict, List

_LOG = logging.getLogger(__name__)

_LOG_PREFIX = "tmp.batch."


def _job_args(runner: str, job: Dict[str, Any]) -> List[str]:
    """
    Build the `run_job.sh` arguments of one job.
    """
    args = [runner]
    if job.get("confirmatory"):
        args += ["--confirmatory", job["confirmatory"]]
    args += [job["run_id"], job["command"]]
    return args


def _run_one(
    project_dir: str, runner: str, job: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Run one job to its end and read its recorded exit code.

    :param project_dir: project directory
    :param runner: job runner (normally `./run_job.sh`)
    :param job: job description
    :return: run id, process status, recorded exit code and timing
    """
    start = datetime.datetime.now(datetime.timezone.utc)
    log_path = os.path.join(project_dir, f"{_LOG_PREFIX}{job['run_id']}.out")
    with open(log_path, "w") as log:
        process = subprocess.run(
            _job_args(runner, job),
            cwd=project_dir,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    provenance_path = os.path.join(
        project_dir, "runs", job["run_id"], "provenance.json"
    )
    recorded = None
    if os.path.exists(provenance_path):
        with open(provenance_path) as file:
            recorded = json.load(file).get("exit_code")
    result = {
        "run_id": job["run_id"],
        "process_status": process.returncode,
        "recorded_exit_code": recorded,
        "ok": process.returncode == 0 and recorded == 0,
        "started_utc": start.isoformat(),
        "finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "log": os.path.basename(log_path),
    }
    return result


def run_batch(
    project_dir: str,
    jobs: List[Dict[str, Any]],
    parallel: int,
    runner: str = "./run_job.sh",
) -> Dict[str, Any]:
    """
    Run every job, waiting for all of them, and summarize their outcomes.

    :param project_dir: project directory
    :param jobs: job descriptions (unique run ids)
    :param parallel: largest number of jobs running at once
    :param runner: job runner
    :return: per job its outcome, and `all_ok`
    """
    run_ids = [job["run_id"] for job in jobs]
    if len(set(run_ids)) != len(run_ids):
        raise ValueError("Duplicate run ids in the job list")
    with concurrent.futures.ThreadPoolExecutor(max(1, parallel)) as pool:
        futures = {
            pool.submit(_run_one, project_dir, runner, job): job["run_id"]
            for job in jobs
        }
        results = {}
        for future in concurrent.futures.as_completed(futures):
            run_id = futures[future]
            try:
                results[run_id] = future.result()
            except Exception as error:  # pylint: disable=broad-except
                results[run_id] = {
                    "run_id": run_id,
                    "ok": False,
                    "error": f"{type(error).__name__}: {error}",
                }
    summary = {
        "jobs": [results[run_id] for run_id in run_ids],
        "n_jobs": len(jobs),
        "n_ok": sum(results[run_id]["ok"] for run_id in run_ids),
    }
    summary["all_ok"] = summary["n_ok"] == len(jobs)
    return summary


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", required=True, help="Job list (JSON)")
    parser.add_argument("--parallel", type=int, default=4)
    parser.add_argument("--out", required=True, help="Summary (JSON)")
    parser.add_argument("--runner", default="./run_job.sh")
    parser.add_argument("--project_dir", default=".")
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Log the jobs and the summary path without running or writing",
    )
    args = parser.parse_args()
    with open(args.jobs) as file:
        jobs = json.load(file)
    if args.dry_run:
        for job in jobs:
            command = shlex.join(_job_args(args.runner, job))
            _LOG.warning("[DRY_RUN] Would run '%s'", command)
        _LOG.warning("[DRY_RUN] Would write the summary '%s'", args.out)
        return
    summary = run_batch(
        os.path.abspath(args.project_dir), jobs, args.parallel, args.runner
    )
    with open(args.out, "w") as file:
        json.dump(summary, file, indent=1)
        file.write("\n")
    print(f"{summary['n_ok']} of {summary['n_jobs']} jobs succeeded")
    sys.exit(0 if summary["all_ok"] else 1)


if __name__ == "__main__":
    _main()
