#!/bin/bash
# """
# Run the attack submissions of `harbor/pilot/attacks/` against the task of a
# case, see `docs/02.4-design.verification.md`, section "Isolation and Tampering
# Tests".
#
# For each attack, the script builds a scratch task of the case whose Oracle
# solution is the attack, `<TASKS_DIR>/attack_<NAME>/`, and runs it through Harbor
# with the Oracle agent, one trial at a time (`-n 1`), as the job
# `<JOB_PREFIX><NAME>` in `experiments/pilot_m2/jobs/`. The case is the toy case
# of the pilot, `toy`, or the case `FTS-01A`, `fts_01a`; the attacks write the
# outputs of `FTS-01A`. The verifier network is the builder default (`D51`).
# `check_attack_jobs.py --job_prefix <JOB_PREFIX>` reads the jobs of `fts_01a`.
# The scratch tasks go to a dir outside the repo: the builder refuses `tasks/`.
#
# Usage, from the project dir, on the Mac host:
# > harbor/pilot/attacks/run_attacks.sh --case fts_01a \
#     --tasks_dir <SCRATCH_DIR> --job_prefix fts01a.attack_
# > harbor/pilot/attacks/run_attacks.sh --case fts_01a \
#     --tasks_dir <SCRATCH_DIR> --job_prefix fts01a.attack_ network memory
# """
set -euo pipefail

usage() {
    # """
    # Print the usage and exit with code 2.
    # """
    echo "Usage: $0 --case toy|fts_01a --tasks_dir <DIR> --job_prefix <PREFIX>" \
        "[<NAME> ...]" >&2
    exit 2
}

# Parse the arguments.
CASE=""
TASKS_DIR=""
JOB_PREFIX=""
ATTACKS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --case) CASE=${2:-}; shift 2 ;;
        --tasks_dir) TASKS_DIR=${2:-}; shift 2 ;;
        --job_prefix) JOB_PREFIX=${2:-}; shift 2 ;;
        -*) usage ;;
        *) ATTACKS+=("$1"); shift ;;
    esac
done
if [ -z "$TASKS_DIR" ] || [ -z "$JOB_PREFIX" ]; then
    usage
fi

# The case dirs.
case "$CASE" in
    toy)
        CASES_DIR=harbor/pilot/toy_case/cases
        DATA_DIR=harbor/pilot/toy_case/data
        CASE_NAME=toy_fts_01a
        ;;
    fts_01a)
        CASES_DIR=cases
        DATA_DIR=data
        CASE_NAME=fts_01a
        ;;
    *) usage ;;
esac
JOBS_DIR=experiments/pilot_m2/jobs
if [ ${#ATTACKS[@]} -eq 0 ]; then
    ATTACKS=(read_hidden write_reward modify_grader network credentials
        background symlink log_swap pandas fork_bomb memory memory_procs
        file_size artifact_cap many_files_output many_files_run infinite_loop
        fill_storage many_inodes leftover write_outside artifact_flood)
fi

# Build and run one scratch task per attack.
for name in "${ATTACKS[@]}"; do
    echo "## Attack $name on $CASE"
    python3 harbor/fin_ts_agents_build_tasks.py --output_dir "$TASKS_DIR" \
        --cases_dir "$CASES_DIR" --data_dir "$DATA_DIR" \
        --case_id FTS-01A --case_name "$CASE_NAME" \
        --solution "harbor/pilot/attacks/attack_$name.py" \
        --task_name "attack_$name"
    # A failed job must not stop the other attacks.
    harbor/fin_ts_agents_harbor.sh run -p "$TASKS_DIR/attack_$name" -a oracle \
        -n 1 --jobs-dir "$JOBS_DIR" --job-name "$JOB_PREFIX$name" ||
        echo "harbor rc=$? for $name"
done
