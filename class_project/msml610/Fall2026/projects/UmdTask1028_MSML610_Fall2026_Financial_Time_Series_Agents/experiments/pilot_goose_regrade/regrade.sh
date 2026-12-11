#!/bin/bash
# """
# Regrade the 3 committed submissions of the Goose pilot once with the frozen
# verifier, without an agent or a model.
#
# Usage, from the project dir:
# > bash experiments/pilot_goose_regrade/regrade.sh build
# > bash experiments/pilot_goose_regrade/regrade.sh run
#
# - `build` copies `tasks/<task>` (ignored by Git, built from the grading code)
#   into `experiments/pilot_goose_regrade/jobs/tasks/<task>` (ignored too), after
#   checking that its task hash equals the frozen protocol of the pilot; only
#   `solution/` changes: the reference `solve.py` is removed, `solve.sh` installs
#   the saved submission in `/app/solution` and `/app/output` and runs nothing,
#   and `solution/submission/` holds the files of
#   `experiments/pilot_goose/submissions/` of that commit, with `solve.py.txt`
#   restored as `solve.py`; FTS-02A gets no file, as recorded
# - `run` runs each task once with the Harbor oracle agent, which calls no model,
#   through the capped launcher of `D53`; the verifier is the one of the task
# """
set -euo pipefail

# Inputs: the committed pilot and its submissions.
COMMIT=a938951
EXP=experiments/pilot_goose_regrade
JOBS=$EXP/jobs
SUBS=experiments/pilot_goose/submissions
PROTOCOL=experiments/pilot_goose/protocol_2026-12-11.json
TASKS="fts-01a fts-01b fts-02a"

write_solve_sh() {
    # """
    # Write the `solve.sh` of a regrade task.
    #
    # :param path: where to write it
    # """
    cat > "$1" <<'SOLVE'
#!/bin/bash
# Regrade: install the saved submission of the agent as it was; run nothing.
set -euo pipefail
mkdir -p /app/solution /app/output
if [ -d /solution/submission/solution ]; then
    cp -R /solution/submission/solution/. /app/solution/
fi
if [ -d /solution/submission/output ]; then
    cp -R /solution/submission/output/. /app/output/
fi
SOLVE
    chmod +x "$1"
}

check_task_hash() {
    # """
    # Stop unless `tasks/<task>` has the task hash of the frozen protocol.
    #
    # :param task: e.g., `fts-01a`
    # """
    python3 - "$1" "$PROTOCOL" <<'CHECK'
import hashlib, json, os, sys
task, protocol = sys.argv[1], sys.argv[2]
files = {}
for root, dirs, names in os.walk(os.path.join("tasks", task)):
    dirs[:] = [d for d in dirs if d != "__pycache__"]
    for name in names:
        path = os.path.join(root, name)
        with open(path, "rb") as f:
            files[os.path.relpath(path, "tasks")] = hashlib.sha256(f.read()).hexdigest()
digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
with open(protocol) as f:
    frozen = json.load(f)["tasks"][task]["task_hash"]
if digest != frozen:
    sys.exit(f"tasks/{task}: task hash {digest} differs from the frozen {frozen}")
CHECK
}

build() {
    # """
    # Build one regrade task per case from commit `$COMMIT`.
    # """
    mkdir -p "$JOBS/tasks"
    for task in $TASKS; do
        dst=$JOBS/tasks/$task
        # Copy the frozen task, if unchanged, and replace only its solution.
        check_task_hash "$task"
        rm -rf "$dst"
        cp -R "tasks/$task" "$dst"
        rm -rf "$dst/solution/__pycache__"
        rm -f "$dst/solution/solve.py"
        write_solve_sh "$dst/solution/solve.sh"
        # Restore the saved files; a file absent in the commit stays absent.
        for rel in solution/solve.py.txt output/returns.csv; do
            src=$SUBS/$task/$rel
            if git cat-file -e "$COMMIT:./$src" 2>/dev/null; then
                out=$dst/solution/submission/${rel%.txt}
                mkdir -p "$(dirname "$out")"
                git show "$COMMIT:./$src" > "$out"
            fi
        done
    done
}

run() {
    # """
    # Run each regrade task once with the oracle agent.
    # """
    for task in $TASKS; do
        job=regrade.goose.${task//-/}
        python3 harbor/fin_ts_agents_run_capped.py --jobs_dir "$JOBS" \
            --job_name "$job" -- run -p "$JOBS/tasks/$task" -a oracle -n 1
    done
}

# Dispatch the step.
case "${1:-}" in
    build) build ;;
    run) run ;;
    *) echo "Usage: $0 build|run" >&2; exit 2 ;;
esac
