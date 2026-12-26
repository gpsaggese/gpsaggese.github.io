#!/bin/bash
# """
# Regrade the 12 saved submissions of the follow-up trials once each with the
# frozen tasks and their separate verifier, with the Harbor oracle agent: no
# agent and no model. See README.md of this dir for the whole procedure.
#
# Usage, from the project dir, with <BUNDLES_DIR> the output of the task
# rebuild of README.md and <WORK_DIR> a new dir outside the repo:
# > bash experiments/followup_release/regrade.sh check <BUNDLES_DIR>
# > bash experiments/followup_release/regrade.sh build <BUNDLES_DIR> <WORK_DIR>
# > bash experiments/followup_release/regrade.sh run <WORK_DIR>
# > bash experiments/followup_release/regrade.sh report <WORK_DIR>
#
# - `check` prints the task hash of each bundle and stops unless all 6 equal
#   `task_hashes` of task_hashes.json
# - `build` runs `check`, then writes one task copy per slot in
#   <WORK_DIR>/tasks/<trial>/<task>: the bundle with only solution/ changed;
#   the reference solve.py is removed, solve.sh copies the saved files into
#   /app/solution and /app/output and runs nothing, and solution/submission/
#   holds the files of submissions/<trial>/, with solve.py.txt restored as
#   solve.py and each sha256 checked against submissions/manifest.json; an
#   empty saved dir stays empty
# - `run` runs each slot once, in the frozen order, through the capped launcher
#   of `D53`, which needs macOS (`hdiutil`); it stops if a job dir exists
# - `report` prints, per slot, the reward, the group results, and the tests
#   passed, and whether they and the failed tests equal the original verifier
#   results recorded in experiments/followup_regrade/results.json
# """
set -euo pipefail

REL=experiments/followup_release

check() {
    # """
    # Stop unless each bundle of <BUNDLES_DIR> has its frozen task hash.
    #
    # :param bundles: the dir of the 6 rebuilt bundles
    # """
    python3 -I - "$REL" "$1" <<'CHECK'
import hashlib, json, os, sys
rel, bundles = sys.argv[1], sys.argv[2]
frozen = json.load(open(os.path.join(rel, "task_hashes.json")))["task_hashes"]
bad = 0
for task, expected in sorted(frozen.items()):
    root = os.path.join(bundles, task)
    files = {}
    for d, _, names in os.walk(root):
        for name in names:
            path = os.path.join(d, name)
            with open(path, "rb") as f:
                files[task + "/" + os.path.relpath(path, root)] = hashlib.sha256(f.read()).hexdigest()
    got = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    ok = got == expected
    bad += not ok
    print(task, got, "matches" if ok else "DIFFERS from " + expected)
if bad:
    sys.exit(f"{bad} bundles differ from the frozen task hashes")
CHECK
}

build() {
    # """
    # Write one regrade task copy per slot.
    #
    # :param bundles: the dir of the 6 rebuilt bundles
    # :param work: a new dir outside the repo
    # """
    check "$1"
    python3 -I - "$REL" "$1" "$2" <<'BUILD'
import hashlib, json, os, shutil, sys
rel, bundles, work = sys.argv[1:4]
SOLVE = """#!/bin/bash
# Regrade: install the saved submission of the agent as it was collected; run
# nothing. An empty saved dir stays empty.
set -euo pipefail
mkdir -p /app/solution /app/output
if [ -d /solution/submission/solution ]; then
    cp -R /solution/submission/solution/. /app/solution/
fi
if [ -d /solution/submission/output ]; then
    cp -R /solution/submission/output/. /app/output/
fi
"""
manifest = json.load(open(os.path.join(rel, "submissions", "manifest.json")))
for slot in manifest["slots"]:
    dst = os.path.join(work, "tasks", slot["trial"], slot["task"])
    if os.path.exists(dst):
        sys.exit(f"{dst} exists")
    shutil.copytree(os.path.join(bundles, slot["task"]), dst)
    os.remove(os.path.join(dst, "solution", "solve.py"))
    with open(os.path.join(dst, "solution", "solve.sh"), "w") as f:
        f.write(SOLVE)
    os.chmod(os.path.join(dst, "solution", "solve.sh"), 0o755)
    for part in ("solution", "output"):
        sub = os.path.join(dst, "solution", "submission", part)
        os.makedirs(sub)
        for name, meta in slot[part + "_files"].items():
            out = os.path.join(sub, name)
            shutil.copyfile(os.path.join(rel, meta["stored_as"]), out)
            with open(out, "rb") as f:
                if hashlib.sha256(f.read()).hexdigest() != meta["sha256"]:
                    sys.exit(f"{out}: sha256 differs from the manifest")
    print(slot["order"], slot["trial"], "built")
BUILD
}

run() {
    # """
    # Run each slot once with the oracle agent, in the frozen order.
    #
    # :param work: the dir of `build`
    # """
    local work
    work=$(cd "$1" && pwd)
    python3 -I -c 'import json, sys; [print(s["trial"], s["task"]) for s in json.load(open(sys.argv[1]))["slots"]]' \
        "$REL/submissions/manifest.json" |
        while read -r trial task; do
            if [ -e "$work/jobs/rg.$trial" ]; then
                echo "$work/jobs/rg.$trial exists" >&2
                exit 1
            fi
            python3 harbor/fin_ts_agents_run_capped.py --jobs_dir "$work/jobs" \
                --job_name "rg.$trial" -- run -p "$work/tasks/$trial/$task" \
                -a oracle -n 1 </dev/null
        done
}

report() {
    # """
    # Compare each regrade with the original verifier results.
    #
    # :param work: the dir of `run`
    # """
    python3 -I - "$1" <<'REPORT'
import json, os, sys
import xml.etree.ElementTree as ET
work = sys.argv[1]
original = json.load(open("experiments/followup_regrade/results.json"))["slots"]
n_same = 0
for slot in original:
    job = os.path.join(work, "jobs", "rg." + slot["trial"])
    trial_dir = [d for d in os.listdir(job) if os.path.isdir(os.path.join(job, d))]
    vdir = os.path.join(job, trial_dir[0], "verifier")
    groups = json.load(open(os.path.join(vdir, "reward.json")))
    tests, failed = 0, []
    for case in ET.parse(os.path.join(vdir, "junit.xml")).getroot().iter("testcase"):
        tests += 1
        if any(c.tag in ("failure", "error") for c in case):
            failed.append(case.attrib["name"])
    o = slot["original"]
    same = groups == o["groups"] and tests == o["n_tests"] and failed == o["failed_tests"]
    n_same += same
    print(f'{slot["order"]:2d} {slot["trial"]:15s} reward {groups.get("reward")}'
          f' passed {tests - len(failed)}/{tests}'
          f' groups {" ".join(str(groups.get(f"t{i}")) for i in range(1, 7))}'
          f' {"same as original" if same else "DIFFERS from original"}')
print(f"{n_same} of {len(original)} slots equal the original verifier results")
REPORT
}

# Dispatch the step.
case "${1:-}" in
    check) check "$2" ;;
    build) build "$2" "$3" ;;
    run) run "$2" ;;
    report) report "$2" ;;
    *) echo "Usage: $0 check|build|run|report <DIR> [<WORK_DIR>]" >&2; exit 2 ;;
esac
