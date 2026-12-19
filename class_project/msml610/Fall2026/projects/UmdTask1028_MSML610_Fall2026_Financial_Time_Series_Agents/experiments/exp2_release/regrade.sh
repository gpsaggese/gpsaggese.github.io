#!/bin/bash
# """
# Regrade the 48 saved submissions of the Experiment 2 formal trials once each
# with the frozen tasks and their separate verifier, with the Harbor oracle
# agent: no agent and no model. See README.md of this dir for the whole
# procedure.
#
# Usage, from the project dir, with <BUNDLES_DIR> the output of the task
# rebuild of README.md and <WORK_DIR> a new dir outside the repo:
# > bash experiments/exp2_release/regrade.sh check <BUNDLES_DIR>
# > bash experiments/exp2_release/regrade.sh build <BUNDLES_DIR> <WORK_DIR>
# > bash experiments/exp2_release/regrade.sh run <WORK_DIR>
# > bash experiments/exp2_release/regrade.sh report <WORK_DIR>
#
# - `check` prints the task hash of each bundle and stops unless all 8 equal
#   `task_hashes` of task_hashes.json
# - `build` runs `check`, then writes one task copy per slot in
#   <WORK_DIR>/tasks/<slot>/<task>: the bundle with only solution/ replaced;
#   solve.sh copies the saved files into /app/solution and /app/output,
#   recreates each recorded link with `ln -s` inside the container (`D96`),
#   and runs nothing else; solution/submission/ holds the files of
#   submissions/<slot>/, with each `<name>.txt` of an inert source restored as
#   `<name>`, and each sha256 checked against submissions/manifest.json; an
#   empty saved dir stays empty; an excluded virtual environment is not
#   restored
# - `run` refuses to start while the project model server (11435), the
#   recording proxy (11436), or a trial container is up; it then runs each slot
#   once, in the frozen order, through the capped launcher of `D53`, which
#   needs macOS (`hdiutil`); it stops if a job dir exists
# - `report` prints, per slot, the reward, the group results, and the tests
#   passed, and whether the reward, the groups, and the outcome of every test
#   equal the original verifier results of evidence/original_tests.json
# """
set -euo pipefail

REL=experiments/exp2_release

check() {
    # """
    # Stop unless each bundle of <BUNDLES_DIR> has its frozen task hash.
    #
    # :param bundles: the dir of the 8 rebuilt bundles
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
    # :param bundles: the dir of the 8 rebuilt bundles
    # :param work: a new dir outside the repo
    # """
    check "$1"
    python3 -I - "$REL" "$1" "$2" <<'BUILD'
import hashlib, json, os, shlex, shutil, sys
rel, bundles, work = sys.argv[1:4]
HEADER = """#!/bin/bash
# Regrade: install the saved submission of the agent as it was collected, then
# recreate each recorded link inside the container (D96); run nothing else. An
# empty saved dir stays empty.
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
    dst = os.path.join(work, "tasks", slot["slot"], slot["task"])
    if os.path.exists(dst):
        sys.exit(f"{dst} exists")
    shutil.copytree(os.path.join(bundles, slot["task"]), dst)
    # Replace the reference solution: the task copy holds no link and no
    # reference file.
    shutil.rmtree(os.path.join(dst, "solution"))
    os.makedirs(os.path.join(dst, "solution"))
    script = HEADER + "".join(
        f"mkdir -p {shlex.quote(os.path.dirname('/app/' + link['path']))}\n"
        f"ln -s {shlex.quote(link['target'])} {shlex.quote('/app/' + link['path'])}\n"
        for link in slot["links"]
    )
    with open(os.path.join(dst, "solution", "solve.sh"), "w") as f:
        f.write(script)
    os.chmod(os.path.join(dst, "solution", "solve.sh"), 0o755)
    for part in ("solution", "output"):
        sub = os.path.join(dst, "solution", "submission", part)
        os.makedirs(sub)
        for name, meta in slot[part + "_files"].items():
            out = os.path.join(sub, name)
            os.makedirs(os.path.dirname(out), exist_ok=True)
            shutil.copyfile(os.path.join(rel, meta["stored_as"]), out)
            with open(out, "rb") as f:
                if hashlib.sha256(f.read()).hexdigest() != meta["sha256"]:
                    sys.exit(f"{out}: sha256 differs from the manifest")
    print(slot["order"], slot["slot"], "built",
          f"{len(slot['links'])} link(s) to recreate" if slot["links"] else "",
          "virtual environment excluded" if slot["excluded"] else "")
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
    python3 -I - <<'GUARD'
import socket, subprocess, sys
for port in (11435, 11436):
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", port)) == 0:
            sys.exit(f"port {port} listens: stop the project model server or proxy first")
left = subprocess.run(["docker", "ps", "-q", "--filter", "label=com.docker.compose.service=main"],
                      capture_output=True, text=True, check=True).stdout.split()
if left:
    sys.exit("a trial container is running")
GUARD
    python3 -I -c 'import json, sys; [print(s["slot"], s["task"]) for s in json.load(open(sys.argv[1]))["slots"]]' \
        "$REL/submissions/manifest.json" |
        while read -r slot task; do
            if [ -e "$work/jobs/rg.$slot" ]; then
                echo "$work/jobs/rg.$slot exists" >&2
                exit 1
            fi
            python3 harbor/fin_ts_agents_run_capped.py --jobs_dir "$work/jobs" \
                --job_name "rg.$slot" -- run -p "$work/tasks/$slot/$task" \
                -a oracle -n 1 </dev/null >"$work/rg.$slot.launcher.txt" 2>&1 ||
                echo "$slot: launcher exit $?" >&2
            echo "$slot done"
        done
}

report() {
    # """
    # Compare each regrade with the original verifier results.
    #
    # :param work: the dir of `run`
    # """
    python3 -I - "$REL" "$1" <<'REPORT'
import json, os, sys
rel, work = sys.argv[1:3]
original = json.load(open(os.path.join(rel, "evidence", "original_tests.json")))["slots"]
manifest = json.load(open(os.path.join(rel, "submissions", "manifest.json")))["slots"]
n_same = n_reward = 0
for slot in manifest:
    name = slot["slot"]
    job = os.path.join(work, "jobs", "rg." + name)
    dirs = [d for d in os.listdir(job) if os.path.isdir(os.path.join(job, d))] if os.path.isdir(job) else []
    if len(dirs) != 1:
        print(f'{slot["order"]:2d} {name:20s} NO REGRADE TRIAL DIR')
        continue
    vdir = os.path.join(job, dirs[0], "verifier")
    groups = json.load(open(os.path.join(vdir, "reward.json")))
    tests = [[t["name"], t["group"], t["tag"], t["outcome"]] for t in json.load(open(os.path.join(vdir, "test_results.json")))]
    o = original[name]
    same_reward = groups.get("reward") == slot["reward"] == o["reward"]["reward"]
    same = same_reward and groups == o["reward"] and tests == o["tests"]
    n_same += same
    n_reward += same_reward
    passed = sum(t[3] == "passed" for t in tests)
    print(f'{slot["order"]:2d} {name:20s} reward {groups.get("reward")}'
          f' passed {passed}/{len(tests)}'
          f' groups {" ".join(str(groups.get(f"t{i}")) for i in range(1, 7))}'
          f' {"same as original" if same else "DIFFERS from original"}')
print(f"{n_reward} of {len(manifest)} rewards equal the formal rewards")
print(f"{n_same} of {len(manifest)} slots equal the original verifier results (reward, groups, and every test outcome)")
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
