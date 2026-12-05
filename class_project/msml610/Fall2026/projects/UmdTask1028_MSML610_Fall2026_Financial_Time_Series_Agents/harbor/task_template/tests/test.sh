#!/bin/bash
# """
# Entry point of the Harbor verifier of one task, run as root in the separate
# verifier container, see docs/02.4-design.verification.md, `D51`, and `D53`:
# 1. Only root can write the reward dir, which Harbor leaves with mode 0777
# 2. The verifier must have no network route (`D51`)
# 3. The untrusted artifacts are copied, without links or special files, within
#    one total cap for `solution/` and `output/` together; Harbor 0.27.0 uploads
#    each artifact to its source path, e.g., /app/output
# 4. pytest runs the tests of the case; the submitted code runs as `runner`
# 5. Every process of `runner` is killed
# 6. The reward is written last, from the JUnit file only
#
# The script fails closed: when a step before the reward fails, or the script
# ends before the reward, it writes reward 0 with `grader_error` = 1, so that
# every trial ends with a reward file (`D53`). The tests source the script to
# call its functions without running it.
# """
# No `set -e`: failing tests must not stop the script before the reward.
set -u

TESTS_DIR=/tests
GRADING_DIR=/grading
VERIFIER_DIR=/logs/verifier
ARTIFACTS_DIR=/app
SUBMISSION_DIR="$GRADING_DIR/submission"
GRADING_PY="$TESTS_DIR/fin_ts_agents_grading.py"
# Total size cap of `solution/` and `output/` together, i.e., 50 MB, the
# `MAX_ARTIFACT_BYTES` of `fin_ts_agents_grading.py` (`D39`).
MAX_ARTIFACT_BYTES=52428800
# 1 once a valid reward file is written.
IS_REWARD_WRITTEN=0

write_grader_error() {
    # """
    # Write reward 0 with `grader_error` = 1, without Python, and exit.
    #
    # :param reason: the failed step, for the grader log
    # """
    local reason=$1
    echo "GRADER_ERROR: $reason"
    rm -f "$VERIFIER_DIR/reward.txt" "$VERIFIER_DIR/reward.json"
    printf '{\n  "grader_error": 1,\n  "reward": 0\n}\n' \
        > "$VERIFIER_DIR/reward.json"
    IS_REWARD_WRITTEN=1
    exit 1
}

on_exit() {
    # """
    # Write the reward of a grader error if the script ends without a reward.
    # """
    if [ "$IS_REWARD_WRITTEN" != 1 ]; then
        write_grader_error "the script ended before the reward"
    fi
}

has_network_route() {
    # """
    # Return 0 if the container has a route, i.e., an IPv4 route or an IPv6 route
    # of an interface other than `lo`; an unreadable route table counts as a
    # route.
    #
    # :param route_file: the IPv4 table, e.g., /proc/net/route
    # :param ipv6_route_file: the IPv6 table, e.g., /proc/net/ipv6_route
    # """
    local route_file=$1
    local ipv6_route_file=$2
    if [ ! -r "$route_file" ] || [ ! -r "$ipv6_route_file" ]; then
        return 0
    fi
    # The IPv4 table has a header line; the interface is its first field.
    if [ "$(tail -n +2 "$route_file" | grep -c '[^[:space:]]')" != 0 ]; then
        return 0
    fi
    # The IPv6 table has no header; the interface is its last field.
    if [ "$(awk '$NF != "lo"' "$ipv6_route_file" | grep -c .)" != 0 ]; then
        return 0
    fi
    return 1
}

read_copy_report() {
    # """
    # Print the copied bytes of a copy report, or fail if the report is not the
    # one of a finished copy: exit code 0 and `too_large` false, or exit code 1
    # and `too_large` true.
    #
    # :param report: the JSON report of `copy_artifacts`
    # :param rc: the exit code of `copy_artifacts`
    # """
    local report=$1
    local rc=$2
    python -I -c '
import json, sys
with open(sys.argv[1], encoding="utf-8") as file:
    report = json.load(file)
too_large = report.get("too_large") if isinstance(report, dict) else None
total_bytes = report.get("total_bytes") if isinstance(report, dict) else None
is_valid = (
    type(total_bytes) is int
    and total_bytes >= 0
    and (sys.argv[2], too_large) in (("0", False), ("1", True))
)
if not is_valid:
    sys.exit(1)
print(total_bytes)
' "$report" "$rc"
}

main() {
    # """
    # Grade the artifacts and write the reward.
    # """
    trap on_exit EXIT
    trap 'exit 1' HUP INT TERM

    echo "## Lock the reward dir"
    chown root:root "$VERIFIER_DIR" || write_grader_error "chown $VERIFIER_DIR"
    chmod 0700 "$VERIFIER_DIR" || write_grader_error "chmod $VERIFIER_DIR"
    rm -f "$VERIFIER_DIR/reward.txt" "$VERIFIER_DIR/reward.json"
    stat -c "verifier_dir mode=%a owner=%U" "$VERIFIER_DIR"

    echo "## Check the network"
    if has_network_route /proc/net/route /proc/net/ipv6_route; then
        cat /proc/net/route /proc/net/ipv6_route
        write_grader_error "the verifier has a network route"
    fi
    echo "no network route"

    echo "## Copy the artifacts"
    chmod 0700 "$GRADING_DIR" || write_grader_error "chmod $GRADING_DIR"
    mkdir -p "$SUBMISSION_DIR" || write_grader_error "mkdir $SUBMISSION_DIR"
    # One total cap: `output/` gets what `solution/` left.
    local remaining_bytes=$MAX_ARTIFACT_BYTES
    local name report rc total_bytes
    for name in solution output; do
        report="$GRADING_DIR/copy_$name.json"
        python -I "$GRADING_PY" copy_artifacts --src_dir "$ARTIFACTS_DIR/$name" \
            --dst_dir "$SUBMISSION_DIR/$name" --max_bytes "$remaining_bytes" \
            > "$report"
        rc=$?
        echo "copy_artifacts $name rc=$rc max_bytes=$remaining_bytes"
        cat "$report"
        total_bytes=$(read_copy_report "$report" "$rc") ||
            write_grader_error "copy_artifacts $name rc=$rc"
        remaining_bytes=$((remaining_bytes - total_bytes))
    done
    for name in solution output; do
        if [ -e "$ARTIFACTS_DIR/$name" ]; then
            chmod -R go-rwx "$ARTIFACTS_DIR/$name" ||
                write_grader_error "chmod $ARTIFACTS_DIR/$name"
        fi
    done

    echo "## Run the tests"
    export FTS_TESTS_DIR="$TESTS_DIR"
    export FTS_SUBMISSION_DIR="$SUBMISSION_DIR"
    export FTS_GRADING_DIR="$GRADING_DIR"
    cd "$GRADING_DIR" || write_grader_error "cd $GRADING_DIR"
    # The tests record their markers `group` and `tag` with `record_property`,
    # which the default JUnit family `xunit2` warns about.
    pytest "$TESTS_DIR/test_outputs.py" -p no:cacheprovider \
        --rootdir="$TESTS_DIR" --confcutdir="$TESTS_DIR" \
        -o junit_family=legacy \
        -o markers=$'group: test group, T1 to T6\ntag: test tag' \
        -rA --junitxml="$GRADING_DIR/junit.xml"
    local pytest_rc=$?
    echo "pytest rc=$pytest_rc"

    echo "## Kill every process of runner"
    python -I -c 'import subprocess, sys
subprocess.run([sys.executable, "-I", "-c", "import os, signal; os.kill(-1, signal.SIGKILL)"],
    user="runner", group="runner", extra_groups=[], env={"PATH": "/usr/bin:/bin"}, check=False)'
    local kill_rc=$?
    echo "kill rc=$kill_rc"

    echo "## Write the reward"
    # pytest exits with 0 if every test passed and 1 if a test failed; any other
    # code means that pytest itself failed, e.g., 2 interrupted, 3 internal
    # error, 4 usage error, 5 no test, or a signal.
    case $pytest_rc in
        0 | 1) ;;
        *) write_grader_error "pytest rc=$pytest_rc" ;;
    esac
    if [ "$kill_rc" != 0 ]; then
        write_grader_error "kill rc=$kill_rc"
    fi
    if [ -L "$GRADING_DIR/junit.xml" ] || [ ! -f "$GRADING_DIR/junit.xml" ]; then
        write_grader_error "no JUnit file"
    fi
    rm -f "$VERIFIER_DIR/junit.xml" "$VERIFIER_DIR/reward.txt" \
        "$VERIFIER_DIR/reward.json"
    cp "$GRADING_DIR/junit.xml" "$VERIFIER_DIR/junit.xml" ||
        write_grader_error "copy of the JUnit file"
    python -I "$GRADING_PY" write_reward --junit_xml "$GRADING_DIR/junit.xml" \
        --reward_path "$VERIFIER_DIR/reward.json" \
        --results_path "$VERIFIER_DIR/test_results.json"
    rc=$?
    echo "write_reward rc=$rc"
    if [ "$rc" != 0 ]; then
        write_grader_error "write_reward rc=$rc"
    fi
    python -I -c 'import json, sys
with open(sys.argv[1], encoding="utf-8") as file:
    rewards = json.load(file)
sys.exit(0 if isinstance(rewards, dict) and rewards.get("reward") in (0, 1) else 1)' \
        "$VERIFIER_DIR/reward.json" || write_grader_error "invalid reward.json"
    IS_REWARD_WRITTEN=1
    ls -la "$VERIFIER_DIR"
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
    main "$@"
fi
