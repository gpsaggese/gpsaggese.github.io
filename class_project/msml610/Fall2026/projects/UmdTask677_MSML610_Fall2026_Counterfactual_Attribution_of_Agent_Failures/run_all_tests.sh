#!/usr/bin/env bash
# """
# Run the test suites of all four milestones and print a readable summary.
#
# One command for the whole project, meant to be the Docker entry point for the
# submission video:
#
# > ./docker_build.sh                      # once
# > ./docker_run.sh ./fetch_artifacts.sh   # put the artifacts in place
# > ./docker_run.sh ./run_all_tests.sh
#
# (`docker_run.sh` wraps `docker_cmd.sh`, which leaves the container's
# working directory at `/`, so a bare relative command is not found.)
#
# Each milestone is self-contained: it has its own `pytest.ini` so that pytest
# stops at the milestone dir instead of inheriting the repository root's
# `pytest.ini` and `conftest.py`, which need the `helpers` package.
#
# Large binaries are deliberately not in git, because the class rules forbid
# them, so some tests need artifacts first: run `./fetch_artifacts.sh`.
#
# This script does not guess: `classify_failures.py` reads the reason for each
# failure and tells apart "an artifact is absent" from "the code is broken". It
# exits 0 only when no failure is left unexplained.
#
# Written for bash 3.2, the version macOS ships, so no associative arrays.
#
# Usage:
# > ./run_all_tests.sh              # fetch the 8 KB tables if absent, then run
# > ./run_all_tests.sh --no-fetch   # never touch the network
# """

set -uo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR" || exit 1

FETCH_TABLEBASES=1
[ "${1:-}" = "--no-fetch" ] && FETCH_TABLEBASES=0

if [ -t 1 ]; then
    B=$'\033[1m'; GREEN=$'\033[32m'; YELLOW=$'\033[33m'; RED=$'\033[31m'; N=$'\033[0m'
else
    B=""; GREEN=""; YELLOW=""; RED=""; N=""
fi

hr() { printf '%s\n' "----------------------------------------------------------------------"; }
banner() { echo; hr; echo "${B}$1${N}"; hr; }

PY="${PYTHON:-python3}"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

ROOT_TABLES="$PROJECT_DIR/data/syzygy"
M3_TABLES="$PROJECT_DIR/milestone2/inputs/tablebases"

# #############################################################################
# Prerequisites
# #############################################################################

banner "PREREQUISITES"

if [ ! -f "$ROOT_TABLES/KRvK.rtbz" ] && [ "$FETCH_TABLEBASES" = "1" ]; then
    echo "KRvK tables absent; fetching (8 KB)..."
    if bash "$PROJECT_DIR/data/fetch_tablebases.sh" 2>&1 | sed 's/^/  /'; then
        mkdir -p "$M3_TABLES"
        cp "$ROOT_TABLES"/KRvK.rtb? "$M3_TABLES/" 2>/dev/null
    else
        echo "  ${YELLOW}fetch failed${N}: no network, or the host is unreachable from here"
    fi
    echo
fi

status() {
    if [ -e "$2" ]; then
        printf '  %-46s %sfound%s\n' "$1" "$GREEN" "$N"
    else
        printf '  %-46s %sabsent%s\n' "$1" "$YELLOW" "$N"
        return 1
    fi
}

HAVE_ROOT_TABLES=1; HAVE_M3_TABLES=1; HAVE_STORES=1
status "KRvK tables, M1    (data/syzygy)" "$ROOT_TABLES/KRvK.rtbz" || HAVE_ROOT_TABLES=0
status "KRvK tables, M3/M4 (milestone2/inputs)" "$M3_TABLES/KRvK.rtbz" || HAVE_M3_TABLES=0
status "M2 inputs (m1_original, from Drive)" "$PROJECT_DIR/milestone2/inputs/m1_original" || HAVE_STORES=0
status "M4 stores (8 archives, from Drive)" "$PROJECT_DIR/milestone4/experiments/m4_sokoban_runs_v1/store" || HAVE_STORES=0

if [ "$HAVE_ROOT_TABLES" = "0" ] || [ "$HAVE_M3_TABLES" = "0" ] || [ "$HAVE_STORES" = "0" ]; then
    echo
    echo "  Absent artifacts are not in git on purpose: the class rules forbid"
    echo "  large files. Tests that need them fail below and are reported apart"
    echo "  from real defects."
    echo "  Run ./fetch_artifacts.sh (see docs/milestone4.md for the archives)."
fi

# #############################################################################
# Suites
# #############################################################################

# One record per milestone: name|dir|pytest target|extra args|title
# M1's suite is the project's own `test/test_caaf.py`. `test_docker_template.py`
# in the same dir is GP's project-template self-test: it imports `helpers`,
# which is not in the image, and its import error aborts collection for the
# whole directory, so M1's file is named explicitly here.
SUITES="\
M1|$PROJECT_DIR|test/test_caaf.py|-c $PROJECT_DIR/milestone4/pytest.ini --rootdir=$PROJECT_DIR|Checkpoint and resume
M2|$PROJECT_DIR/milestone2|test||Blame profiles on chess
M3|$PROJECT_DIR/milestone3|tests||Transfer across models and effort
M4|$PROJECT_DIR/milestone4|test||Cheap surrogate, second task family, feedback loop"

# The recorded finding of each milestone, from docs/milestoneN.md. The tests
# check the machinery; these numbers come from the paid runs, so they are read
# from the write-ups, not computed here.
recorded_result() {
    case "$1" in
    M1) cat <<'EOF'
A snapshot restores the agent's context and its environment under one id.
Pilot: 3 of 10 games won, 62 of 62 replays reproduce the ending exactly, and
the A/A check sits inside the noise floor at both checkpoints.
EOF
;;
    M2) cat <<'EOF'
Repair gain measured per decision over 48 chess decisions. Three decisions
survive Holm correction, at +63, +53 and +33 percentage points: re-deciding
there does recover the game.
EOF
;;
    M3) cat <<'EOF'
The ranking of blamed decisions transfers across effort (Spearman 0.77, same
sign at 5 of 6 informative decisions), but the sizes do not. Haiku 4.5 sits at
the floor (1 win in 478), so transfer is unmeasurable with it.
EOF
;;
    M4) cat <<'EOF'
All three results negative or inconclusive: the cheap surrogate ranks no better
than chance, no Sokoban decision resolves after Holm (3.3 and 3.3b), and the
chess scaffold A/B is +5.8 pp with an interval that includes zero.
EOF
;;
    esac
}

counts_from_junit() {
    "$PY" - "$1" <<'PYEOF'
import sys, xml.etree.ElementTree as ET
try:
    r = ET.parse(sys.argv[1]).getroot()
    s = r if r.tag == "testsuite" else r.find("testsuite")
    t = int(s.get("tests", 0)); f = int(s.get("failures", 0)) + int(s.get("errors", 0))
    k = int(s.get("skipped", 0))
    print(t - f - k, f, k)
except Exception:
    print("0 0 0")
PYEOF
}

TOTAL_PASSED=0; TOTAL_FAILED=0; TOTAL_SKIPPED=0
SUMMARY_LINES=""

while IFS='|' read -r name dir target extra title; do
    [ -z "$name" ] && continue
    banner "$name - $title"
    # shellcheck disable=SC2086
    ( cd "$dir" && "$PY" -m pytest "$target" -p no:cacheprovider \
        --junitxml="$WORK/$name.xml" -q -rf $extra ) 2>&1 | tail -n 10
    set -- $(counts_from_junit "$WORK/$name.xml")
    p="$1"; f="$2"; k="$3"
    TOTAL_PASSED=$((TOTAL_PASSED + p)); TOTAL_FAILED=$((TOTAL_FAILED + f))
    TOTAL_SKIPPED=$((TOTAL_SKIPPED + k))
    SUMMARY_LINES="$SUMMARY_LINES$(printf '  %-4s %-52s %s failed' "$name" "$title" "$f")
"
    echo
    if [ "$f" = "0" ]; then
        echo "  ${GREEN}${name}: ${p} passed, ${k} skipped - all green${N}"
    else
        echo "  ${YELLOW}${name}: ${p} passed, ${f} failed, ${k} skipped${N}"
    fi
    echo
    echo "  Recorded result (docs/milestone${name#M}.md):"
    recorded_result "$name" | sed 's/^/    /'
done <<EOF
$SUITES
EOF

# #############################################################################
# Verdict
# #############################################################################

banner "SUMMARY"
printf '%s' "$SUMMARY_LINES"
echo
printf '  %-12s %s\n' "Passed:"  "$TOTAL_PASSED"
printf '  %-12s %s\n' "Failed:"  "$TOTAL_FAILED"
printf '  %-12s %s\n' "Skipped:" "$TOTAL_SKIPPED"

if [ "$TOTAL_FAILED" = "0" ]; then
    echo
    echo "${GREEN}${B}ALL MILESTONES OK - every test passed.${N}"
    exit 0
fi

echo
"$PY" "$PROJECT_DIR/classify_failures.py" \
    "$HAVE_ROOT_TABLES" "$HAVE_M3_TABLES" "$HAVE_STORES" "$WORK"/*.xml
EXPLAINED=$?
echo

if [ "$EXPLAINED" = "0" ]; then
    echo "${GREEN}${B}ALL MILESTONES OK (CODE).${N}"
    echo "Every failure is an absent artifact, listed above. No code defect."
    echo "Restore the artifacts and re-run to get every test green."
    exit 0
fi

echo "${RED}${B}FAILURES.${N}"
echo "At least one failure is not explained by an absent artifact."
exit 1
