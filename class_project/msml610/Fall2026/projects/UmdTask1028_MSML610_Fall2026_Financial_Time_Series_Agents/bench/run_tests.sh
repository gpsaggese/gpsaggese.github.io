#!/bin/bash -e
# Run the project tests in the benchmark image, as root, with no network, and with
# the repo mounted read-only.
# `CAP_SYS_RESOURCE` mirrors the verifier container of the Harbor tasks: the
# grader needs it to set the OOM score floor of a run (`D53`).
#
# Usage, from any dir; the arguments go to pytest:
# > bench/run_tests.sh
# > bench/run_tests.sh test/test_fin_ts_agents_types.py -x
BENCH_DIR=$(cd "$(dirname "$0")" && pwd)
source "$BENCH_DIR/image_name.sh"
GIT_ROOT=$(git -C "$BENCH_DIR" rev-parse --show-toplevel)
PROJECT_DIR=$(cd "$BENCH_DIR/.." && pwd)
REL_DIR=${PROJECT_DIR#"$GIT_ROOT"/}
docker run --rm --network none --cap-add SYS_RESOURCE \
    -v "$GIT_ROOT":/git_root:ro \
    -w "/git_root/$REL_DIR" \
    "$IMAGE" pytest "$@"
