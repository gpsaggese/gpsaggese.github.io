#!/bin/bash -e
# Run the project tests in the benchmark image, as root, with no network, and with
# the repo mounted read-only.
#
# Usage, from any dir; the arguments go to pytest:
# > bench/run_tests.sh
# > bench/run_tests.sh test/test_fin_ts_agents_types.py -x
BENCH_DIR=$(cd "$(dirname "$0")" && pwd)
source "$BENCH_DIR/image_name.sh"
GIT_ROOT=$(git -C "$BENCH_DIR" rev-parse --show-toplevel)
PROJECT_DIR=$(cd "$BENCH_DIR/.." && pwd)
REL_DIR=${PROJECT_DIR#"$GIT_ROOT"/}
docker run --rm --network none \
    -v "$GIT_ROOT":/git_root:ro \
    -w "/git_root/$REL_DIR" \
    "$IMAGE" pytest "$@"
