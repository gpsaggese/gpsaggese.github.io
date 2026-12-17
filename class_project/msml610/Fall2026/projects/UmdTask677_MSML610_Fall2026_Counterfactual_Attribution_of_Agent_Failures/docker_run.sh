#!/usr/bin/env bash
# """
# Run a command inside the project's Docker image, in this project's directory.
#
# `docker_cmd.sh` mounts the repository root at `/git_root` and leaves the
# container's working directory at `/`, so a relative command such as
# `./run_all_tests.sh` is not found:
#
# > ./docker_cmd.sh ./run_all_tests.sh
# bash: line 1: ./run_all_tests.sh: No such file or directory
#
# This wrapper works out where the project sits inside the container and cds
# there first, so the short command works:
#
# > ./docker_run.sh ./fetch_artifacts.sh
# > ./docker_run.sh ./run_all_tests.sh
# > ./docker_run.sh 'cd milestone4 && python -m pytest test -q'
#
# Build the image once with `./docker_build.sh`.
# """

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GIT_ROOT="$(cd "$PROJECT_DIR" && git rev-parse --show-toplevel)"
# The path of this project relative to the repository root is also its path
# under /git_root inside the container.
REL="${PROJECT_DIR#"$GIT_ROOT"/}"

if [ "$#" -eq 0 ]; then
    echo "usage: ./docker_run.sh <command>" >&2
    echo "  e.g. ./docker_run.sh ./run_all_tests.sh" >&2
    exit 2
fi

# `docker_cmd.sh` wraps the command in single quotes for `bash -c`, so the
# command must not contain single quotes itself.
case "$*" in
    *\'*) echo "docker_run.sh: single quotes are not supported in the command" >&2
          exit 2 ;;
esac

cd "$PROJECT_DIR"
exec ./docker_cmd.sh "cd /git_root/$REL && $*"
