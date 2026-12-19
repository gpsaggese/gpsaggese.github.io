#!/bin/bash
# Shared paths and options for this project's Docker helpers.

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$PROJECT_DIR/docker_name.sh"

parse_default_args() {
    while [[ $# -gt 0 ]]; do
        case "$1" in
            -h|--help) printf '%s\n' "$HELP_TEXT"; exit 0 ;;
            -v|--verbose) set -x; shift ;;
            --) shift; break ;;
            *) break ;;
        esac
    done
    HELPER_ARGS=("$@")
}

project_run_options() {
    DOCKER_RUN_ARGS=(--rm -v "$PROJECT_DIR:/app" -w /app
                     -e MPLCONFIGDIR=/tmp/matplotlib)
}

interactive_options() {
    DOCKER_INTERACTIVE_ARGS=(-i)
    if [[ -t 0 && -t 1 ]]; then
        DOCKER_INTERACTIVE_ARGS+=(-t)
    fi
}
