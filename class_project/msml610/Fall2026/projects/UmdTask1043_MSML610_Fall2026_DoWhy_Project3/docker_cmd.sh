#!/bin/bash
# Run a command with the project mounted at /app. Arguments keep their quoting.
set -eo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/utils.sh"
HELP_TEXT="Usage: $(basename "$0") [-v] [--] COMMAND [ARG...]
Run a command in $FULL_IMAGE_NAME from /app."
parse_default_args "$@"
if [[ ${#HELPER_ARGS[@]} -eq 0 ]]; then
    printf '%s\n' "$HELP_TEXT" >&2
    exit 2
fi
project_run_options
exec docker run "${DOCKER_RUN_ARGS[@]}" --network none -i \
    "$FULL_IMAGE_NAME" "${HELPER_ARGS[@]}"
