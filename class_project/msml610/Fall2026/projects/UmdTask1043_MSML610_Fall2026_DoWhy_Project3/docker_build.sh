#!/bin/bash
# Build from the project directory, regardless of the caller's directory.
set -eo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/utils.sh"
HELP_TEXT="Usage: $(basename "$0") [-v] [-- DOCKER_BUILD_OPTIONS...]
Build $FULL_IMAGE_NAME. Extra options are passed to docker build."
parse_default_args "$@"
exec docker build -t "$FULL_IMAGE_NAME" "${HELPER_ARGS[@]}" "$PROJECT_DIR"
