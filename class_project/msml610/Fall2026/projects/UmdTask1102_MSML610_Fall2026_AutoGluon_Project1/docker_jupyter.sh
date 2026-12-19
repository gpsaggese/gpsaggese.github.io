#!/bin/bash
# Launch JupyterLab using the project's Docker image.
# This version does not require the helpers_root submodule.

set -e

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

source "$PROJECT_DIR/docker_name.sh"

PORT="${JUPYTER_PORT:-8888}"

docker run --rm -it \
    --name "${IMAGE_NAME}.jupyter" \
    -p "127.0.0.1:${PORT}:8888" \
    -v "$PROJECT_DIR:/workspace" \
    -w /workspace \
    "$FULL_IMAGE_NAME" \
    bash /workspace/run_jupyter.sh