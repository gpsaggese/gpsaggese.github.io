#!/bin/bash
# Start Jupyter with its normal token authentication and project root.
set -eo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ "${1:-}" == -h || "${1:-}" == --help ]]; then
    printf '%s\n' "Usage: $(basename "$0") [JUPYTER_OPTIONS...]"
    exit 0
fi
exec jupyter lab --ip=0.0.0.0 --port=8888 --ServerApp.port_retries=0 \
    --no-browser --allow-root --ServerApp.root_dir="$PROJECT_DIR" "$@"
