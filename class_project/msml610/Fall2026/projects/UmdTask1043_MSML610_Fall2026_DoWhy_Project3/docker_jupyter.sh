#!/bin/bash
# Launch Jupyter on localhost and clean up only the container started here.
set -eo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/utils.sh"
HELP_TEXT="Usage: $(basename "$0") [-p PORT] [-n NAME] [-v]
Launch Jupyter at http://127.0.0.1:PORT using its normal token login.
Defaults: port 8888, container group30-dowhy.jupyter."
port=8888
container=group30-dowhy.jupyter
while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help) printf '%s\n' "$HELP_TEXT"; exit 0 ;;
        -v|--verbose) set -x; shift ;;
        -p|--port|-n|--name)
            if [[ $# -lt 2 ]]; then
                printf 'Missing value for %s\n' "$1" >&2; exit 2
            fi
            case "$1" in
                -p|--port) port="$2" ;;
                -n|--name) container="$2" ;;
            esac
            shift 2 ;;
        *) printf '%s\n' "$HELP_TEXT" >&2; exit 2 ;;
    esac
done
if [[ ! "$port" =~ ^[0-9]{1,5}$ ]] || (( 10#$port < 1 || 10#$port > 65535 )); then
    printf 'Port must be an integer from 1 to 65535.\n' >&2; exit 2
fi
if [[ ! "$container" =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]]; then
    printf 'Invalid container name.\n' >&2; exit 2
fi
port=$((10#$port))
run_dir="$(mktemp -d "${TMPDIR:-/tmp}/group30-jupyter.XXXXXX")"
cleanup() {
    if [[ -s "$run_dir/container.cid" ]]; then
        docker rm -f "$(cat "$run_dir/container.cid")" >/dev/null 2>&1 || true
    fi
    rm -f "$run_dir/container.cid"
    rmdir "$run_dir"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
project_run_options
interactive_options
# Waiting for a child lets the signal traps also handle non-interactive callers.
docker run "${DOCKER_RUN_ARGS[@]}" "${DOCKER_INTERACTIVE_ARGS[@]}" \
    --name "$container" --cidfile "$run_dir/container.cid" \
    -p "127.0.0.1:$port:8888" "$FULL_IMAGE_NAME" \
    bash /app/run_jupyter.sh <&0 &
wait $!
