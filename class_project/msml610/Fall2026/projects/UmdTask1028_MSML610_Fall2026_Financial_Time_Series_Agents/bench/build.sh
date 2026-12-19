#!/bin/bash -e
# Build the benchmark image and print its id and package versions.
#
# Usage, from any dir:
# > bench/build.sh
BENCH_DIR=$(cd "$(dirname "$0")" && pwd)
source "$BENCH_DIR/image_name.sh"
docker build --pull=false -t "$IMAGE" "$BENCH_DIR"
echo "image=$IMAGE id=$(docker image inspect --format '{{.Id}}' "$IMAGE")"
docker run --rm --network none "$IMAGE" pip list --format=freeze
