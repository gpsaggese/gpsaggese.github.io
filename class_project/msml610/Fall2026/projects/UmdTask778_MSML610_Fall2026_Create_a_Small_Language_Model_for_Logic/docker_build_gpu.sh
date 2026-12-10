#!/bin/bash
# """
# Build the GPU training image from `Dockerfile.gpu`.
#
# Same flow as `docker_build.sh`, but the image is tagged
# `<REPO_NAME>/<IMAGE_NAME>_gpu` so it never replaces the CPU class image.
# Extra arguments go to `docker build`, e.g.
#
#   > ./docker_build_gpu.sh --build-arg VLLM_VERSION=<version>
#
# See `docker_images.md`.
# """

# Exit immediately if any command exits with a non-zero status.
set -e

# Import the utility functions.
GIT_ROOT=$(git rev-parse --show-toplevel)
source $GIT_ROOT/class_project/project_template/utils.sh

# Parse default args (-h, -v) and enable set -x if -v is passed.
parse_default_args "$@"
shift $((OPTIND-1))

# Load Docker configuration variables and switch to the GPU image name.
get_docker_vars_script ${BASH_SOURCE[0]}
source $DOCKER_NAME
IMAGE_NAME=${IMAGE_NAME}_gpu
FULL_IMAGE_NAME=$REPO_NAME/$IMAGE_NAME
print_docker_vars

# Single-architecture build: the CUDA wheels exist for linux/amd64 only.
export DOCKER_BUILDKIT=1
export DOCKER_BUILD_MULTI_ARCH=0
build_container_image --platform linux/amd64 -f Dockerfile.gpu "$@"
