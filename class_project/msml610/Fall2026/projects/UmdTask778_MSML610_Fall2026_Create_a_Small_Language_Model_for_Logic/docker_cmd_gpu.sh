#!/bin/bash
# """
# Run a command in the GPU image with all GPUs attached.
#
# Same as `docker_cmd.sh`, but uses the `_gpu` image and `--gpus all` (needs
# the NVIDIA Container Toolkit on the host). The git root is mounted to
# /git_root, e.g.
#
#   > ./docker_cmd_gpu.sh 'cd /git_root/<project dir> && python -c "import torch; print(torch.cuda.device_count())"'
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

# Capture the command to execute from remaining arguments.
CMD="$@"
echo "Executing: '$CMD'"

# Load Docker configuration variables and switch to the GPU image name.
get_docker_vars_script ${BASH_SOURCE[0]}
source $DOCKER_NAME
IMAGE_NAME=${IMAGE_NAME}_gpu
FULL_IMAGE_NAME=$REPO_NAME/$IMAGE_NAME
print_docker_vars

# Configure and run the container. The arguments are quoted so the empty
# port does not shift `--gpus all` into the port slot.
CONTAINER_NAME="${IMAGE_NAME}.cmd"
DOCKER_CMD=$(get_docker_cmd_command)
DOCKER_CMD_OPTS=$(get_docker_bash_options "$CONTAINER_NAME" "" "--gpus all --shm-size 8g")
kill_existing_container
cleanup_container_on_exit
run "$DOCKER_CMD $DOCKER_CMD_OPTS $FULL_IMAGE_NAME bash -c '$CMD' <&0 &"
wait $!
