#!/bin/bash
# """
# Compute the extra `docker run` options for GPU access and the Hugging Face
# cache, and export them as `GPU_DOCKER_OPTS`.
#
# - `--gpus all` is added when the host has an NVIDIA GPU (`nvidia-smi` works)
#   - Needs the NVIDIA Container Toolkit on Linux, or Docker Desktop with the
#     WSL2 backend on Windows
#   - Set `USE_GPU=0` to force CPU, or `USE_GPU=1` to force the flag
# - The host Hugging Face cache is mounted so that models and datasets are
#   downloaded once and reused across container runs
# """

GPU_DOCKER_OPTS=""
if [[ "${USE_GPU:-auto}" == "1" ]]; then
    GPU_DOCKER_OPTS="--gpus all"
elif [[ "${USE_GPU:-auto}" == "auto" ]] && command -v nvidia-smi >/dev/null 2>&1 \
        && nvidia-smi >/dev/null 2>&1; then
    GPU_DOCKER_OPTS="--gpus all"
fi
HF_CACHE_DIR="${HF_CACHE_DIR:-$HOME/.cache/huggingface}"
mkdir -p "$HF_CACHE_DIR"
GPU_DOCKER_OPTS="$GPU_DOCKER_OPTS -v $HF_CACHE_DIR:/root/.cache/huggingface --shm-size=8g"
echo "GPU_DOCKER_OPTS='$GPU_DOCKER_OPTS'"
export GPU_DOCKER_OPTS
