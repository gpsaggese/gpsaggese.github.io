# Class image (CPU): runs the notebooks, the unit tests and the CPU smoke run.
#
# - Same base and layout as the class project template (Python 3.12 slim).
# - PyTorch comes from the CPU wheel index, so the image does not carry the
#   ~4 GB of CUDA libraries pinned in `requirements.txt` for GPU training.
#   Everything else is installed at the exact versions of `requirements.txt`.
# - Training on GPUs uses `Dockerfile.gpu` instead (see `docker_images.md`).

FROM python:3.12-slim

# Avoid interactive prompts during apt operations.
ENV DEBIAN_FRONTEND=noninteractive

# Install CA certificates (needed for HTTPS), git, and basic build tools.
RUN apt-get update && apt-get install -y \
    build-essential \
    ca-certificates \
    git \
    graphviz \
    && rm -rf /var/lib/apt/lists/*

# Install the project packages.
# - Drop the CUDA-only pins (torch, triton, nvidia-*, cuda-*) and install the
#   CPU build of the same torch version first; `torch==2.15.0` in the other
#   packages' requirements is satisfied by `2.15.0+cpu`.
# - Pin jupytext to avoid jitter in the notebook files due to changing version.
# - `ipykernel` is pinned below 7 in `requirements.txt`: 7.x randomly stops
#   answering execute requests, which hangs `jupyter nbconvert --execute`.
ARG TORCH_VERSION=2.15.0
RUN mkdir -p /install
COPY requirements.txt /install/requirements.txt
RUN grep -vE '^(torch|triton|nvidia-[a-z0-9-]+|cuda-[a-z0-9-]+)==' \
        /install/requirements.txt > /install/requirements.cpu.txt && \
    pip install --upgrade pip && \
    pip install --no-cache-dir "torch==${TORCH_VERSION}" \
        --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir jupyterlab jupyterlab_vim jupytext==1.19.3 \
        -r /install/requirements.cpu.txt && \
    python -c "import torch; assert torch.version.cuda is None, torch.__version__; print('torch', torch.__version__)"

# Config.
COPY etc_sudoers /install/
COPY etc_sudoers /etc/sudoers
COPY bashrc /root/.bashrc

# Report package versions.
COPY version.sh /install/
RUN /install/version.sh 2>&1 | tee version.log

# Jupyter.
EXPOSE 8888
