# Container for the `trl` tutorial.
#
# - The pinned PyPI `torch` wheel bundles the CUDA 13.2 runtime, so no CUDA base
#   image is needed: the host only needs a recent NVIDIA driver and
#   `docker run --gpus all` (added by `gpu_opts.sh`)
# - Without a GPU, the same image runs on CPU

# #############################################################################
# Python 3.12 slim (already has Python and pip).
# #############################################################################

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

# Install project specific packages. Pin jupytext to avoid jitter in the
# notebook files due to changing version. Pin ipykernel below 7 since 7.3.0
# randomly stops answering execute requests, which hangs `jupyter nbconvert
# --execute` forever.
RUN mkdir -p /install
COPY requirements.txt /install/requirements.txt
RUN pip install --upgrade pip && \
    pip install --no-cache-dir jupyterlab jupyterlab_vim "ipykernel<7" jupytext==1.19.3 -r /install/requirements.txt

# Config.
COPY etc_sudoers /install/
COPY etc_sudoers /etc/sudoers
COPY bashrc /root/.bashrc

# Report package versions.
COPY version.sh /install/
RUN /install/version.sh 2>&1 | tee version.log

# Jupyter.
EXPOSE 8888
