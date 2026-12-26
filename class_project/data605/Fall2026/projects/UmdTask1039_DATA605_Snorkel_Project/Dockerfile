# #############################################################################
# See a more in-depth citation in the paper/references.bib document
# https://mljourney.com/building-a-data-science-notebook-environment-with-docker/
# #############################################################################

# Start with a proven base image
FROM jupyter/scipy-notebook:latest

# Install system dependencies (change rarely)
USER root
RUN apt-get update && apt-get install -y \
    build-essential \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Switch back to notebook user for security
USER $NB_UID

# Install Python packages (change occasionally)
COPY requirements.txt /tmp/
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# Set working directory
WORKDIR /home/jovyan/work

# Expose Jupyter port
EXPOSE 8888

# Start Jupyter Lab by default
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root"]

# #############################################################################
# Python 3.12 slim (already has Python and pip).
# #############################################################################

# FROM python:3.12-slim

# # Avoid interactive prompts during apt operations.
# ENV DEBIAN_FRONTEND=noninteractive

# # Install CA certificates (needed for HTTPS), git, and basic build tools.
# RUN apt-get update && apt-get install -y \
#     build-essential \
#     ca-certificates \
#     git \
#     graphviz \
#     && rm -rf /var/lib/apt/lists/*

# # Install project specific packages. Pin jupytext to avoid jitter in the
# # notebook files due to changing version. Pin ipykernel below 7 since 7.3.0
# # randomly stops answering execute requests, which hangs `jupyter nbconvert
# # --execute` forever.
# RUN mkdir -p /install
# COPY requirements.txt /install/requirements.txt
# RUN pip install --upgrade pip && \
#     pip install --no-cache-dir jupyterlab jupyterlab_vim "ipykernel<7" jupytext==1.19.3 -r /install/requirements.txt

# # Config.
# COPY etc_sudoers /install/
# COPY etc_sudoers /etc/sudoers
# COPY bashrc /root/.bashrc

# # Report package versions.
# COPY version.sh /install/
# RUN /install/version.sh 2>&1 | tee version.log

# # Jupyter.
# EXPOSE 8888

# #############################################################################
# Ubuntu 24.04 + pip to install.
# #############################################################################

# FROM ubuntu:24.04
# ENV DEBIAN_FRONTEND noninteractive

# # Install system utilities and Python in a single layer.
# RUN apt-get update && \
#     apt-get upgrade -y && \
#     apt-get install -y --no-install-recommends \
#       sudo \
#       curl \
#       git \
#       build-essential \
#       python3 \
#       python3-pip \
#       python3-dev \
#       python3-venv \
#     && rm -rf /var/lib/apt/lists/*

# # Create virtual environment.
# RUN python3 -m venv /opt/venv

# # Make the venv the default Python.
# ENV PATH="/opt/venv/bin:$PATH"

# # Install project specific packages.
# RUN mkdir /install
# COPY requirements.txt /install/requirements.txt
# RUN pip install --upgrade pip && \
#     pip install --no-cache-dir jupyterlab jupyterlab_vim jupytext -r /install/requirements.txt

# # Config.
# COPY etc_sudoers /install/
# COPY etc_sudoers /etc/sudoers
# COPY bashrc /root/.bashrc

# # Report package versions.
# COPY version.sh /install/
# RUN /install/version.sh 2>&1 | tee version.log

# # Jupyter.
# EXPOSE 8888

# #############################################################################
# Ubuntu 24.04 + uv.
# #############################################################################

# FROM ubuntu:24.04
# ENV DEBIAN_FRONTEND noninteractive

# # Install system utilities and Python in a single layer.
# RUN apt-get update && \
#   apt-get upgrade -y && \
#   apt-get install -y --no-install-recommends \
#     sudo \
#     curl \
#     git \
#     build-essential \
#     python3 \
#     python3-pip \
#     python3-dev \
#     python3-venv \
#     libgomp1 \
#     g++ \
#   && rm -rf /var/lib/apt/lists/*

# # Install uv for package management.
# RUN curl -LsSf https://astral.sh/uv/install.sh | sh
# ENV PATH="/root/.local/bin:$PATH"

# # Install project specific packages using uv.
# COPY pyproject.toml uv.lock /app/
# WORKDIR /app
# RUN uv sync
# ENV PATH="/app/.venv/bin:$PATH"

# # Install Jupyter.
# RUN pip install --upgrade pip && \
#     pip install --no-cache-dir jupyterlab jupyterlab_vim jupytext

# # Copy project files.
# COPY . /app

# RUN mkdir /install

# # Config.
# COPY etc_sudoers /install/
# COPY etc_sudoers /etc/sudoers
# COPY bashrc /root/.bashrc

# # Report package versions.
# COPY version.sh /install/
# RUN /install/version.sh 2>&1 | tee version.log

# # Jupyter.
# EXPOSE 8888
