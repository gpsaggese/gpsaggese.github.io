# Copy one of the Dockerfile style and customize it.

# #############################################################################
# Python 3.11 slim (already has Python and pip).
# #############################################################################

FROM python:3.11-slim

# Avoid interactive prompts during apt operations.
ENV DEBIAN_FRONTEND=noninteractive

# Install CA certificates (needed for HTTPS), git, and basic build tools.
RUN apt-get update && apt-get install -y \
    build-essential \
    ca-certificates \
    git \
    graphviz \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install project specific packages. Pin jupytext to avoid jitter in the
# notebook files due to changing version. Pin ipykernel below 7 since 7.3.0
# randomly stops answering execute requests, which hangs `jupyter nbconvert
# --execute` forever.
RUN mkdir -p /install
COPY requirements.txt /install/requirements.txt
RUN pip install --upgrade pip && \
    pip install --no-cache-dir jupyterlab jupyterlab_vim "ipykernel<7" jupytext==1.19.3 -r /install/requirements.txt

# PandasAI and PyCaret pin old versions of numpy, pandas, scipy and pillow that
# conflict with AutoGluon and AutoGen. Each gets its own virtual environment,
# registered as a Jupyter kernel and callable from the main environment as a
# separate process.
COPY requirements_pandasai.txt requirements_pycaret.txt /install/
RUN python -m venv /opt/venv_pandasai && \
    /opt/venv_pandasai/bin/pip install --no-cache-dir "ipykernel<7" -r /install/requirements_pandasai.txt && \
    /opt/venv_pandasai/bin/python -m ipykernel install --name pandasai --display-name "Python (PandasAI)"
RUN python -m venv /opt/venv_pycaret && \
    /opt/venv_pycaret/bin/pip install --no-cache-dir "ipykernel<7" -r /install/requirements_pycaret.txt && \
    /opt/venv_pycaret/bin/python -m ipykernel install --name pycaret --display-name "Python (PyCaret)"

# Config.
COPY etc_sudoers /install/
COPY etc_sudoers /etc/sudoers
COPY bashrc /root/.bashrc

# Report package versions.
COPY version.sh /install/
RUN /install/version.sh 2>&1 | tee version.log
WORKDIR /git_root/class_project/msml610/Fall2026/projects/UmdTask850_MSML610_Fall2026_Comparison_of_Data_Science_Agents

# Jupyter.
EXPOSE 8888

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
