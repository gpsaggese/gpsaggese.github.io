# ############################################################################
# Python 3.10 slim (already has Python and pip)
# #############################################################################

FROM python:3.10-slim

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

# Install core Jupyter tools, requirements, and autokeras 1.1.0 (stub keras_nlp.models for ARM64 Linux)
RUN pip install --upgrade pip && \
    pip install --no-cache-dir jupyterlab jupyterlab_vim "ipykernel<7" jupytext==1.19.3 && \
    pip install --no-cache-dir -r /install/requirements.txt && \
    pip install --no-cache-dir --no-deps autokeras==1.1.0 && \
    printf "class _Stub:\n    def __getattr__(self, name):\n        return None\ndef __getattr__(name):\n    return _Stub()\n" > /usr/local/lib/python3.10/site-packages/keras_nlp.py

# Config.
COPY etc_sudoers /install/
COPY etc_sudoers /etc/sudoers
COPY bashrc /root/.bashrc

# Report package versions.
COPY version.sh /install/
RUN /install/version.sh 2>&1 | tee version.log

# Jupyter.
EXPOSE 8888


