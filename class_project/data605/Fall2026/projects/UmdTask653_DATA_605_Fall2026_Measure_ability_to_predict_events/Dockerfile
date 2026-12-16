FROM python:3.12-slim

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y \
    build-essential \
    ca-certificates \
    git \
    graphviz \
    && rm -rf /var/lib/apt/lists/*

# Pin jupytext for stable notebook formatting and ipykernel<7 to avoid nbconvert hangs.
RUN mkdir -p /install
COPY requirements.txt /install/requirements.txt
RUN pip install --upgrade pip && \
    pip install --no-cache-dir jupyterlab jupyterlab_vim "ipykernel<7" jupytext==1.19.3 -r /install/requirements.txt

COPY etc_sudoers /install/
COPY etc_sudoers /etc/sudoers
COPY bashrc /root/.bashrc

COPY version.sh /install/
RUN /install/version.sh 2>&1 | tee version.log

EXPOSE 8888
