# Agent image `fin_ts_agents_agents:0.2.0` of Experiment 2 (D76, D78): the
# unchanged image `fin_ts_agents_agents:0.1.0` (Goose 1.61.1, OpenCode 1.19.6)
# plus a pinned OpenHands SDK, installed at build time with the commands of the
# Harbor 0.27.0 adapter `harbor/agents/installed/openhands_sdk.py`, so that a
# trial runs with `--ak skip_install=true` and installs nothing.
# - Not the legacy adapter `openhands.py`: openhands-ai 1.11.0, the current
#   release, no longer has its entry point `openhands.core.main` (D78)
# - Pin: openhands-sdk and openhands-tools 1.69.0, the latest release at least 3
#   days old at build time (2026-12-16); fastapi as the adapter installs it
# - The tag 0.1.0 stays as it is: the configs A5i and A7i keep using it
# - Downloads at build time only: Debian mirrors, astral.sh (uv), GitHub (the
#   Python 3.12 build of uv), and PyPI
FROM fin_ts_agents_agents:0.1.0
USER root
RUN apt-get update \
    && apt-get install -y --no-install-recommends git tmux \
    && rm -rf /var/lib/apt/lists/*
RUN mkdir -p /opt/openhands-sdk-venv \
    && bash -c 'set -euo pipefail; \
       curl -LsSf https://astral.sh/uv/install.sh | sh; \
       source "$HOME/.local/bin/env"; \
       uv --version; \
       uv python install 3.12; \
       uv venv /opt/openhands-sdk-venv --python 3.12 --clear; \
       source /opt/openhands-sdk-venv/bin/activate; \
       uv pip install openhands-sdk==1.69.0 openhands-tools==1.69.0 fastapi; \
       /opt/openhands-sdk-venv/bin/python -c "import openhands.sdk, openhands.tools.terminal, openhands.tools.file_editor; print(\"openhands.sdk\", openhands.sdk.__version__)"; \
       uv pip freeze --python /opt/openhands-sdk-venv/bin/python > /opt/openhands-sdk-venv/freeze.txt; \
       wc -l /opt/openhands-sdk-venv/freeze.txt'
