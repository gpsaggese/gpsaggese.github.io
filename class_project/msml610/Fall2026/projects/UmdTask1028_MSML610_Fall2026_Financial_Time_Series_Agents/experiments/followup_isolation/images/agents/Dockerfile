# Agents image of the follow-up (experiments/followup_isolation/plan.json).
# The bench image plus the agents of A5 and A7, installed at build time with the
# commands of Harbor 0.27.0's adapters, so that a trial needs no install and its
# agent phase can run without the public network.
FROM fin_ts_agents_bench:0.1.0
USER root
# System dependencies that the Goose and OpenCode adapters install with apt.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl bzip2 \
       libxcb1 libgomp1 bash coreutils nodejs npm \
    && rm -rf /var/lib/apt/lists/*
# Goose v1.61.1, as in harbor/cohort/A5.json.
RUN curl -fsSL https://github.com/block/goose/releases/download/v1.61.1/download_cli.sh \
    | GOOSE_VERSION=v1.61.1 GOOSE_DISABLE_KEYRING=true CONFIGURE=false bash \
    && /root/.local/bin/goose --version
# Node 22 through nvm v0.40.2, then OpenCode 1.19.6, as in
# experiments/qualification/A7.json.
RUN bash -c 'set -euo pipefail; curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.2/install.sh | env -u NODE_VERSION bash && export NVM_DIR="$HOME/.nvm" && . "$NVM_DIR/nvm.sh" && nvm install 22 && nvm alias default 22 && npm i -g opencode-ai@1.19.6 && opencode --version && node --version'
