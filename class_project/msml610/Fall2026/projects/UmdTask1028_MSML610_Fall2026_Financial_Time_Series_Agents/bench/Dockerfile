# Benchmark image: the pinned base of the agent and verifier images of every task,
# and the image of the project tests, see D20 and D24 in docs/03-decisions.md.
# python:3.12-slim (3.12.16-slim-trixie), pinned by its multi-arch index digest.
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Install the exact versions of the lock file, and nothing else.
COPY requirements.txt /tmp/requirements.txt
RUN pip install --require-hashes --no-deps -r /tmp/requirements.txt \
    && rm /tmp/requirements.txt

# The unprivileged user that runs the submitted code.
RUN groupadd --gid 10001 runner \
    && useradd --uid 10001 --gid runner --no-create-home \
        --home-dir /nonexistent --shell /usr/sbin/nologin runner

WORKDIR /app
