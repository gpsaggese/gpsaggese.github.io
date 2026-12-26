# Verifier image of one task: the pinned benchmark image and the grading files of
# `tests/`, see D23 and D42 in docs/03-decisions.md. Only root can read /tests and
# /grading; the user `runner` of the benchmark image runs the submitted code.
# /run/lock, i.e., /var/lock, has mode 1777 in the base image: it is the only dir
# of the image where `runner` could write outside the `tmpfs` mounts of
# `tests/docker-compose.yaml` (D53), see harbor/pilot/RELEASE_CHECKS.md.
FROM fin_ts_agents_bench:0.1.0

COPY . /tests/
RUN chown -R root:root /tests \
    && chmod -R u=rwX,go= /tests \
    && chmod 0700 /tests \
    && mkdir -m 0700 /grading \
    && chmod 0755 /run/lock
USER root
WORKDIR /grading
