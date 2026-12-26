# Agent image of one task: the pinned benchmark image and the visible files of
# `environment/app/` only, see D42 in docs/03-decisions.md. No test, hidden input,
# expected output, or reference is in the build context of this image.
FROM fin_ts_agents_agents:0.1.0

COPY app/ /app/
RUN mkdir -p /app/solution /app/output
WORKDIR /app
