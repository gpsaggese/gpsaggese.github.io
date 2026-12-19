#!/bin/sh
# Put the two cache files the build replays (llm.sqlite, embeddings.sqlite) into /app/.cache.
#
# They hold the recorded OpenAI answers and embeddings, so the image can be built WITHOUT an API
# key and still give the same result. They are too big for git (about 65 MB), so they come either
#   1. from docker/adrqa-seed.tar.gz, if you put the file there before `docker build`, or
#   2. from SEED_URL (a build argument), checked against SEED_SHA256 when that is set.
set -eu

OUT=/app/.cache
LOCAL=/docker/adrqa-seed.tar.gz

mkdir -p "$OUT"
if [ -f "$LOCAL" ]; then
    FILE="$LOCAL"
    echo "seed: using docker/adrqa-seed.tar.gz"
elif [ -n "${SEED_URL:-}" ]; then
    FILE=/tmp/adrqa-seed.tar.gz
    echo "seed: downloading $SEED_URL"
    curl -fL --retry 3 --retry-delay 2 -o "$FILE" "$SEED_URL"
else
    cat >&2 <<'MSG'
ERROR: the seed caches (llm.sqlite, embeddings.sqlite) were not provided.
Do one of these, then build again:
  - download adrqa-seed.tar.gz (link in README, section "Docker") into docker/
  - docker build -f Dockerfile.adrqa --build-arg SEED_URL=<link> --build-arg SEED_SHA256=<sha256> -t adrqa .
MSG
    exit 1
fi

if [ -n "${SEED_SHA256:-}" ]; then
    echo "${SEED_SHA256}  ${FILE}" | sha256sum -c -
else
    echo "seed: SEED_SHA256 not set, skipping the checksum"
fi

tar -xzf "$FILE" -C "$OUT"
for f in llm.sqlite embeddings.sqlite; do
    test -s "$OUT/$f" || { echo "ERROR: $f missing from the seed archive" >&2; exit 1; }
done
echo "seed: ok"
