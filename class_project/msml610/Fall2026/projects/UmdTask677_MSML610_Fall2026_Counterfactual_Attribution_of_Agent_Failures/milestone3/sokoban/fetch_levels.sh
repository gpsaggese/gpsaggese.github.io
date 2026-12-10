#!/usr/bin/env bash
# Fetch the pinned Boxoban level files into milestone3/sokoban/levels/ and
# check their SHA-256. Source: github.com/google-deepmind/boxoban-levels
# (Apache-2.0), commit 78011d8c86ad423bfb2e1005012393b4c3c24409.
# Usage (from milestone3/): bash sokoban/fetch_levels.sh
set -euo pipefail

COMMIT=78011d8c86ad423bfb2e1005012393b4c3c24409
BASE="https://raw.githubusercontent.com/google-deepmind/boxoban-levels/${COMMIT}"
DEST="$(cd "$(dirname "$0")" && pwd)/levels"

# path sha256
FILES="
medium/train/000.txt b44e6dac95d03c0f29158252eafe7b1d97a3f3b447743a23617efa66e735167b
"

echo "$FILES" | while read -r path sum; do
  [ -z "$path" ] && continue
  mkdir -p "$DEST/$(dirname "$path")"
  if [ ! -f "$DEST/$path" ]; then
    curl -fsSL --max-time 60 -o "$DEST/$path" "$BASE/$path"
  fi
  echo "$sum  $DEST/$path" | shasum -a 256 -c -
done
