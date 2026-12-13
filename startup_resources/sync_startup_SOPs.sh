#!/usr/bin/env bash
# """
# Sync the Markdown files in `startup_resources/startup_SOPs/` with the tabs of
# the Google Doc "Startup SOPs".
#
# The options are passed to `sync_gdoc.py`, e.g.,
# > startup_resources/sync_startup_SOPs.sh --action compare
# """
set -eu

# Run from the root of the repo, so that the script works from any dir.
cd "$(dirname "$0")/.."

helpers_root/dev_scripts_helpers/google/sync_gdoc.py \
    --input_file startup_resources/startup_SOPs/startup_SOPs.md \
    --url "https://docs.google.com/document/d/1Po8aH5aku2eMn6JuT3yrqeFfzTUvvASKcKWn3PU4cBY/edit" \
    --tabname _ALL_ \
    "$@"
