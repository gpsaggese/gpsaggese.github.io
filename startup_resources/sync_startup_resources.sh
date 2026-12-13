#!/usr/bin/env bash
# """
# Sync the CSV files in `startup_resources/startup_resources/` with the tabs of
# the Google Sheet "GP's Startup Network".
#
# The options are passed to `sync_gsheet.py`, e.g.,
# > startup_resources/sync_startup_resources.sh --action compare
# """
set -eu

# Run from the root of the repo, so that the script works from any dir.
cd "$(dirname "$0")/.."

helpers_root/dev_scripts_helpers/google/sync_gsheet.py \
    --input_file startup_resources/startup_resources/gp_resources.csv \
    --url "https://docs.google.com/spreadsheets/d/1Qa9g-j0NSdStV46W_dc85TMrwywIEPvJAhzV4Ymokb0/edit" \
    --tabname _ALL_ \
    "$@"
