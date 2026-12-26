#!/bin/bash
# """
# Oracle of one task: Harbor uploads `solution/` to /solution and runs this script
# in the agent container. It installs the files of /solution, except this script,
# as the submission in /app/solution and runs solve.py on the visible input.
# """
set -euo pipefail

# Install the submission.
mkdir -p /app/solution /app/output
find /solution -mindepth 1 -maxdepth 1 ! -name solve.sh \
    -exec cp -R {} /app/solution/ \;
# Write the outputs on the visible input.
python /app/solution/solve.py --input_dir /app/input --output_dir /app/output
