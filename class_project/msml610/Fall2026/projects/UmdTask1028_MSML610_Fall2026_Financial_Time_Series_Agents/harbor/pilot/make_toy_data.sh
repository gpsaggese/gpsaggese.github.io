#!/bin/bash
# """
# Write the data of the toy case of the Harbor pilot, `harbor/pilot/toy_case/data/`.
#
# The project executables find a case by its id, e.g.,
# `cases/fts_01a/fts_01a_spec.py`, while the toy case uses the module prefix
# `toy_fts_01a`, so that it never shadows the real case FTS-01A. The script stages
# the toy modules under the names of the case id in a temp dir, runs the data
# generator and the expected outputs there, and copies the data back under
# `toy_fts_01a/`.
#
# Usage, from the project dir, in the benchmark image as root:
# > docker run --rm --network none -v <GIT_ROOT>:/git_root \
#     -w /git_root/<PROJECT_DIR> fin_ts_agents_bench:0.1.0 \
#     bash harbor/pilot/make_toy_data.sh
# """
set -euo pipefail

TOY_DIR=harbor/pilot/toy_case
STAGE_DIR=$(mktemp -d)

# Stage the toy modules under the names of the case id.
mkdir -p "$STAGE_DIR/cases/fts_01a"
for kind in spec data reference check; do
    cp "$TOY_DIR/cases/toy_fts_01a/toy_fts_01a_$kind.py" \
        "$STAGE_DIR/cases/fts_01a/fts_01a_$kind.py"
done

# Generate the inputs and the expected outputs.
python fin_ts_agents_generate_data.py --cases_dir "$STAGE_DIR/cases" \
    --output_dir "$STAGE_DIR/data" --case_id FTS-01A
python fin_ts_agents_make_expected.py --cases_dir "$STAGE_DIR/cases" \
    --data_dir "$STAGE_DIR/data" --case_id FTS-01A

# Copy the data back under the module prefix of the toy case.
rm -rf "$TOY_DIR/data"
mkdir -p "$TOY_DIR/data"
cp "$STAGE_DIR/data/manifest.json" "$STAGE_DIR/data/expected_gaps.json" \
    "$TOY_DIR/data/"
cp -R "$STAGE_DIR/data/fts_01a" "$TOY_DIR/data/toy_fts_01a"
rm -rf "$STAGE_DIR"
