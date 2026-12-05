"""
Spec of the toy case of the Harbor pilot: daily simple returns of one price path.

The toy case reuses the id `FTS-01A`, since the shared types accept only the 12
case ids, but it is not the benchmark case `cases/fts_01a/`: its dir and modules
use the prefix `toy_fts_01a`, so that they never shadow the modules of the real
case. The builder takes the prefix with `--case_name toy_fts_01a` and names the
task `toy`; `harbor/pilot/make_toy_data.sh` writes the data.

Import as:

import toy_fts_01a_spec as tofsp
"""

import fin_ts_agents_types as fitatype

SPEC = fitatype.CaseSpec(
    case_id="FTS-01A",
    family_id="FTS-01",
    title="Toy daily simple returns",
    input_files=("prices.csv",),
    outputs=(
        fitatype.OutputSpec(
            file="returns.csv",
            columns={"date": "date", "simple_return": "float"},
            rows="same_as:prices.csv",
            sort_by=("date",),
            nullable=("simple_return",),
            tolerances={
                "simple_return": fitatype.Tolerance(rtol=1e-9, atol=1e-12)
            },
        ),
    ),
    visible_params={"n_sessions": 20},
    hidden_variants=(
        fitatype.VariantSpec(
            variant_no=1,
            params={"n_sessions": 30},
            edge_cases=("first_row",),
            structural_change="longer series",
        ),
    ),
    edge_cases=("first_row",),
)
