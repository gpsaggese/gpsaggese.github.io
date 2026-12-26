# Oil supply news and airline stock returns

DoWhy Project 3 · MSML610 · Group 30

Haneesh Kilaru, Anuj Kittur, and Manish Patil

We study how unexpected news about future oil supply affects airline stocks.
The treatment is Känzig's published monthly oil supply news shock. The primary
outcome is the return on a portfolio rebalanced monthly to equal weights in
Delta, United, and Southwest. DoWhy makes the identification assumptions
explicit; time-series intervals and robustness checks show how uncertain and
sensitive the estimated response is.

## Where to start

Haneesh prepared the data and reproduction workflow, Anuj implemented the
causal estimates and synthetic validation, and Manish added the inference
and robustness checks.

Start with the [Yahoo Finance replication](#start-with-the-yahoo-finance-replication)
to reproduce the airline results using publicly viewable prices. The API
notebook provides a synthetic example with a known effect.

We're following Group 30's oil-and-airlines topic in
[course issue #1043](https://github.com/gpsaggese/gpsaggese.github.io/issues/1043).
The [merged starter PR #1044](https://github.com/gpsaggese/gpsaggese.github.io/pull/1044)
was an earlier checkpoint; the final course submission is separate.

## Set up the workspace

Use your own GitHub account to clone the private team repository:

```bash
git clone git@github.com:hkilaru09/msml610-group30-dowhy-project3.git
cd msml610-group30-dowhy-project3
```

Docker Desktop or Docker Engine must be running. The helpers use this project's
own directory and do not require a separate course checkout. Build the image
and start Jupyter:

```bash
./docker_build.sh
./docker_jupyter.sh
```

Open the token URL printed by Jupyter. The port is bound to `127.0.0.1`, and
Jupyter's normal authentication stays enabled. To use another port, run
`./docker_jupyter.sh -p 8889`. Stop the helper with Ctrl+C to remove the container
it started. The default image tag is `group30-dowhy`; set `GROUP30_DOCKER_IMAGE`
consistently for all helpers to use another tag.

The equivalent direct commands are:

```bash
docker build -t group30-dowhy .
docker run --rm -p 127.0.0.1:8888:8888 -v "$PWD:/app" -w /app \
  -e MPLCONFIGDIR=/tmp/matplotlib group30-dowhy bash /app/run_jupyter.sh
```

The analysis dependencies are pinned in `requirements.txt`. Python's base-image
tag and the full Jupyter dependency tree are not locked; the run report records
installed versions so the environment used for a result can be inspected.

| File | Purpose |
| --- | --- |
| [`dowhy_oil.API.ipynb`](dowhy_oil.API.ipynb) | Synthetic known-effect recovery, identification, and DoWhy/OLS comparison. |
| [`dowhy_oil.example.ipynb`](dowhy_oil.example.ipynb) | Data validation, mechanism diagrams, empirical estimates, robustness, and interpretation. |
| [`dowhy_oil_utils.py`](dowhy_oil_utils.py) | Shared data checks, graphs, cumulative outcomes, and estimation. |
| [`dowhy_oil_robustness.py`](dowhy_oil_robustness.py) | Bootstrap intervals, exclusions, timing diagnostics, and hidden-confounding bounds. |
| [`dowhy_oil_temporal.py`](dowhy_oil_temporal.py) | Earlier/later period estimates and direct tests of coefficient changes. |
| [Temporal stability supplement](docs/TEMPORAL_STABILITY.md) | Split protocol, historical period comparisons, and their interpretation. |
| [Data guide](data/README.md) and [data contract](docs/DATA_CONTRACT.md) | Input access, frozen checksums, units, and output schemas. |

## Reproduce the analysis

### Start with the Yahoo Finance replication

The [Yahoo Finance instructions](results/README.md#yahoo-finance-airline-run)
show how to obtain the public oil inputs and the three adjusted stock-price
histories, build the image, and run the analysis offline. This route was
independently reproduced and requires no Tiingo token. It generated a
shock-month estimate of **−1.61 percentage points** with a 90% interval of
**[−3.24, +0.02]**. See the results guide for the longer horizons and the
historical prediction comparison.

### Rebuild the frozen Tiingo reference

The paper's primary figures come from the team's frozen Tiingo reference run.
An exact rerun requires authorized access to the original price snapshots
recorded in the [data guide](data/README.md). Those files were unavailable in
the final audit checkout. Place authorized inputs under `data/raw/` and
investigate any checksum mismatch before changing the manifest. The synthetic
example and unit tests run without market-data access.

From the project root:

```bash
./docker_build.sh
./docker_cmd.sh python -m unittest discover -s tests -v
./docker_cmd.sh python scripts/run_data_pipeline.py
./docker_cmd.sh jupyter nbconvert --to notebook --execute \
  --output-dir=results/generated/notebooks --ExecutePreprocessor.timeout=600 \
  dowhy_oil.API.ipynb dowhy_oil.example.ipynb
```

`docker_cmd.sh` mounts this project at `/app`, uses `/app` as its working
directory, and runs without network access. Command arguments are passed
directly, so a shell expression must be explicit, for example
`./docker_cmd.sh bash -lc 'pwd && ls'`. The helper does not forward API tokens;
use the retrieval commands in the data guide to obtain inputs beforehand.

The pipeline rebuilds 216 consecutive months from January 2008 through December
2025 and verifies the panel against the manifest's reference SHA-256. It writes
source checks, package versions, and descriptive evidence to
`results/generated/data_validation.json`. The empirical notebook then verifies
the panel checksum again, prints the identified same-month estimand, and checks
DoWhy against OLS before exporting the estimates.

The notebook writes `estimates.csv`, `robustness.csv`, `hidden_confounding.csv`,
and `hidden_confounding.png`. Executed notebook copies go under
`results/generated/notebooks/`. These are local, ignored artifacts; see the
[results guide](results/README.md). Without the panel, the empirical notebook
reports that estimation is deferred, which does not count as a completed run.

The empirical notebook also runs the chronological stability supplement. It
writes period estimates, direct coefficient changes, a figure, and a run record
under `results/generated/temporal/`. The run record includes hashes of the
analysis code, notebook, and README. To generate only this supplement after
building the panel, run:

```bash
./docker_cmd.sh python scripts/run_temporal_stability.py
```

Every helper supports `--help`. Pass build options such as `--no-cache`
after `./docker_build.sh --`.

## What the frozen Tiingo reference shows

For the frozen panel, the full-sample portfolio estimates are -1.611, -1.309,
and -0.973 percentage points per +1 shock SD at horizons 0, 1, and 3. Each
horizon compounds the shock month's return through that horizon, inclusive.
All three baseline 90% HAC intervals contain zero. The estimates point in the
fuel-cost hypothesis's negative direction, with substantial uncertainty about
the size and sign of the effect.

Bootstrap and bandwidth alternatives also include zero. Pandemic and United-
transition exclusions change some interval crossings, and two shifted-shock
placebo intervals exclude zero. The empirical notebook reports those results
alongside the full sample and explains the sensitivity plot. A passing refuter
does not prove exogeneity.

The chronological comparison adds a clearer warning about stability over time.
At horizon 0, the portfolio estimates are:

| Period | Estimate (pp per shock SD) | 90% HAC interval | Months |
| --- | ---: | ---: | ---: |
| Full: 2008–2025 | -1.611 | [-3.239, 0.018] | 216 |
| Earlier: 2008–2019 | -2.764 | [-4.352, -1.177] | 144 |
| Later: 2020–2025 | 1.117 | [-1.704, 3.937] | 72 |

The direct later-minus-earlier change is +3.881 pp, with an unadjusted 90%
interval of [0.704, 7.058]. This suggests a difference in the same-month fitted
relationship across the chosen periods. It does not establish a positive effect
in the later period: that period's own interval includes zero. Changes at
horizons 1 and 3 have wide intervals that include zero; this does not demonstrate
that the longer-horizon effects are stable.

The split is exploratory because we had already inspected the full dataset.
It keeps the original shock scale and removes cumulative-return windows that
cross the boundary. There are 12 period-change comparisons, with no multiplicity
adjustment. This is retrospective stability analysis, not an untouched forecast
validation or a trading backtest. The [supplement](docs/TEMPORAL_STABILITY.md)
reports every comparison and explains the methods.

Our final conclusion is a negative but imprecisely estimated full-sample
portfolio response, with exploratory evidence that the same-month relationship
differs across periods. The later-period effect remains uncertain. Taken
together, the results do not establish a stable negative causal effect across
2008–2025 or a forecasting or trading signal. Causal interpretation remains
conditional on the published shock's identification and the absence of
unmeasured common causes of the shock and airline returns.

## Sharing work and final submission

Review each other's changes before merging them into the private repository's
`main`. Update the data contract and affected code together if a shared column,
unit, or function changes. Keep API tokens, downloaded market data, and generated
results out of Git, and keep figures and written claims tied to a verified run.

- [Research paper](paper/paper.tex)
- [Blog summary](blog/oil-supply-shocks-and-airline-returns.md)

Build the paper with `make -C paper` after installing
[Tectonic](https://tectonic-typesetting.github.io/). The PDF is written to
`paper/build/paper.pdf`.

Keep the three team handles in the blog's author list. If the course website
will render the post, confirm with the course staff how to register the handles
in the website's author registry.

The final course submission also requires an accessible 10–20 minute video
and a separate course PR. Place the project files in the assigned course
project directory and link issue #1043. Follow the
[course contribution guide](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/how_to_contribute.md)
and [final submission instructions](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/README.md#final-submission).
