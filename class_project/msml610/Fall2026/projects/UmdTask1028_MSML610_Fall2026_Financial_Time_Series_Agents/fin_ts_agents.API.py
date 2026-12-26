# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Benchmarking Data Science Agents on Financial Time-Series Data: API
#
# - MSML610 Fall 2026 research project, issue
#   [gpsaggese/gpsaggese.github.io#1028](https://github.com/gpsaggese/gpsaggese.github.io/issues/1028)
# - **Motivation**: autonomous coding agents are used for data science, but
#   financial time series hide traps that a plausible script can miss: the
#   first return of a series, a missing trading session, a look-ahead feature, a
#   shuffled train/test split, a population instead of a sample variance
# - **Objective**: measure, under strict and reproducible grading, whether agent
#   frameworks driven by a local model solve such tasks, and where they fail
# - **Scope**: 8 tasks on synthetic single-asset price series; 3 agent frameworks
#   (Goose, OpenCode, OpenHands) on the same local model, `qwen3:8b`; every run
#   isolated in Harbor and graded by a networkless verifier
# - This notebook shows how the benchmark works, on its own modules:
#   - The data generator, the task specs, the references, the format checker, the
#     comparator, and the metric definitions
#   - The committed records of Experiment 2
# - It runs no agent, no model, and no Harbor job, and never runs a saved agent
#   submission; it writes only to temporary dirs
# - The results are in `fin_ts_agents.example.ipynb`

# %%
# %load_ext autoreload
# %autoreload 2

import logging
import tempfile

import fin_ts_agents_utils as utils

# %%
import helpers.hnotebook as hnotebook

# Initialize notebook configuration and logging.
hnotebook.config_notebook()
_LOG = logging.getLogger(__name__)
utils.init_loggers(_LOG)

# Convert `display` into `print()` when running outside IPython.
try:
    from IPython.display import display
except ImportError:
    display = print  # type: ignore

# %% [markdown]
# ## Benchmark Overview
#
# - **What problem it solves**: a strict, reproducible test of whether an agent
#   computes a financial quantity correctly, with the conventions stated in the
#   task and checked on hidden inputs
# - **Key abstraction**: a task is a Harbor bundle: an instruction, the visible
#   input, an output contract, and a verifier with hidden variants
# - **Mental model**:
#
# | Object | Role | Where |
# | :-- | :-- | :-- |
# | Master seed | Generates every input, visible and hidden | `experiments/exp2_release/master_seed.txt` |
# | Case spec | Inputs, outputs, parameters, tolerances | `cases/fts_*/fts_*_spec.py` |
# | Reference and check | Two independent computations of the expected output | `cases/fts_*/` |
# | Negatives | Deliberately wrong solutions the tests must reject | `cases/fts_*/negatives/` |
# | Verifier | Tests `T1` to `T6`, strict reward 1 only if all pass | `cases/fts_*/fts_*_verifier.py` |
# | Diagnostics | 13 metrics and failure labels; never change a reward | `fin_ts_agents_diagnostics.py` |

# %% [markdown]
# # Part 1: Benchmark Architecture

# %% [markdown]
# ## Cell 1.1: The Pipeline
#
# - A run goes through 8 stages, from the seed to the released evidence
# - The column `found` checks that the first file of each stage is in this dir

# %%
# List the stages of the benchmark and the files that implement them.
display(utils.api_cell1_1_get_architecture())

# %% [markdown]
# - Stages 1 to 3 and 6 to 8 run without any model
# - Stage 5, the agent, ran only during the experiments; this notebook uses its
#   saved records

# %% [markdown]
# # Part 2: Environment

# %% [markdown]
# ## Cell 2.1: Package Versions
#
# - The notebook needs only `numpy`, `pandas`, and `matplotlib`, which the course
#   Docker image already has, and the modules of this dir
# - Byte-identical regeneration of the data needs the package versions that
#   built the frozen bundles

# %%
# Compare the versions of this kernel with those of the frozen artifacts.
display(utils.api_cell2_1_get_environment())

# %% [markdown]
# # Part 3: Synthetic Financial Data

# %% [markdown]
# - **Why synthetic**: every expected value is known exactly, edge cases are
#   planted on purpose, and hidden variants are cheap to make
# - No lawful, zero-cost, programmatic source of historical prices was found for
#   this project (`D89`), so synthetic data is the final scope
# - **Seed management**: one benchmark-only master seed drives every random
#   stream; the stream of a case variant is `(master_seed, case number, variant
#   number)`, so each variant is independent and reproducible
# - **Visible and hidden variants**: the agent sees only the visible input; the
#   verifier also grades the code on hidden variants with a different seed and a
#   different structure, so a script that hard-codes the visible answer fails

# %% [markdown]
# ## Cell 3.1: The Benchmark Seed

# %%
# Read the released benchmark-only seed of Experiment 2.
master_seed = utils.api_cell3_1_read_release_seed()
print("master_seed digits:", len(str(master_seed)))

# %% [markdown]
# ## Cell 3.2: Generate the Inputs of the 8 Tasks
#
# - The project generator writes the visible and hidden inputs of each case into
#   a temporary dir, outside the project

# %%
# Generate the inputs of the 8 cases from the seed.
data_dir = tempfile.mkdtemp(prefix="fts_data_")
variants = utils.api_cell3_2_generate_data(data_dir, master_seed)
display(variants)

# %% [markdown]
# ## Cell 3.3: Compare With the Frozen Bundles
#
# - Each generated file is compared with its sha256 in the frozen task bundles
#   of the trials, `experiments/exp2_release/task_hashes.json`

# %%
# Compare every generated input file with its frozen hash.
comparison = utils.api_cell3_3_compare_with_frozen(data_dir)
print(
    "files equal to the frozen bundles:",
    int(comparison["matches frozen"].sum()),
    "of",
    len(comparison),
)
display(comparison.head(6))

# %% [markdown]
# ## Cell 3.4: An Example Dataset
#
# - The visible input of `FTS-01A`: 260 sessions of one synthetic asset, with
#   a planted jump of about 15%

# %%
# Load the visible prices of FTS-01A.
prices = utils.api_cell3_4_load_prices(data_dir, "FTS-01A")
display(prices.head())

# %%
# Summarize the price series and its daily simple returns.
display(utils.api_cell3_4_describe_prices(prices))

# %% [markdown]
# ## Cell 3.5: Visible and Hidden Variants
#
# - `FTS-01A` hides a 400-session variant with a 30% drawdown instead of a jump;
#   `FTS-09A` has 2 hidden variants

# %%
# Plot the variants of FTS-01A.
utils.api_cell3_5_plot_variants(data_dir, "FTS-01A")

# %%
# Plot the variants of FTS-09A.
utils.api_cell3_5_plot_variants(data_dir, "FTS-09A")

# %% [markdown]
# ## Cell 3.6: Deterministic Generation
#
# - Generating again from the same seed gives the same bytes

# %%
# Generate the data again into another dir and compare every file.
other_dir = tempfile.mkdtemp(prefix="fts_data_again_")
n_files, n_same = utils.api_cell3_6_check_determinism(
    data_dir, other_dir, master_seed
)
print("identical files:", n_same, "of", n_files)

# %% [markdown]
# # Part 4: The Eight Tasks

# %% [markdown]
# ## Cell 4.1: Task Specifications
#
# - `FTS-01A` daily returns: one simple return per session; the first is empty
# - `FTS-01B` compounded returns: sort the shuffled rows by date first, then
#   compound
# - `FTS-02A` missing trading sessions: find the calendar sessions without a
#   price; never fill a gap, so the return after a gap is empty
# - `FTS-03A` rolling annualized volatility: sample standard deviation over a
#   window of returns, times the square root of 252
# - `FTS-04A` leakage-free features: lagged returns and past-only moving
#   averages for the target `r_t`
# - `FTS-05A` chronological regression evaluation: sort, split by date, scale on
#   the training rows only, fit a ridge model and a mean baseline
# - `FTS-07A` exploratory data analysis: remove duplicates, keep missing closes,
#   and report statistics and extreme returns
# - `FTS-09A` risk and drawdowns: wealth, drawdown, annualized return and
#   volatility, Sharpe ratio, maximum drawdown, VaR, expected shortfall

# %%
# Show the frozen spec of each task.
display(utils.get_task_table())

# %% [markdown]
# ## Cell 4.2: An Output Contract
#
# - The contract fixes the file names, the columns and their types, the rows,
#   the sort order, and the fields that may be empty; the format checker reads
#   it, and so does the verifier
# - The tolerances apply to the float columns only; dates, row sets, and empty
#   fields compare exactly

# %%
# Show the contract and the tolerances of FTS-01A.
contract, tolerances = utils.api_cell4_2_get_contract("FTS-01A")
display(contract)
display(tolerances)

# %% [markdown]
# # Part 5: Mathematical Definitions
#
# - The formulas below follow the frozen specs of the cases; $P_t$ is the close
#   of session $t$, rows sorted by date, and $A = 252$ sessions per year
# - **Simple return** (`FTS-01A`): $r_t = \dfrac{P_t}{P_{t-1}} - 1$, empty for
#   the first session
# - **Compounded return** (`FTS-01B`):
#   $R_t = \prod_{i \le t} (1 + r_i) - 1 = \dfrac{P_t}{P_0} - 1$, with $R_0 = 0$
# - **Return across a missing session** (`FTS-02A`): $t - 1$ is the previous
#   calendar session; $r_t$ is empty if $P_t$ or $P_{t-1}$ is missing
# - **Rolling volatility** (`FTS-03A`), window $w$:
#   $\sigma_t = \sqrt{A} \cdot \sqrt{\dfrac{1}{w - 1} \sum_{i = t - w + 1}^{t}
#   (r_i - \bar r_t)^2}$, empty until $w$ returns exist
# - **Annualization**: a volatility scales with $\sqrt{A}$; the annualized
#   return of `FTS-09A` is geometric, $(P_N / P_0)^{A / N} - 1$
# - **Lagged features** (`FTS-04A`): $\text{ret\_lag}_k(t) = r_{t - k}$ and
#   $\text{ret\_ma}_w(t) = \dfrac{1}{w} \sum_{i = 1}^{w} r_{t - i}$, for the
#   target $r_t$: only data before $t$
# - **Chronological split** (`FTS-05A`): sort by date; the first
#   $n_{\text{train}} = \lfloor f \cdot n \rfloor$ rows train, the rest test;
#   standardize with the mean and the population standard deviation of the
#   training rows only
# - **Ridge regression**:
#   $\min_{\beta_0, \beta} \sum_{i \in \text{train}} (y_i - \beta_0 -
#   x_i^\top \beta)^2 + \alpha \sum_j \beta_j^2$, with an unpenalized intercept
# - **Training-mean baseline**: $\hat y = \bar y_{\text{train}}$
# - **Errors** over the $m$ test rows:
#   $\text{MAE} = \dfrac{1}{m} \sum |y_i - \hat y_i|$ and
#   $\text{MSE} = \dfrac{1}{m} \sum (y_i - \hat y_i)^2$
# - **Drawdown** (`FTS-09A`): wealth $W_t = P_t / P_0$, drawdown
#   $D_t = \dfrac{W_t}{\max_{s \le t} W_s} - 1$, maximum drawdown $\min_t D_t$
# - **Risk measures**: with the returns sorted ascending
#   $r_{(1)} \le \dots \le r_{(N)}$ and $k = \lceil N \alpha \rceil$,
#   $\text{VaR} = -r_{(k)}$ and
#   $\text{ES} = -\dfrac{1}{k} \sum_{i = 1}^{k} r_{(i)}$; the Sharpe ratio is
#   $\sqrt{A} \cdot \overline{(r_t - r_f)} / s$, with $r_f$ the annual rate
#   over $A$ and $s$ the sample standard deviation
# - **EDA moments** (`FTS-07A`): the sample skewness
#   $G_1 = \dfrac{\sqrt{n (n - 1)}}{n - 2} \dfrac{m_3}{m_2^{3/2}}$ and the excess
#   kurtosis $G_2 = \dfrac{n - 1}{(n - 2)(n - 3)} \left((n + 1) g_2 + 6\right)$,
#   with $g_2 = m_4 / m_2^2 - 3$

# %% [markdown]
# ## Cell 5.1: Simple Returns
#
# - The reference of `FTS-01A` against the formula computed by hand

# %%
# Run the FTS-01A reference and compare it with the formula.
display(utils.api_cell5_1_simple_returns(data_dir))

# %% [markdown]
# ## Cell 5.2: Rolling Annualized Volatility
#
# - The visible input of `FTS-03A` has a volatility regime change in the middle

# %%
# Run the FTS-03A reference and show the rows around the first defined value.
display(utils.api_cell5_2_rolling_volatility(data_dir))

# %% [markdown]
# ## Cell 5.3: Chronological Ridge Evaluation
#
# - The features of `FTS-05A` trend over time, so a shuffled split or a scaler
#   fitted on all rows changes the predictions

# %%
# Run the FTS-05A reference: the split, the ridge model, and the baseline.
display(utils.api_cell5_3_ridge_evaluation(data_dir))

# %% [markdown]
# ## Cell 5.4: Drawdowns and Risk Measures

# %%
# Run the FTS-09A reference on its visible input.
display(utils.api_cell5_4_risk_metrics(data_dir))

# %% [markdown]
# # Part 6: Agent Configurations

# %% [markdown]
# ## Cell 6.1: The 3 Frozen Configurations of Experiment 2
#
# - **Shared**: the model `qwen3:8b` (Q4_K_M) on a dedicated local Ollama server
#   with a 16,384-token context, thinking off, the Modelfile sampling defaults,
#   and no seed
# - **Harbor 0.27.0** builds each trial: a fresh agent container on an internal
#   network whose only exit is a relay to the local model, and a separate
#   verifier container with no network
# - **Limits**: 600 s of agent time, 600 s of verifier time; artifact volumes on
#   tmpfs (64 MB, 16,384 entries); grader caps of 50 MB and 10,000 entries
# - **Different**: the framework, its system prompt, its tools, its stop rule,
#   and its output limit, so no difference is attributed to the framework alone

# %%
# Show the frozen configurations from their records.
display(utils.get_agent_configs())

# %% [markdown]
# # Part 7: Verification Methodology
#
# - Each case has a **reference** and an **independent check**, written apart;
#   the expected outputs exist only if the 2 agree within the tolerance
# - Each case has **negatives**: deliberately wrong solutions that the tests must
#   reject, e.g., log returns instead of simple returns
# - The verifier runs tests `T1` (submission), `T2` (format), `T3` (values),
#   `T4` (re-run of the final script), `T5` (hidden variants), and `T6`
#   (financial, temporal, and data-quality checks)
# - **Strict binary grading**: the reward is 1 only if every test passes
# - Below, the format checker and the diagnostic comparator of the project grade
#   the reference, the check, and the negatives of `FTS-01A` on the visible
#   input; the formal tests run only in the verifier container

# %% [markdown]
# ## Cell 7.1: Reference, Independent Check, and Negatives
#
# - These are trusted project scripts, not agent submissions

# %%
# Run the reference, the check, and the negatives of FTS-01A.
script_dir = tempfile.mkdtemp(prefix="fts_scripts_")
outputs = utils.api_cell7_1_run_case_scripts(data_dir, script_dir)
print("solutions run:", list(outputs))

# %% [markdown]
# ## Cell 7.2: The Reference Reproduces the Frozen Expected Output

# %%
# Compare the reference output with the frozen expected output.
display(utils.api_cell7_2_compare_reference_with_frozen(outputs))

# %% [markdown]
# ## Cell 7.3: A Successful and an Unsuccessful Validation
#
# - A solution passes only if its format is right, every value matches within
#   the tolerance, and every undefined value stays empty

# %%
# Check the format and the values of every solution.
display(utils.api_cell7_3_validate_outputs(data_dir, outputs))

# %% [markdown]
# - The independent check passes, like the reference
# - Each negative fails: a dropped row breaks the format, a zero first row
#   replaces an undefined value, and log, forward, and percent returns change
#   the values

# %% [markdown]
# ## Cell 7.4: Strict Binary Grading
#
# - The reward of a trial is recomputed from its saved per-test outcomes: 1 only
#   if all tests pass

# %%
# Recompute the reward of 2 passing trials and 1 failing trial.
display(
    utils.get_group_table(
        ["x2.fts03a.A8b.a1", "x2.fts01b.A7i16.a2", "x2.fts01a.A8b.a1"]
    )
)

# %% [markdown]
# - `x2.fts01a.A8b.a1` passed 4 of 9 tests and gets 0: there is no partial
#   credit; partial correctness is measured by the diagnostics instead

# %% [markdown]
# # Part 8: Evaluation Metrics

# %% [markdown]
# ## Cell 8.1: The 13 Metrics
#
# - Each metric has a numerator and an eligible denominator; a metric that needs
#   evidence a trial lacks is unassessable for it, and its coverage shows how
#   many trials it describes
# - Only the verified task success is the outcome; the other 12 are diagnostics

# %%
# Show the definition, numerator, denominator, eligibility, and limits.
display(utils.api_cell8_1_get_metric_definitions())

# %% [markdown]
# # Part 9: Reading the Saved Results

# %% [markdown]
# ## Cell 9.1: A Saved Trial Record
#
# - `experiments/exp2_trials/results.json` holds one record per trial; here the
#   OpenCode trial on `FTS-01B` that passed after reaching the time limit

# %%
# Show the main fields of one trial record.
display(utils.get_trial("x2.fts01b.A7i16.a2"))

# %% [markdown]
# ## Cell 9.2: A Metric With Its Denominator
#
# - `experiments/exp2_trials/metrics.json` keeps the counts of each metric:
#   execution success is over the trials that submitted a script

# %%
# Show the execution success per framework, with its coverage.
display(utils.api_cell9_2_get_metric("execution_success_rate"))

# %% [markdown]
# ## Cell 9.3: A Saved Submission, Read as Text
#
# - The release stores each submitted Python source as `<name>.txt`: it is read
#   here, never run

# %%
# List the files of a saved submission and check their hashes.
display(utils.api_cell9_3_get_submission("x2.fts01b.A7i16.a2"))

# %%
# Read the first lines of the saved script as text.
print(utils.api_cell9_3_read_source("x2.fts01b.A7i16.a2"))

# %% [markdown]
# ## Cell 9.4: Links, Exclusions, and Empty Submissions

# %%
# Show the link, the excluded dirs, and the empty submissions.
display(utils.api_cell9_4_get_special_records())

# %% [markdown]
# # Part 10: Reproducibility
#
# - **Regenerate the benchmark**: Part 3 regenerated the inputs; the full task
#   bundles are rebuilt in the benchmark image with the commands of
#   `experiments/exp2_release/README.md`, section "Rebuild the 8 Tasks", and
#   checked against the 8 frozen task hashes
# - **Inspect the saved submissions**: `experiments/exp2_release/submissions/`
#   and its manifest (Part 9)
# - **Reproduce the grades**: `experiments/exp2_release/regrade.sh` regrades the
#   48 saved submissions with Harbor's oracle agent and the frozen verifier, with
#   no model; done on the project's Mac, 48 of 48 equal
# - **Reproduce the metrics**: `fin_ts_agents.example.ipynb` recomputes them from
#   the committed records; `fin_ts_agents_exp2_metrics.py` of the release does
#   it from a regrade
# - **Limits**: the original agent trials cannot be reproduced (unseeded
#   sampling); no clean machine and no Linux host were tested; the runtimes,
#   timeouts, and tool-call records come from the original runs

# %% [markdown]
# ## Summary
#
# - The benchmark is a pipeline of plain Python modules around Harbor: a seed, a
#   spec per task, 2 independent computations of the answer, negatives that must
#   fail, and a strict verifier
# - The inputs regenerate from the released seed byte for byte, and the
#   reference reproduces the frozen expected output
# - A wrong convention, e.g., a zero instead of an empty first return, is
#   caught even when every defined value matches
# - The saved records keep every count with its denominator, so each metric can
#   be read with its coverage
