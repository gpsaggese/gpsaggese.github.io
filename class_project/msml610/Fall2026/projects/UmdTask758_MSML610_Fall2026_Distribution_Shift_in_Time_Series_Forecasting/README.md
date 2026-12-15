# Distribution Shift in Time Series Forecasting

How much do forecasting models degrade when a time series changes, how fast do
they recover, and can their own errors warn us?

- Issue: gpsaggese/gpsaggese.github.io#758
- Team (Group 23): Salman Farcy, Aditi Katale, Atharva Honrao

## TL;DR

A forecasting model keeps giving numbers after the world changes, but they may be
wrong. We changed 56 series on purpose, in four ways, and measured seven models,
three of which are pretrained foundation models.

| Question | Answer |
| :--- | :--- |
| Is the degradation predictable across datasets? | Mostly no: at most one case of seven passes at any severity |
| Are foundation models more robust? | Under a change of scale, yes as a group at every severity, but not significantly against ARIMA and not on finance: normalizing the input explains the recovery. Under concept drift the families are equivalent at mild shifts; at the strongest one foundation models degrade less, because of the energy data. Three domains are too few to generalize |
| Can alarms come before the error visibly rises? | No: at the same false-alarm rate, no detector beats a rolling error |
| Choose by robustness, retrain on alarms? | Choosing by robustness helps only for strong shifts, mostly changes of scale; alarms save 85% of the retrains, but the error is 7.7% larger than with a schedule, and only ARIMA keeps its accuracy |

The main tables use the strongest shift (severity 1), a choice made after the
design; `report/report.md` gives all the severities.

![Degradation](results/figures/heatmap.png)

## Quick start

- From this directory, build the image and start Jupyter:
  ```bash
  > ./docker_build.sh
  > ./docker_jupyter.sh
  ```
- Run the notebooks in this order:
  - [`tsshift.API.ipynb`](tsshift.API.ipynb): how to use the tools, on one synthetic
    series (about 1 minute, and downloads Chronos-Bolt)
  - [`tsshift.example.ipynb`](tsshift.example.ipynb): the full study, from the stored
    tables (seconds)
- `requirements.txt` is specific to this project, since Moirai forces versions of
  numpy, scipy, and torch that the other packages must match. `Dockerfile` is the
  one of the template
- On Linux x86_64 (not on Apple Silicon) torch also installs its CUDA libraries
  (`nvidia-*` in `requirements.txt`), so the image is much larger there; no GPU is
  needed

## Dashboard

- Replay a stream and see when each detector alarms (`dashboard_app.py`)
- A fresh clone has no stored forecasts, so the dashboard uses the demo files in
  `results/demo`: one-step forecasts of ARIMA and Chronos-Bolt on the synthetic
  data (`python -m experiments.make_demo`). After `run_backtest` it uses all the
  models and datasets
- The error after the shift in the dashboard is not adjusted for the change of
  scale, and the thresholds use at most 30 other series (30 of 59 for synthetic
  data, while the analysis uses all), so the alarms can differ a little from the
  report
- In Docker, `docker_bash.sh` publishes port 8501:
  ```bash
  > ./docker_bash.sh
  > cd /git_root/class_project/msml610/Fall2026/projects/UmdTask758_MSML610_Fall2026_Distribution_Shift_in_Time_Series_Forecasting
  > streamlit run dashboard_app.py --server.address 0.0.0.0
  ```
- Then open http://localhost:8501

## Reproduce all the results

- The whole study takes several hours on a laptop without GPU, depending on the
  hardware. A full run from scratch, with the data already downloaded, took about 7
  hours on a 10-core laptop that was also running other jobs and slept for part of
  the time; the steps added later (`run_concept_variance`, the matched retraining,
  and `run_checks`) take more:
  ```bash
  > ./experiments/run_all.sh
  ```
- `run_all.sh` is a short shell script that calls the Python modules in
  `experiments/` in order; every step is Python and can be run alone
- Finished steps are skipped. Data and forecasts are not in the repo
- Yahoo Finance and EIA revise their data, so a new download may change some
  digits

| Result | Computed by | Files in `results/tables` |
| :--- | :--- | :--- |
| Data quality | `experiments.download_data` | `data_quality_*` |
| Accuracy and degradation | `experiments.run_backtest`, `run_analysis` | `clean_accuracy`, `degradation`, `recovery_*` |
| Question 1 | `run_analysis` | `q1_*` |
| Question 2 | `run_analysis`, `run_units` | `q2_*`, `normalization_ablation*`, `units` |
| Question 3 | `run_analysis` | `q3_*` |
| Question 4 | `run_analysis`, `run_retrain` | `q4a_*`, `q4b_*`, `retrain_runs` |
| Real events | `run_events` | `events*` |
| Context length | `run_context` | `context_*` |
| Other shift dates | `run_backtest --tag old`, `--tag spring` | `*_old`, `*_spring`, `q1_cells`, `q2_cells` |
| Severities, horizons, RMSE, pre-set rule, datasets | `run_sensitivity` | `q2_grid`, `q2_preset_rule`, `q2_by_dataset`, `q2_without_swpp`, `q1_by_severity`, `q4a_by_severity`, `concept_by_horizon`, `q3_false_alarms_by_dataset` |
| Concept shift with the variance kept | `run_concept_variance` | `concept_shift_properties`, `q2_concept_var*`, `degradation_concept_var` |
| Alarm calibrated like the retraining | `run_retrain --calibration matched`, `run_analysis` | `retrain_runs_matched`, `q4b_alarm_rates` |
| Checks of data and models | `run_checks` | `energy_raw_extremes`, `energy_revisions`, `repeated_values`, `label_target_error`, `esn_seeds`, `sine_check`, `detector_streams_ours` |
| DDM and ADWIN versus `river` | `compare_river.py`, in an environment with `river` (not in `requirements.txt`) | `detector_agreement_river` |
| Demo forecasts of the dashboard | `make_demo` | `results/demo/*.npz` |

## Files

- `tsshift_utils.py`: functions used by the notebooks
- `tsshift/`: the logic
  - `config.py`: all the parameters and the thresholds of the hypotheses
  - `data.py`: download and cleaning
  - `shifts.py`: the shifts, the oracle error, and the windows
  - `models.py`: seven models with `fit()` and `predict()`, and two scaled ones for
    the ablation
  - `backtest.py`: forecasts of all the series, with a cache
  - `detect.py`: KS, Wasserstein, ADWIN, DDM, and their calibration
  - `retrain.py`: retraining policies
  - `analysis.py`, `plots.py`: the answers and the figures
- `experiments/`: one script for each experiment
- `test/`: unit tests, to run with `pytest`. `test_report.py` checks the numbers of the
  report and of this file against the tables. `pytest.ini` skips the test of the
  course template (`test/test_docker_template.py`), which needs Docker and the
  course helpers
- `report/report.md`: method, results, and limitations
- `paper/paper.pdf`: the paper, built from the LaTeX files in `paper/`
- `blog/draft.Distribution_Shift_in_Time_Series_Forecasting.md`: the blog, a short
  summary of the results for a general reader
- `progress.md`: log of the decisions; the hypotheses were written in it on Dec 2,
  before the final runs (the log was put under version control only after the
  results, so this order can't be checked in the history)

## API

```python
import tsshift_utils as utils

task = utils.synthetic_task(seed=8)
twin = utils.forecast_task(task, "snaive")
shifted = utils.forecast_task(task, "snaive", shift="covariate", severity=1.0)
utils.summarize_phases(shifted, twin, ratio=2.0)
utils.detector_scores(shifted)
```

## Design decisions

- **Twins**: each shifted series is compared with the same series without shift,
  on the same dates, so that seasons do not look like damage
- **Only past values build the shifts**: a first version used a centered mean, which
  leaks the future; a test now checks it
- **Adjusted degradation**: doubling a series doubles the error of a perfect
  model, so we divide by how much harder the problem is
- **Test period after the release of the models**: they can't have seen it
- **Same 128 past values for all the models**, and classical models fit once
- **Detectors at the same false-alarm rate**: a detector that always alarms is
  always early
- **EIA instead of Kaggle energy data**: the same topic, and it reaches 2026
- **UCR and M4 are not used**: UCR is for classification, and M4 is in the
  pretraining of the models
- **ADWIN and DDM are implemented here**, to have a score to calibrate
- **Files instead of a database**: one writer and only analytical reads

## Changelog

- 2026-12-03: First version
