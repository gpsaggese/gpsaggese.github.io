# Measuring Human Ability to Predict Events: Skill, Luck, and Selection

DATA605 Fall 2026 research project implementing the proposal in
[`draft.Measure_ability_to_predict_events.md`](../../../../../../research/ideas/draft.Measure_ability_to_predict_events.md).

## Research Question

> How much of an observed human forecasting track record reflects genuine,
> persistent skill versus chance and candidate-pool selection—and how do
> selection-adjusted rankings and cohort aggregation perform out of sample?

## Key Findings

1. **Pure-luck selection creates large illusory skill**: Searching `N = 500`
   equally skilled forecasters over `n = 20` binary events produces an apparent
   **+8.84 Brier-point** gain (`0.0884` on the `0–1` scale) with **100%**
   unadjusted false positives. Studentized question-level pairs bootstrap
   (`max-t`) restores Type-I error to `<= 5%`, while even parametric Bonferroni
   t-tests inflate to `16–17%` at small `n` due to Brier-loss skewness.
2. **Real individual skill exists, but few individuals survive multiple-testing
   correction**: Among unconfounded Year 1 isolated individuals (`Cond 1`,
   `N = 203`), DerSimonian–Laird Empirical Bayes estimates genuine between-person
   skill dispersion (`tau = 0.040`, `I^2 = 69.9%`) and strong out-of-sample
   rank persistence (`Spearman = 0.521`, `95% CI [0.328, 0.680]`, `n = 71`).
   Yet **0 of 203** individuals beat the peer crowd under `max-t` control—and
   calibrated simulations (`tau = 0.015`) show **~250–300 resolved questions**
   are needed for 80% detection power.
3. **Pooling GJP experimental conditions creates a Simpson's paradox**:
   Overall `Y1–3 → Y4` returner persistence is `Spearman = 0.622` (`n = 120`),
   but stratifying by Superforecaster team status (`Cond 5`) collapses
   within-group persistence to **`0.305`** (never Superteam, `n = 55`) and
   **`0.199`** (always Superteam, `n = 48`). Furthermore, Year 4 adds >3,300
   new MOOF participants that dilute the all-forecaster crowd (`0.1509`)
   relative to the Year 4 Superteam crowd (`0.1043`).
4. **Empirical Bayes + aggregation beats picking a single winner**:
   Heteroscedastic Empirical Bayes reduces out-of-sample skill-prediction MSE on
   every chronological split (`-8%` to `-31%` vs. unpooled excess). Picking `#1`
   or `Top-5` individuals consistently loses to the peer crowd under attrition
   and winner's curse, whereas aggregating an **`EB Top-25`** cohort beats the
   isolated-individual peer crowd (`0.1667` vs. `0.1868` in `Cond 1: Y1 → Y2`)
   and matches or slightly edges the full Superteam crowd (`0.1032` vs. `0.1043`
   in `Cond 5: Y2–3 → Y4`).

## Project Layout

- [`forecast_skill_utils.py`](forecast_skill_utils.py): Core module covering
  GJP v1.0 verification & leak-free panel construction, Murphy (1973)
  decomposition, debiased `N_eff`, DerSimonian–Laird Empirical Bayes,
  studentized `max-t` multiple testing, condition-stratified rolling splits,
  and synthetic selection/power simulations.
- [`forecast_skill.API.ipynb`](forecast_skill.API.ipynb) /
  [`forecast_skill.API.py`](forecast_skill.API.py): Self-contained API
  walkthrough on synthetic data (no external data required).
- [`forecast_skill.example.ipynb`](forecast_skill.example.ipynb) /
  [`forecast_skill.example.py`](forecast_skill.example.py): Full empirical GJP
  study reproducing all tables and figures across Milestones 1–4.
- [`test/test_forecast_skill_utils.py`](test/test_forecast_skill_utils.py):
  Unit tests verifying Brier scale, exact Murphy identity, zero temporal
  leakage, debiased `N_eff`, Empirical Bayes shrinkage, and null FPR calibration.
- `Dockerfile`, `docker_*.sh`, `requirements.txt`: Standard course container
  scaffolding from `class_project/project_template`.

## Quick Start

### Option A: Docker (Course Standard)

```bash
cd class_project/data605/Fall2026/projects/UmdTask653_DATA_605_Fall2026_Measure_ability_to_predict_events
./docker_build.sh
./docker_cmd.sh pytest test/
./docker_jupyter.sh
```

### Option B: Local Python (3.11+)

```bash
pip install -r requirements.txt
python -m unittest discover -s test -v
python forecast_skill.API.py
python forecast_skill.example.py
```

## Data Provenance (GJP v1.0)

Raw survey files are ignored by Git (`data/raw/`) and verified automatically by
`verify_gjp_manifest()` against Harvard Dataverse v1.0
([doi:10.7910/DVN/BPCDH5](https://doi.org/10.7910/DVN/BPCDH5), CC0 1.0):

```bash
mkdir -p data/raw
curl -fL 'https://dataverse.harvard.edu/api/datasets/:persistentId/versions/1.0?persistentId=doi:10.7910/DVN/BPCDH5' -o data/raw/dataverse-v1.0.json
curl -fL 'https://dataverse.harvard.edu/api/access/datafile/2917330' -o data/raw/ifps.csv
curl -fL 'https://dataverse.harvard.edu/api/access/datafile/2917338' -o data/raw/readme-markets.txt
curl -fL 'https://dataverse.harvard.edu/api/access/datafile/2917350' -o data/raw/readme-survey.txt
for year in 1 2 3 4; do
  curl -fL "https://dataverse.harvard.edu/api/access/datafile/$((2917350 + year))?format=original" \
    -o "data/raw/survey_fcasts.yr${year}.csv"
done
```

## References

- Bailey, D. H., & López de Prado, M. (2014). *The Deflated Sharpe Ratio*.
- Baron, J., Mellers, B. A., Tetlock, P. E., Stone, E., & Ungar, L. H. (2014).
  *Two Reasons to Make Aggregated Probability Forecasts More Extreme*.
- Gneiting, T., & Raftery, A. E. (2007). *Strictly Proper Scoring Rules,
  Prediction, and Estimation*.
- Hansen, P. R. (2005). *A Test for Superior Predictive Ability*.
- Himmelstein, M., Atanasov, P., & Budescu, D. V. (2021). *Forecasting
  Forecaster Accuracy*.
- Mellers, B., et al. (2014, 2015). *Psychological Strategies for Winning a
  Geopolitical Forecasting Tournament*; *Identifying and Cultivating
  Superforecasters*.
- Murphy, A. H. (1973). *A New Vector Partition of the Probability Score*.
- Romano, J. P., & Wolf, M. (2005). *Stepwise Multiple Testing as Formalized
  Data Snooping*.
- Tetlock, P. E., & Gardner, D. (2015). *Superforecasting*.
- White, H. (2000). *A Reality Check for Data Snooping*.
