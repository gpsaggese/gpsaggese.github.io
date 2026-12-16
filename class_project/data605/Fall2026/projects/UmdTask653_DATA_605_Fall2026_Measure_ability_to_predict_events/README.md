# Measuring Human Ability to Predict Events: Skill, Luck, and Selection

DATA605 Fall 2026 research project implementing
[`draft.Measure_ability_to_predict_events.md`](../../../../../research/ideas/draft.Measure_ability_to_predict_events.md).

## Research Question

> How much of an observed human forecasting track record reflects genuine,
> persistent skill versus chance and candidate-pool selection—and how do
> selection-adjusted rankings, difficulty models, and crowd aggregation perform
> out of sample?

## Key Findings

| Topic | Verified Empirical & Synthetic Finding |
| :--- | :--- |
| **Pure-luck selection optimism** | Searching `N = 500` equally skilled forecasters over `n = 20` events yields an illusory **+0.0884** Brier gain with **100%** unadjusted false positives. Parametric Bonferroni still inflates (`16–17%`) at small `n`, while studentized question-level pairs bootstrap (`max-t`) holds FPR `<= 5%`. |
| **Individual skill vs. power** | In Year 1 isolated individuals (`Cond 1`, `N = 203`), DerSimonian–Laird Empirical Bayes estimates genuine skill dispersion (`tau = 0.040`, `I^2 = 69.9%`, Y1→Y2 Spearman `0.521`, `n = 71`). Yet **0 individuals** survive `max-t` across all 12 sensitivity configs (`1d`/`7d` × `min_q ∈ {10, 20, 40}`); calibrated power simulations (`tau = 0.015`) show **~250–300 resolved questions** are needed for 80% power. |
| **Simpson's paradox (Cond 5)** | Pooled `Y1–3 → Y4` persistence is `0.622` (`n = 120`), dropping to **`0.305`** (never Superteam, `n = 55`) and **`0.199`** (always Superteam, `n = 48`) when stratified. Inside `Cond 5` alone (`Y2–3 → Y4`), `tau = 0.010`, `I^2 = 29.2%`, and Spearman drops to `0.154`. |
| **Difficulty & 2PL Brier-IRT** | Under synthetic easy/hard cherry-picking, raw Brier tracks cherry-picking (`+0.82`) instead of skill (`+0.21`, `1/10` top-10), whereas `EB` (`+0.61`, `7/10`) and weighted **proper Brier 2PL-IRT** (`+0.76`, `8/10`, difficulty recovery `+0.75`) eliminate the bias. On GJP, `EB` lowers future-skill MSE by `8–31%`, and `Top-25` EB/IRT cohorts beat plain peer crowds (`0.1645–0.1667` vs. `0.1853` in `Cond 1`; `0.1020–0.1032` vs. `0.1043` in `Cond 5`). |
| **Cross-domain transfer** | Across **Politics** (`122`), **Security** (`94`), and **Economics** (`59`), isolated individuals (`Cond 1`) show strong domain-general transfer (Spearman `+0.37` to `+0.50`, all `p < 1e-13`), vanishing to noise (`-0.10` to `+0.12`) inside already-selected Superteams (`Cond 5`). |
| **Aggregation & extremization** | Picking `#1` or `Top-5` loses to the peer crowd out of sample. Train-fitted Baron et al. (2014) log-odds extremization improves the peer crowd on **4/4 splits** (`+0.010` to `+0.039`), achieving **`0.0940`** on Year 4 Superteams—beating every individual and cohort. |

**Takeaway & Limitations:** Avoid crowning a single `#1` forecaster on short histories (`20–50` events); screen with shrinkage (`EB` / `2PL-IRT`), aggregate a diverse `Top-25+` cohort, and extremize the crowd. Key caveats: ~64% voluntary Year 4 attrition, deterministic keyword domain labels over `ifps.csv`, and approximate question-independence in bootstrap CIs.

## Project Layout

```text
.
├── Dockerfile / docker_*.sh / run_jupyter.sh  # Standard course Docker workflow
├── docker_build.version.log                   # Verified container package snapshot
├── requirements.txt                           # Pinned Python dependencies
├── jupytext.toml                              # Pairs .ipynb and .py:percent scripts
├── forecast_skill_utils.py                    # Ingestion, Murphy, EB, N_eff, max-t, 2PL-IRT, extremizer, plots
├── forecast_skill.API.ipynb / .py             # Synthetic API walkthrough (no downloads)
├── forecast_skill.example.ipynb / .py         # End-to-end GJP v1.0 study (Milestones 1–4)
├── test/
│   ├── test_docker_all.py                     # Boilerplate Docker notebook tests
│   └── test_forecast_skill_utils.py           # 5 core unit checks (math, leakage, FPR, IRT, transfer)
└── data/                                      # Gitignored (auto-downloaded & cached on first run)
```

## Quick Start

### Docker (Course Standard)

```bash
cd class_project/data605/Fall2026/projects/UmdTask653_DATA_605_Fall2026_Measure_ability_to_predict_events

# 1. Build the container image (or `docker build -t gpsaggese/umd_project_measure_ability_to_predict_events .`).
./docker_build.sh

# 2. Run core unit checks inside the container.
./docker_cmd.sh "pytest --noconftest /git_root/class_project/data605/Fall2026/projects/UmdTask653_DATA_605_Fall2026_Measure_ability_to_predict_events/test/test_forecast_skill_utils.py -v"

# 3. Launch JupyterLab (opens at http://localhost:8888).
./docker_jupyter.sh
```

Host-side Docker notebook tests (from repo root):
```bash
pytest class_project/data605/Fall2026/projects/UmdTask653_DATA_605_Fall2026_Measure_ability_to_predict_events/test/test_docker_all.py
```

See [`docker_scripts.README.md`](../../../../project_template/docker_scripts.README.md) for full container script options.

### Local Python (3.11+)

```bash
pip install -r requirements.txt
python -m unittest discover -s test -v
python forecast_skill.API.py && python forecast_skill.example.py
```

## Data Provenance (GJP v1.0)

Raw GJP files (`data/raw/`, CC0 1.0, Harvard Dataverse v1.0, [doi:10.7910/DVN/BPCDH5](https://doi.org/10.7910/DVN/BPCDH5)) are gitignored and automatically downloaded, MD5-verified, and cached under `data/derived/` on first run via `load_or_build_panel(..., auto_download=True)`.

## References

- Bailey & López de Prado (2014), *The Deflated Sharpe Ratio*
- Baron et al. (2014), *Two Reasons to Make Aggregated Probability Forecasts More Extreme*
- Bo et al. (2017), *An IRT Forecasting Model: Linking Proper Scoring Rules to Item Response Theory*
- Gneiting & Raftery (2007), *Strictly Proper Scoring Rules, Prediction, and Estimation*
- Hansen (2005), *A Test for Superior Predictive Ability*; White (2000), *A Reality Check for Data Snooping*
- Himmelstein et al. (2021), *Forecasting Forecaster Accuracy*
- Mellers et al. (2014, 2015); Tetlock & Gardner (2015), *Superforecasting*
- Merkle et al. (2016), *Item Response Models of Probability Judgments*
- Murphy (1973), *A New Vector Partition of the Probability Score*
- Romano & Wolf (2005), *Stepwise Multiple Testing as Formalized Data Snooping*

## Author and Issue

- Author: `@cmcdaniel2` · Course: DATA605 Fall 2026 · Issue: [#653](https://github.com/gpsaggese/gpsaggese.github.io/issues/653)
