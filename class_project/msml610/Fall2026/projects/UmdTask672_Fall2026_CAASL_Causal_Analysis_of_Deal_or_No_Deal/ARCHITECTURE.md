# Architecture

## Data and evaluation flow

```text
Australian records
  -> load, clean, reconstruct prize boards, build features
  -> validated offers, exclusions, sample IDs
  -> EV decisions and accepted-offer gaps
  -> show-level bootstrap summaries
  -> notebooks, saved evidence, paper, and blog
```

## Components

| Component | Responsibility |
| :--- | :--- |
| `src/load_zbw.py`, `src/cleaner.py` | Source loading and sample selection |
| `src/build_dataset.py`, `src/features.py` | Prize boards and offer features |
| `src/strategies/ev_strategy.py` | Immediate offer-versus-EV benchmark |
| `src/evaluation/human_decisions.py` | Decision comparisons and monetary gaps |
| `src/evaluation/uncertainty.py` | Show-level resampling and intervals |
| `src/strategies/risk_strategy.py` | CRRA certainty equivalents |
| `src/analysis.py` | Original prior-outcome association model |
| `src/models/banker_offer.py`, `src/strategies/optimal_strategy.py` | Supporting banker and approximate lookahead models |

## Pipeline entry points

Run modules with `python -m src.pipelines.<module>` from the project directory.

| Module | Input and purpose |
| :--- | :--- |
| `evaluate_humans` | JSON configuration; baseline preparation and EV evaluation |
| `evaluate_risk` | Audited run directory; certainty equivalents on a gamma grid |
| `analyze_risk_patterns` | Risk decisions; agreement patterns across shows |
| `evaluate_smooth_round_gamma` | Risk decisions; fixed versus round-dependent rules |
| `analyze_previous_outcomes` | Baseline features; associations and held-out prediction |
| `analyze_matched_outcomes` | Baseline features; matched previous-outcome comparisons |
| `train_banker`, `evaluate_optimal_strategy` | Supporting offer prediction and simulated continuation |

The baseline and five risk/history/matching extensions save resolved JSON
configurations, manifests, and sample IDs. The baseline records per-stage status;
extension manifests record settings, input hashes, Git state, and software
versions. Generated outputs remain outside versioned source; compact paper
results are kept in `paper/evidence/`.
The [stage-count table](paper/evidence/stage_counts.csv) records each sample
restriction. The source dictionary is `data/raw/zbw/readme.rs.txt`; `-999`
denotes missing data. Reconstruction failures exclude entire shows, and
unsuccessful pipeline runs must not be presented as completed evidence.

Calculations live in `src/`; CLIs handle files and orchestration. Public
calculations validate inputs and preserve undefined values and exclusions.
The main baseline is independent of trained banker artifacts. See
[README.md](README.md) for setup and [RESEARCH_APPROACH.md](RESEARCH_APPROACH.md)
for interpretation.

## Supporting comparisons

The banker/lookahead scripts read `data/processed/zbw_features.csv`; copy the
`features.csv` from an explicitly selected completed baseline run to that path.
Train the banker model before evaluating lookahead:

```bash
python -m src.pipelines.train_banker
python -m src.pipelines.evaluate_optimal_strategy \
  --max-decisions 0 --lookahead 3 --branches 3 --simulations 12
```

The banker artifact is written under `outputs/banker_offer/`; lookahead outputs
and settings go under `outputs/optimal_strategy/`. Cohorts must remain separate
as described in [RESEARCH_APPROACH.md](RESEARCH_APPROACH.md).
`src/load_kaggle.py` loads a separate US dataset, not part of the Australian
results; source attribution, license, and game rules need verification before
redistribution or external evaluation.
