# Causal Analysis of Deal or No Deal

MSML610, Fall 2026. Researchers: Stuti Patel and Riya Puri.

We study Australian contestants' decisions using a simple expected-value (EV)
benchmark, risk-sensitive rules, and comparisons of previous prize outcomes.
The analysis distinguishes expected money forgone from realized winnings and
statistical association from causal effects.

## Research deliverables

- [Paper](paper/paper.pdf) and [LaTeX source](paper/paper.tex)
- [Blog: What Shapes the Decision to Stop?](draft.blog_deal_or_no_deal.md)
- [Saved evidence](paper/evidence/) and [reproduction manifest](paper/evidence/manifest.json)
- [Research findings and visual evidence][research-google-doc]
- [Research approach](RESEARCH_APPROACH.md), [architecture](ARCHITECTURE.md),
  [research plan](RESEARCH_PLAN.md), and [experiment log](progress.md)

## Setup and baseline

Run from this project directory. The Australian source records and dictionary
are in `data/raw/zbw/`, attributed to de Roos and Sarafidis (2010),
*Decision Making Under Risk in Deal or No Deal*.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest tests -q --confcutdir=.
python -m src.pipelines.evaluate_humans --config configs/smoke.json
python -m src.pipelines.evaluate_humans --config configs/baseline.json
```

The smoke configuration uses 100 bootstrap replicates; the baseline uses 2,000.
Each run saves its resolved configuration, input hashes, sample IDs, exclusions,
features, summaries, and manifest under the configured output directory.
The main baseline does not require a banker model.

## Analysis and reproduction

The sample contains 2,136 eligible offers from 291 shows. The EV benchmark
accepts when the current offer is at least the remaining-prize mean, including
numerical ties. Accepted-show gaps compare the offer with the expected final
prize under a reject-all commitment. They do not measure realized losses or
optimal sequential play.

Risk analysis uses CRRA certainty equivalents with an explicit assumed offset.
Previous-outcome regressions and matching describe observational comparisons;
they do not identify loss chasing. The paper reports the estimates, uncertainty,
sample restrictions, and limitations.

Extension entry points are listed in [ARCHITECTURE.md](ARCHITECTURE.md).
The baseline takes `--config`; the five risk/history/matching pipelines also
accept `--config`, with CLI options overriding saved settings. These modules
support `--help`. The supporting `evaluate_optimal_strategy` script accepts
CLI options and `--help`, but not `--config`. `train_banker` uses fixed paths
and settings and has no CLI argument parser. The paper manifest records the
settings and commands behind the saved evidence.
Banker prediction and approximate lookahead remain supporting comparisons.

## Project layout

| Path | Contents |
| :--- | :--- |
| `src/` | Data preparation, strategies, evaluation, and pipeline CLIs |
| `configs/` | Baseline and smoke settings |
| `notebooks/` | Interactive analysis and plots |
| `tests/` | Unit, integration, and pipeline checks |
| `paper/` | Manuscript, figures, and compact evidence tables |
| `outputs/` | Generated run artifacts, excluded from Git |

See [paper build instructions](paper/README.md) to compile the manuscript.

[research-google-doc]: https://docs.google.com/document/d/11ZPG65jeYcgCpXfRy1uXLUIVwdLe3EtJ-0dUF4YuGWE/edit?tab=t.0#heading=h.qxvr8ydiexxd
