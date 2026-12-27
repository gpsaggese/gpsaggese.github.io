<div align="center">

# GeoEnergy

### Adaptive Gated Fusion of Frozen CLIP Embeddings for Multi-Horizon Energy Price Forecasting

**Shashank Ashoka**  
University of Maryland, College Park  
MSML610 — Advanced Machine Learning · Fall 2026

[![Paper](https://img.shields.io/badge/Research-Paper-444444)](paper/GeoEnergy.pdf)
[![Demo](https://img.shields.io/badge/Jupyter-Demo-444444)](demo/GeoEnergy_Demo.ipynb)
[![Results](https://img.shields.io/badge/Evaluation-Results-444444)](validation/verified_metrics.csv)
[![Tests](https://img.shields.io/badge/Archived%20tests-29%2F29-39734e)](validation/final_ml_tests.txt)

[Quick start](#quick-start) · [Datasets](#datasets) · [Research progression](#research-progression) · [Method](#method) · [Results](#experimental-results) · [Reproducibility](#reproducibility)

</div>

## Research blog and course diagnostics

Read the [research blog](blog/GeoEnergy_Blog.md). The bounded `clip.example.ipynb`
now includes a training-only shuffled semantic control, cumulative squared-error
curves and examples of available headlines at the largest predicted movements.
These diagnostics are not individual-headline attribution. WTI is the default;
set `GEOENERGY_ASSET=HenryHub` for the separate natural-gas run.
The earlier Docker and test logs describe the previous snapshot; rerun
the notebook and tests after applying this update.

## Latest research update: V6.4

V6.4 keeps the original V6 frozen CLIP text encoder, five-window pooling, training-only PCA, residual Ridge and monthly adaptive gate, but replaces the numerical forecast input with the rolling V9 numerical expert. This is a separate retrospective experiment with the same frozen numerical forecasts across all matched news ablations. Results for the earlier annual gated version are preserved below and in the existing paper; they must not be mistaken for the V6.4 scores.

| Latest V6.4 evidence | Entry point |
|---|---|
| Offline forecast replay and ablations | [V6.4 demo](demo/GeoEnergy_V64_Demo.ipynb) |
| Recomputed metrics and gate consistency | `python v64_report.py` |
| Original saved scores | [metrics.csv](results/v64/metrics.csv) |
| Matched CLIP/count comparisons | [paired_comparisons.csv](results/v64/paired_comparisons.csv) |
| Research implementation and input protocol | [V6.4 source](experiments/final/v64/README.md) |

Exploratory 2024–2025 log-return RMSE reductions relative to the **same frozen V9 numerical expert** include 13.24% for Brent (126 sessions, gated CLIP-only), 9.87% for WTI (126 sessions, gated CLIP-only), and 11.88% for Henry Hub (252 sessions, gated CLIP + counts). These are selected configurations, not uniform improvements. The complete table includes all assets, horizons, counts-only, price residual, no-change, and ungated controls. Annual targets have too few independent overlapping blocks for reliable intervals. The combined news branch can also worsen errors or receive a zero gate. These are exploratory comparisons, not independently validated SOTA or evidence of a causal geopolitical effect.

The supplied saved forecasts support offline metric verification without downloading news, weights or training a model. The existing notebook's bounded tutorial remains executable with its original inputs. The final protocol is frozen to the V6.4 inputs; subsequent exploratory source expansion did not establish a consistent improvement and is outside these results. Earlier test logs refer to the earlier implementation; V6.4 verification is separately recorded in [v64_archive_verification.txt](validation/v64_archive_verification.txt).

## Research journey and full V6.4 results

See [recording guide](demo/RECORDING_GUIDE.md) for the required walkthrough sequence. Start with [CLIP API](clip.API.ipynb), followed by the runnable [forecasting example](clip.example.ipynb) and the offline [Research Journey](demo/GeoEnergy_Research_Journey.ipynb). The latter reads versioned aggregate metrics and rebuilds the figures from saved predictions. It compares numerical transformer baselines, CrudeBERT/CLIP ablations, a separately reported FinBERT/STL benchmark, E5 and Qwen variants, TimeXer, and the V10 matched comparison. The optional joint FinBERT/CrudeBERT configuration is not claimed as executed by the V10 core run. Earlier protocols are not one directly comparable leaderboard.

The complete 2024–2025 V6.4 log-return RMSE table below uses common forecast origins within each asset/horizon. Count, CLIP and combined variants all use the same frozen numerical reference. Negative gains are retained; values near zero may round to zero.

| Asset | Sessions | n | V9 RMSE | Counts RMSE | CLIP RMSE | CLIP + counts RMSE | CLIP gain (%) | Combined gain (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Brent | 1 | 488 | 0.01825 | 0.01825 | 0.01825 | 0.01825 | +0.00 | +0.00 |
| Brent | 5 | 484 | 0.04296 | 0.04296 | 0.04296 | 0.04296 | +0.00 | +0.00 |
| Brent | 21 | 468 | 0.06654 | 0.06702 | 0.06654 | 0.06655 | +0.00 | -0.01 |
| Brent | 63 | 426 | 0.08960 | 0.08960 | 0.08621 | 0.08959 | +3.79 | +0.02 |
| Brent | 126 | 363 | 0.09992 | 0.10014 | 0.08669 | 0.09639 | +13.24 | +3.53 |
| Brent | 252 | 237 | 0.18695 | 0.18709 | 0.18695 | 0.18695 | +0.00 | +0.00 |
| Henry Hub | 1 | 488 | 0.12559 | 0.12559 | 0.12559 | 0.12559 | +0.00 | +0.00 |
| Henry Hub | 5 | 484 | 0.16857 | 0.16855 | 0.16860 | 0.16854 | -0.02 | +0.02 |
| Henry Hub | 21 | 468 | 0.23914 | 0.23814 | 0.23983 | 0.23870 | -0.29 | +0.18 |
| Henry Hub | 63 | 426 | 0.34520 | 0.34349 | 0.34520 | 0.34653 | +0.00 | -0.38 |
| Henry Hub | 126 | 363 | 0.38705 | 0.38705 | 0.38705 | 0.38705 | +0.00 | +0.00 |
| Henry Hub | 252 | 237 | 0.39873 | 0.37090 | 0.36330 | 0.35135 | +8.89 | +11.88 |
| WTI | 1 | 488 | 0.01885 | 0.01885 | 0.01885 | 0.01885 | +0.00 | +0.00 |
| WTI | 5 | 484 | 0.04295 | 0.04295 | 0.04295 | 0.04295 | +0.00 | +0.00 |
| WTI | 21 | 468 | 0.06510 | 0.06558 | 0.06510 | 0.06510 | +0.00 | +0.00 |
| WTI | 63 | 426 | 0.09669 | 0.09669 | 0.09380 | 0.09669 | +2.99 | +0.00 |
| WTI | 126 | 363 | 0.12258 | 0.12258 | 0.11048 | 0.12001 | +9.87 | +2.10 |
| WTI | 252 | 237 | 0.19644 | 0.19516 | 0.19644 | 0.19644 | +0.00 | +0.00 |

![V6.4 matched forest plot](paper/figures/v64_forest.png)

![Full controls](paper/figures/v64_controls.png)

![CLIP against counts](paper/figures/v64_incremental_clip.png)

The [paper-ready addendum](paper/V64_results_addendum.md) includes the full table, a large-move diagnostic and the limitations. The saved figures use realized FRED/EIA spot prices, not a third-party's forecast. The additional plots are regenerated in the research notebook, with raw result provenance in [the evidence inventory](experiments/final/research_journey/inventory.json). Heavy prior runs are shown from saved metrics. They have not all been independently retrained.

## Quick start

### 1. Choose an execution path

| Goal | Entry point | Requirements |
|---|---|---|
| Understand CLIP | [clip.API.ipynb](clip.API.ipynb) | Pretrained CLIP checkpoint; no market dataset |
| Train a small forecasting experiment | [clip.example.ipynb](clip.example.ipynb) | Price CSVs, financial headline manifest, CLIP checkpoint |
| Walk through all recorded research stages | [Research Journey](demo/GeoEnergy_Research_Journey.ipynb) | Included aggregate tables and V6.4 forecasts |
| Explore V6.4 forecasts | [GeoEnergy_V64_Demo.ipynb](demo/GeoEnergy_V64_Demo.ipynb) | Included forecast archive; no model download |
| Explore historical forecasts | [GeoEnergy_Demo.ipynb](demo/GeoEnergy_Demo.ipynb) | Embedded saved forecasts; optional FRED access |
| Verify the final research results | [verify_results.py](verify_results.py) | Six external forecast CSVs and corresponding metrics |
| Study the full research architecture | [Final source](experiments/final/README.md), [paper](paper/GeoEnergy.pdf) | Historical caches for retraining |
| Read the course tutorial | [CLIP in 60 Minutes](in_60_mins.CLIP.md) | None |

Run all commands from this project directory, not the parent course repository. Docker is the recommended course environment; a local CPU environment is an alternative. GPU access is useful for large historical encoding jobs but not required for the bounded tutorial.

### 2. Prepare the environment

```bash
bash docker_build.sh
bash docker_jupyter.sh
```

Open the notebook URL printed by the launcher. Start with `clip.API.ipynb`, then `clip.example.ipynb`. The image was successfully built and the original API and example notebooks were executed using Docker. If the official launcher fails because the university helper scripts are unavailable, use this direct fallback from the project directory:

```bash
docker run --rm -it --name geoenergy-jupyter \
    --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -e PYTHONPATH=/project -e HF_HOME=/project/.cache/huggingface \
    -v "$PWD:/project" -w /project \
    -p 127.0.0.1:8888:8888 --entrypoint python \
    gpsaggese/msml610_clip_oil_gas_853:latest \
    -m jupyterlab --ip=0.0.0.0 --port=8888 --no-browser \
    --ServerApp.root_dir=/project --ContentsManager.allow_hidden=True
```
Open the printed URL with its token. The GPU training experiments are represented by their saved results; the research-journey plots are regenerated offline.

For local execution with Python 3.12:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check
python -m pip install jupyter
```

### 3. Prepare the data

```bash
mkdir -p data results/gated_ablation .cache/huggingface
for series in DCOILWTICO DCOILBRENTEU DHHNGSP; do
    curl -fL "https://fred.stlouisfed.org/graph/fredgraph.csv?id=${series}" \
        -o "data/${series}.csv"
done
```

Obtain `news_manifest.csv` from the project author subject to source redistribution permissions, or construct a compatible manifest from the original financial-news source. Optional ABC data can be obtained from the source listed below. The exact manifest and historical forecast archive are not committed to Git; a verified public download link is not yet available. Newly downloaded FRED files may differ from the frozen experiment snapshot.

```text
data/
  DCOILWTICO.csv
  DCOILBRENTEU.csv
  DHHNGSP.csv
  news_manifest.csv
  abcnews-date-text.csv          # optional
```

The manifest schema is `headline_id,published_date,headline_text,oil_candidate,gas_candidate,source`. Dates use ISO format, route flags use booleans, and headline IDs should be unique. The original preparation utilities are in `news_fusion/`; their input schemas must be respected when rebuilding a manifest. An independently reconstructed corpus is not guaranteed to reproduce the exact published metrics.

### 4. Execute the tutorial

The following commands reproduce the bounded CPU notebook workflow using the built course image. Run after the data preparation step.

```bash
mkdir -p validation .cache/huggingface
set -o pipefail
for notebook in clip.API.ipynb clip.example.ipynb; do
    docker run --rm --user "$(id -u):$(id -g)" \
        --entrypoint python -v "$PWD:/project" -w /project \
        -e HOME=/tmp -e PYTHONPATH=/project \
        -e HF_HOME=/project/.cache/huggingface -e MPLBACKEND=Agg \
        -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 \
        -e OPENBLAS_NUM_THREADS=2 -e GEOENERGY_MAX_HEADLINES=256 \
        gpsaggese/msml610_clip_oil_gas_853:latest \
        -m jupyter nbconvert --to notebook --execute "$notebook" \
        --inplace --ExecutePreprocessor.timeout=1800
done
```

The first execution may download the pretrained checkpoint. The example defaults to WTI in 2018–2019, with 256 deterministically selected headlines. Set `GEOENERGY_ASSET` to `Brent` or `HenryHub` and pass it into Docker to explore other assets. Increase `GEOENERGY_MAX_HEADLINES` only when resources permit. The sampling is retrospective and counts describe the selected subset, not total market news activity.

### 5. Verify the implementation

```bash
python -m pytest -c /dev/null --rootdir="$PWD" test/ \
    --ignore=test/test_docker_template.py --noconftest -v -p no:cacheprovider
```

Run in the installed local environment or inside the same Docker image. The official course wrapper requires the university helper framework and is separate from the standalone tests.

For forecast-level verification, obtain the saved `forecasts.csv` files for horizons 1, 5, 21, 63, 126 and 252 and place each alongside its corresponding `metrics.csv` in `results/gated_ablation/<horizon>/`. The final notebook automatically invokes the verifier when all six forecast files exist. Alternatively:

```bash
python -c "from verify_results import verify; from pathlib import Path; verify(Path('results/gated_ablation'))"
```

The tracked aggregate metrics and [verified metric table](validation/verified_metrics.csv) remain available without the large forecast files. See the reproducibility section for the distinction between execution, verification and retraining.

## Overview

Commodity returns are difficult to forecast from historical prices alone. GeoEnergy investigates whether frozen vision-language text representations provide complementary information about energy-market developments, and whether their contribution varies with commodity and forecasting horizon.

The framework combines frozen CLIP ViT-L/14 headline embeddings, multi-scale temporal aggregation, numerical market features, and adaptive gated residual fusion. The extended retrospective evaluation covers WTI crude oil, Brent crude oil, and Henry Hub natural gas at six horizons. The principal finding is horizon-dependent: short-horizon gains are negligible, while the selected gated model reduces annual RMSE relative to the full-history price-only baseline for all three commodities. These results are exploratory rather than evidence of a prospective trading advantage.

| Assets | Forecast horizons (sessions) | Configurations | Common origins per configuration |
|:---:|:---:|:---:|:---:|
| 3 | 1, 5, 21, 63, 126, 252 | 126 | 237 |

**Research materials:** [Paper](paper/GeoEnergy.pdf) · [Demonstration notebook](demo/GeoEnergy_Demo.ipynb) · [Complete metrics](validation/verified_metrics.csv) · [Ablation results](results/gated_ablation/ablation.csv) · [Original course benchmark](README_BASELINE.md).

Course tracking: [Master issue #853](https://github.com/gpsaggese/gpsaggese.github.io/issues/853) · [Initial implementation PR #863](https://github.com/gpsaggese/gpsaggese.github.io/pull/863) · [Final submission PR #1193](https://github.com/gpsaggese/gpsaggese.github.io/pull/1193).

## Research progression

The project began as a controlled test of frozen CLIP features for next-session returns. The subsequent research explored increasingly expressive representations, stronger controls and longer horizons. Each stage below is a separate experiment; differences in datasets, targets and evaluation periods prevent treating the table as a single leaderboard.

| Stage | Methodology | Research finding / motivation |
|---|---|---|
| Numerical benchmark | Zero, mean, Ridge, ElasticNet, histogram gradient boosting, XGBoost, LightGBM, LSTM, GRU, TCN and PatchTST-inspired forecasting | Establish competitive price-only controls before adding news. |
| Initial text fusion | ABC and FNSPID, frozen CLIP, daily pooling, PCA, FinBERT sentiment, counts and shuffled-news controls | Small WTI improvement, no reliable next-session CLIP advantage. |
| GDELT / event memory | Global news collection, oil/gas routing, deduplication, event prompts, prior-day alignment | Broader geopolitical and supply/demand coverage than the initial headline sources. |
| V5 / V5.4 | Direct CLIP and E5-large text representations, event-conditioned ranking and feature fusion | Investigate whether semantic relevance and text-native embeddings improve the signal. |
| V6 / V6.1 | CrudeBERT comparison, event features and numerical backbones | Test domain-specific oil sentiment against general semantic features; no universal superiority established. |
| V6 transformer exploration | Sequence/attention-based forecasting experiments | Historical notebook retained; incomplete cache-dependent execution prevents claiming a fully reproduced transformer benchmark. |
| V6.2 / V6.3 | Multi-horizon fusion, GDELT Article List description enrichment and matched controls | Some improvements over matched controls, not consistently over the full price-only baseline. |
| V8.1 / V8.2 | Return, volatility and shock-risk tasks; Qwen2.5-1.5B-Instruct event classification | Exploratory risk signals; rare events and weak naive-baseline comparisons limit conclusions. |
| V9.1 | Adaptive residual and representation experiments | Validation gains did not consistently transfer to the retrospective evaluation. |
| V9.2 | Frozen Qwen3-Embedding-0.6B, standard and economic-instruction embeddings | Text-native semantic representations did not establish reliable return gains over counts. |
| Annual adaptive / final gated | Multi-scale CLIP memory, matured residual replay, constrained gates and seven ablations | Stronger retrospective annual gains against full-history price Ridge; negligible short-horizon gains. |

Historical code is organized under `experiments/archive/`, `experiments/recovered/` and `experiments/notebooks/`. The recovered final implementation is under `experiments/final/`. These directories preserve research provenance, including incomplete runs, rather than representing a suite of independently executable production models.

### Language and transformer models explored

- **CLIP ViT-L/14:** frozen 768-dimensional text representations from a vision-language contrastive model. The API also demonstrates the image tower; the final forecasting model uses text, not chart images.
- **FinBERT:** financial sentiment baseline, testing whether polarity alone captures useful market information.
- **CrudeBERT:** domain-specific crude-oil sentiment comparison. Spot-return experiments and external futures-trading evaluations are not interchangeable.
- **E5-large:** text-native semantic embeddings explored alongside direct CLIP in V5.4.
- **Qwen2.5-1.5B-Instruct:** structured event classification in V8.2. Relative token scores are not calibrated event probabilities; class imbalance is substantial.
- **Qwen3-Embedding-0.6B:** 1,024-dimensional frozen embeddings in V9.2, with standard and economics-conditioned instructions. Both variants encoded the 565,911-headline corpus. Similarity diagnostics showed that opposite economic directions can remain semantically close, motivating explicit event and direction features.
- **Sequence transformers:** exploratory forecasting notebook and a separate PatchTST-inspired numerical benchmark. These are distinct from the transformer text encoders above.

### Selected intermediate findings

| Experiment | Observation | Interpretation |
|---|---|---|
| V6.2 WTI, 21 sessions | 5.56% RMSE reduction against the matched control; 9.56% worse than full price-only | Comparator choice materially changes the conclusion. |
| V6.2 Brent, 21 sessions | 5.79% reduction against matched control; 12.11% worse than full price-only | Description enrichment alone does not establish a forecasting advantage. |
| V8.1 WTI shock risk, 21 sessions | Brier score 0.025640 (price) vs 0.022518 (full) | Better than price, but worse than the empirical constant baseline (0.01886). |
| V9.2 Henry Hub, 5 sessions | Standard Qwen embeddings: 2.48% gain vs full price and 2.45% vs counts | Pointwise return-gain intervals against counts included zero. |
| Annual macro extension | Mixed asset-specific results | Optional macro features excluded from the final seven-way ablation. |

The V6.2 matched control includes price, headline counts, CLIP and description counts; it is not simply a headline-count baseline. Intermediate results are exploratory and do not constitute a prospective model-selection protocol. V9.2 saved outputs were recovered, but its complete original training implementation was not recovered. No claim of a fully reproducible Qwen training pipeline is made.

## Method

```mermaid
flowchart TD
    A[Timestamped energy headlines] --> B[Frozen CLIP ViT-L/14 text encoder]
    B --> C[Daily commodity-conditioned representations]
    C --> D[Multi-scale pooling: 7, 30, 90, 180, 365 days]
    D --> E[Training-only PCA: 20 semantic features]
    A --> F[10 news activity features]
    E --> G[News-conditioned residual]
    F --> G
    H[WTI, Brent, Henry Hub prices] --> I[24 momentum and volatility features]
    I --> J[Price-only Ridge backbone]
    J --> K[Adaptive gated residual fusion]
    G --> K
    K --> L[Commodity- and horizon-specific return forecast]
```

*Architecture of the extended framework; recovered training source is in `experiments/final/`.*

For commodity $a$, forecast origin $t$ and horizon $h$, the target is the cumulative log return:

$$y_{t,h}^{(a)}=\log\left(P_{t+h}^{(a)}/P_t^{(a)}\right).$$

The conceptual fusion rule is

$$\hat y_{t,h}^{(a)}=f_{a,h}(X_t)+\alpha_{t,h}^{(a)}g_{a,h}(Z_t),\qquad 0\leq\alpha_{t,h}^{(a)}\leq1.$$

Here $X_t$ denotes historical numerical features, $Z_t$ denotes news representations, and the gate controls the magnitude of the residual correction. The numerical backbone uses trailing returns and volatility; the frozen text encoder supplies 768-dimensional headline representations. In the extended design, five trailing calendar windows contribute four PCA components each, alongside ten news activity features. News is restricted to information through the previous day; monthly expanding fits use only outcomes ending before the fitting cutoff. See the paper for the methodological description and the archived implementations for individual experimental stages.

## Datasets

| Source | Role | Coverage / scale |
|---|---|---|
| [FRED / EIA](https://fred.stlouisfed.org/) | WTI, Brent, Henry Hub spot prices | Daily observed quotes |
| [ABC Million News Headlines](https://www.kaggle.com/datasets/therohk/million-headlines) | Initial general-news benchmark | 1,244,184 source headlines |
| [FNSPID](https://huggingface.co/datasets/beachside1234/FNSPID) | Initial financial-news benchmark | 28.6M source stock-news rows; 12,602 unique energy candidates |
| [GDELT](https://www.gdeltproject.org/) | Extended global news experiments | Oct. 2019–Dec. 2025; 565,911 unique headlines in the reported audit |
| GDELT Article List / BigQuery | Separate description-enrichment experiments | 354,156 strict matches in the reported audit |

The original benchmark conservatively aligns date-only news after its publication date. The extended framework uses commodity-conditioned headline selection, deduplication, historical aggregation, and training-only transformations. Raw corpora and large embedding caches are not bundled; source access and licensing conditions apply.

### Dataset processing and provenance

| Corpus / stage | Recorded audit |
|---|---|
| ABC source | 1,244,184 headlines; latest tutorial broad filter: 12,513 |
| FNSPID source | 28,606,813 stock-news records; 12,602 unique energy candidates in the earlier audit |
| Final tutorial manifest | 12,191 financial headlines, six fields, no missing values in the recovered manifest |
| GDELT global corpus | 75 months, 2,284 calendar days, 565,911 unique headlines |
| GDELT coverage | 2,267 covered days; 17 missing days, June 15–July 1, 2025 |
| Article List enrichment | 623,589 candidates; 354,156 strict matches after eligibility filtering |

These counts refer to different pipeline stages and filtering rules, not additive dataset sizes. ABC and FNSPID were used in early daily experiments; GDELT and Article List supported later event-memory and enrichment experiments. Article descriptions are not a required input to the final gated CLIP ablation. The FRED series are spot prices, not continuous futures contracts. Missing quotes are not zero prices; nonpositive prices invalidate log-return targets. Date-only publication records are conservatively aligned to later eligible observations. Real-time publication and revision availability are not established by observation dates alone.

## Experimental results

### Fresh Docker-executed tutorial (WTI, 2018–2019)

The bounded experiment selected 256 of 2,049 candidate headlines, produced a 256 × 768 embedding matrix and constructed 478 feature rows. Chronological splits after gaps contain 310 training, 67 validation and 91 test observations. The validation partition is reserved; hyperparameter tuning uses expanding folds within training. Test news coverage is 54.95%.

| Model | RMSE | MAE | Direction accuracy |
|---|---:|---:|---:|
| Zero | 0.022834 | 0.014366 | Undefined |
| Training mean | 0.022836 | 0.014365 | 51.69% |
| Price Ridge | 0.022857 | 0.014465 | 43.82% |
| Counts Ridge | 0.022871 | 0.014470 | 51.69% |
| CLIP Ridge | 0.023274 | 0.014405 | 55.06% |
| CLIP + events Ridge | 0.023276 | 0.014416 | 52.81% |

CLIP Ridge improves observed directional accuracy but worsens RMSE by approximately 1.82% relative to price Ridge. The paired block-bootstrap interval for price minus CLIP RMSE is [-0.001110, 0.000497], including zero. Direction accuracy excludes zero actuals and predictions. This small experiment is not the full research evaluation.


### Extended multi-horizon evaluation

All seven configurations are evaluated on 237 common origins in 2024, with annual targets extending into 2025. RMSE is measured in cumulative log-return units, not dollars. Relative gain is defined as $100(1-\mathrm{RMSE}_{model}/\mathrm{RMSE}_{price})$.

| Commodity | Annual price-only RMSE | Annual GeoEnergy RMSE | Relative reduction |
|---|---:|---:|---:|
| WTI | 0.177090 | **0.157962** | **10.80%** |
| Brent | 0.176864 | **0.159796** | **9.65%** |
| Henry Hub | 0.543896 | **0.414852** | **23.73%** |

### RMSE reduction across horizons (%)

| Sessions | WTI | Brent | Henry Hub |
|---:|---:|---:|---:|
| 1 | 0.00 | −0.00 | −0.00 |
| 5 | −0.01 | −0.13 | −0.01 |
| 21 | 0.00 | −0.02 | −0.10 |
| 63 | 0.00 | 0.00 | −0.00 |
| 126 | **17.06** | **20.64** | 0.00 |
| 252 | **10.80** | **9.65** | **23.73** |

Negative values indicate degradation; signed zero indicates a small negative value rounded to two decimals. Short-horizon news fusion does not materially outperform the price-only backbone. The six-month oil improvements also do not establish superiority over every naive comparator.

### Original course benchmark (separate experiment)

The 2010–2021 ABC/FNSPID experiment uses a different chronological evaluation and next-observation targets. FNSPID + CLIP/PCA reduced WTI RMSE from 0.040257 to 0.040131 (0.31%); its paired bootstrap interval included zero. CLIP did not improve Henry Hub in that experiment. See [the original README](README_BASELINE.md) for dataset audits, eleven numerical baselines, and the complete source comparison. These numbers must not be compared directly with the extended annual results.

## Ablation study

Annual RMSE on common origins (lower is better; bold denotes the lowest observed value per commodity):

| Configuration | WTI | Brent | Henry Hub |
|---|---:|---:|---:|
| Zero return | 0.186668 | 0.181310 | 0.598352 |
| Full-history price-only | 0.177090 | 0.176864 | 0.543896 |
| Gated price residual | 0.197222 | 0.194682 | 0.440895 |
| Gated news counts | 0.177090 | 0.176910 | 0.526238 |
| Gated CLIP only | 0.191427 | 0.190695 | 0.373356 |
| Ungated news | 0.203637 | 0.190541 | **0.363569** |
| Gated counts + CLIP (GeoEnergy) | **0.157962** | **0.159796** | 0.414852 |

The selected gated fusion reduces annual RMSE relative to gated counts by 10.80%, 9.67%, and 21.17% for WTI, Brent, and Henry Hub, respectively. However, CLIP-only and ungated variants outperform the selected fusion for Henry Hub. The price-residual control also uses no news values, distinguishing changes in the fitting structure from the contribution of text. These comparisons motivate asset-specific fusion rather than a universal claim about gating.

[Full metrics CSV](validation/verified_metrics.csv) · [Full ablation CSV](results/gated_ablation/ablation.csv).

## Interactive demonstration

Open [GeoEnergy_Demo.ipynb](demo/GeoEnergy_Demo.ipynb) in Jupyter or Google Colab. The notebook contrasts historical price-only and news-conditioned predictions around the June 2025 geopolitical escalation, and separately visualizes annual gated predictions on the 2024 common origins. It uses saved forecasts, with an optional live FRED-based linear baseline; it is not a full retraining pipeline. The event-window results are mixed and should not be interpreted as causal evidence. The recorded video is a separate deliverable.

## Repository organization

| Path | Responsibility |
|---|---|
| `clip.API.ipynb`, `clip.API.py` | CLIP text/image API and semantic similarity |
| `clip.example.ipynb`, `clip.example.py` | End-to-end bounded forecasting tutorial |
| `clip_utils.py` | Public tutorial interface |
| `clip_features.py` | Frozen encoding, caching, daily aggregation |
| `forecast_utils.py` | Price features, temporal alignment, splits, Ridge, metrics and bootstrap |
| `run_forecasting.py`, `news_fusion/` | Original benchmark and news fusion pipeline |
| `price_only_benchmarks/` | Classical and neural numerical baselines |
| `experiments/final/` | Recovered final annual and multi-horizon gated source |
| `experiments/archive/`, `experiments/recovered/`, `experiments/notebooks/` | Historical experiments and provenance |
| `results/gated_ablation/` | Per-horizon metrics and external forecast layout |
| `validation/` | Execution logs and independently verified metrics |
| `test/` | Unit tests and course notebook wrapper |
| `paper/`, `demo/`, `in_60_mins.CLIP.md` | Research paper, demonstration and blog |
| `Dockerfile`, `docker_*.sh`, `requirements.txt` | Course environment |

## Validation status

| Check | Status |
|---|---|
| Docker image build | Passed |
| CLIP API notebook | 7/7 cells, zero errors |
| Forecasting example notebook | 8/8 cells, zero errors |
| Notebook/Python AST synchronization | Both pairs passed |
| Core Docker ML suite | 18/18 passed in 13.55 seconds |
| Numerical and transformer benchmark suite | 6/6 passed in 9.70 seconds |
| Complete Docker ML suite | 24/24 passed |
| Official course Docker integration suite | 5/5 passed in 184.81 seconds |
| Total automated tests | **29/29 passed** |
| Saved forecast verification | 126/126 configurations; 29,862/29,862 records |
| Official course-helper wrapper | 5/5 passed |
| Full historical retraining | Not repeated in final environment |

See [API execution](validation/api_notebook_execution.txt), [example execution](validation/example_notebook_execution.txt), [final ML tests](validation/final_ml_tests.txt) and [verified metrics](validation/verified_metrics.csv). The final validation comprises 24 ML tests and five official course Docker integration tests, all passing. The ML suite includes 18 core tests and six numerical forecasting and PatchTST tests. The official integration suite validates Docker construction, Bash execution, command execution and both tutorial notebooks. See the [official Docker test log](validation/official_docker_tests.txt). The official suite emitted 23 nonfatal framework warnings. Tests cover date-only news alignment, missing and nonpositive prices, feature and embedding shapes, training-only preprocessing, and synthetic end-to-end execution. Real pretrained inference was additionally exercised in the notebooks.

## Reproducing the final research training

The recovered gated scripts retain their original historical execution layout. They are not standalone replacements for the small tutorial. Required inputs relative to the original research root include:

```text
fusion_v6/numerical_backbones_v1/market_prices.parquet
fusion_v5/event_memory_v1/daily_event_memory.parquet
fusion_v5/fusion_v54/clip_dabf387d2de180278532.npz
```

The exact historical caches have not been recovered into the final submission environment. Consult [the final implementation notes](experiments/final/README.md) before adapting the original Colab paths. The numerical backbone uses 24 features: five momentum windows and three volatility windows across three commodities. Each of five news windows contributes four training-fitted PCA components and two pooled log-count features. Ridge fits use training-only scaling, clipping and regularization proportional to the training count. Residuals are generated through monthly historical replay, and gate training uses only matured outcomes. The gate is nonnegative with total weight at most one. The final evaluation uses 237 common 2024 origins and targets extending into 2025.

## Reproducibility

The paper, aggregate results, historical code and demonstration are provided as research artifacts. The final gated training implementation has been recovered and syntax validated in `experiments/final/`. Saved metrics were independently verified across 126 configurations and 29,862 forecasts. Full independent historical retraining has not been completed. The extended experiments repeatedly examined a retrospective period with overlapping long-horizon targets. The 237 origins are therefore not 237 independent annual outcomes. No independent statistical significance, state-of-the-art performance, causal impact, or trading profitability is claimed.

Future work includes prospective evaluation with locked model selection, licensed timestamped news feeds, event/entity representations, multimodal chart and text features, and uncertainty-aware forecasting. A real-time crawler and chart-conditioned model are future directions, not implemented capabilities.

### AI assistance

ChatGPT assisted with research brainstorming, implementation, debugging, documentation and result interpretation. The author executed the reported experiments and validation commands, reviewed outputs and remains responsible for the methodology, code and claims. AI assistance is not a substitute for empirical verification.

## References

- Radford et al. [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020). ICML, 2021.
- Araci. [FinBERT: Financial Sentiment Analysis with Pre-trained Language Models](https://arxiv.org/abs/1908.10063). 2019.
- Brandt and Gao. [Macro fundamentals or geopolitical events? A textual analysis of news events for crude oil](https://doi.org/10.1016/j.jempfin.2019.01.007). Journal of Empirical Finance, 2019.
- Kilian. [Not All Oil Price Shocks Are Alike](https://doi.org/10.1257/aer.99.3.1053). American Economic Review, 2009.

See the [research paper](paper/GeoEnergy.pdf) and [original benchmark documentation](README_BASELINE.md) for the extended literature discussion.

## Citation

```bibtex
@misc{ashoka2026geoenergy,
  author = {Ashoka, Shashank},
  title = {GeoEnergy: Adaptive Gated Fusion of Frozen CLIP Embeddings
           for Multi-Horizon Energy Price Forecasting},
  year = {2026},
  note = {MSML610 course project, University of Maryland, College Park}
}
```

## Acknowledgments

I thank Professor Giacinto Paolo Saggese and the MSML610 teaching team for their guidance and feedback throughout this course project.

