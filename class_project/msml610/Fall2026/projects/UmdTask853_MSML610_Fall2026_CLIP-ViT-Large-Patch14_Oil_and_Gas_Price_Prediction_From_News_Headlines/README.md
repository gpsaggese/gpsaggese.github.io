<div align="center">

# GeoEnergy

### Adaptive Gated Fusion of Frozen CLIP Embeddings for Multi-Horizon Energy Price Forecasting

**Shashank Ashoka**  
University of Maryland, College Park  
MSML610 — Advanced Machine Learning · Fall 2026

[![Paper](https://img.shields.io/badge/Research-Paper-444444)](paper/GeoEnergy.pdf)
[![Demo](https://img.shields.io/badge/Jupyter-Demo-444444)](demo/GeoEnergy_Demo.ipynb)
[![Results](https://img.shields.io/badge/Evaluation-Results-444444)](results/gated_ablation/metrics.csv)
[![Tests](https://img.shields.io/badge/Local%20ML%20tests-16%2F16-39734e)](validation/unit_tests.txt)

[Overview](#overview) · [Method](#method) · [Data](#datasets) · [Results](#experimental-results) · [Ablations](#ablation-study) · [Installation](#installation) · [Reproducibility](#reproducibility)

</div>

## Overview

Commodity returns are difficult to forecast from historical prices alone. GeoEnergy investigates whether frozen vision-language text representations provide complementary information about energy-market developments, and whether their contribution varies with commodity and forecasting horizon.

The framework combines frozen CLIP ViT-L/14 headline embeddings, multi-scale temporal aggregation, numerical market features, and adaptive gated residual fusion. The extended retrospective evaluation covers WTI crude oil, Brent crude oil, and Henry Hub natural gas at six horizons. The principal finding is horizon-dependent: short-horizon gains are negligible, while the selected gated model reduces annual RMSE relative to the full-history price-only baseline for all three commodities. These results are exploratory rather than evidence of a prospective trading advantage.

| Assets | Forecast horizons (sessions) | Configurations | Common origins per configuration |
|:---:|:---:|:---:|:---:|
| 3 | 1, 5, 21, 63, 126, 252 | 126 | 237 |

**Research materials:** [Paper](paper/GeoEnergy.pdf) · [Demonstration notebook](demo/GeoEnergy_Demo.ipynb) · [Complete metrics](results/gated_ablation/metrics.csv) · [Ablation results](results/gated_ablation/ablation.csv) · [Original course benchmark](README_BASELINE.md).

Course tracking: [Master issue #853](https://github.com/gpsaggese/gpsaggese.github.io/issues/853) · [Initial implementation PR #863](https://github.com/gpsaggese/gpsaggese.github.io/pull/863).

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

*Conceptual architecture of the extended framework; the exact final gated training source remains a recovery limitation.*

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

## Experimental results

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

[Full metrics CSV](results/gated_ablation/metrics.csv) · [Full ablation CSV](results/gated_ablation/ablation.csv).

## Interactive demonstration

Open [GeoEnergy_Demo.ipynb](demo/GeoEnergy_Demo.ipynb) in Jupyter or Google Colab. The notebook contrasts historical price-only and news-conditioned predictions around the June 2025 geopolitical escalation, and separately visualizes annual gated predictions on the 2024 common origins. It uses saved forecasts, with an optional live FRED-based linear baseline; it is not a full retraining pipeline. The event-window results are mixed and should not be interpreted as causal evidence. The recorded video is a separate deliverable.

## Repository structure

```text
.
├── README.md
├── README_BASELINE.md          # Original course benchmark and detailed audits
├── paper/GeoEnergy.pdf
├── demo/GeoEnergy_Demo.ipynb
├── experiments/
│   ├── archive/               # Historical experimental implementations
│   ├── recovered/             # Recovered source files
│   └── notebooks/             # Historical Colab notebooks
├── results/gated_ablation/    # Aggregate and per-horizon evaluation metrics
├── news_fusion/               # Original news preparation, encoding and forecasting
├── price_only_benchmarks/     # Numerical forecasting baselines
├── msml610_source_audit/      # Source extraction and audit utilities
├── clip.API.ipynb
├── clip.example.ipynb
├── clip_features.py
├── forecast_utils.py
├── test/
├── validation/                # Local validation logs
├── Dockerfile
├── requirements.txt
└── requirements-tested.txt   # Snapshot of tested local Python environment
```

Historical experiment scripts may require their original Google Drive layout, cached representations, credentials for authorized data access, and additional optional dependencies. They are not all standalone entry points.

## Installation

### Local CPU environment

From the project directory, use Python 3.12 and a fresh virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check
```

The verified local test environment used Python 3.12.3, PyTorch 2.7.1+cpu, Transformers 4.53.2 and pytest 9.2.0. `requirements-tested.txt` records the local package snapshot; CPU PyTorch wheels require the corresponding PyTorch package index. The commands above are setup instructions, not a claim of a newly verified clean installation.

### Course Docker environment

```bash
bash docker_build.sh
bash docker_jupyter.sh
```

The Dockerfile and dependencies were updated for CPU PyTorch and the core ML pipeline. The updated image build and container execution have not yet been verified. The course infrastructure test also requires unavailable helper modules.

### Verified local test suite

```bash
python -m pytest \
  test/test_forecast_utils.py \
  test/test_news_fusion.py \
  test/test_clip_features.py \
  --noconftest -q
```

| Validation | Result |
|---|---|
| Python / notebook structural checks | 46/46 passed |
| Local forecasting, news fusion and CLIP tests | 16/16 passed |
| Local package dependency check | No broken requirements |
| Updated Docker container validation | Pending |

Tests cover temporal alignment, nonpositive and missing price handling, date-only news leakage prevention, expanding-window cross-validation, training-only PCA, deduplication, embedding shapes, and synthetic end-to-end forecasting. The encoder test uses a stub; it does not independently validate full pretrained model inference.

## Reproducibility

The paper, aggregate results, historical code and demonstration are provided as research artifacts. The exact final gated training implementation remains a source-recovery limitation; full independent retraining and forecast-level metric verification have not been completed. The extended experiments repeatedly examined a retrospective period with overlapping long-horizon targets. The 237 origins are therefore not 237 independent annual outcomes. No independent statistical significance, state-of-the-art performance, causal impact, or trading profitability is claimed.

Future work includes prospective evaluation, licensed timestamped news feeds, event/entity representations, multimodal chart and text features, and uncertainty-aware forecasting.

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
