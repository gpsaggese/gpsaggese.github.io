# GeoEnergy: Final Research Implementation

This directory preserves the original annual gated residual
forecasting and multi-horizon ablation implementations.

## Files

- GeoEnergy_Annual_Gated.ipynb: Original annual experiment.
- GeoEnergy_Annual_Gated.py: Extracted reusable implementation.
- GeoEnergy_Gated_Ablation.ipynb: Final multi-horizon experiment.
- GeoEnergy_Gated_Ablation.py: Extracted reusable implementation.

## Required historical inputs

Paths relative to the original GeoEnergy research data root:

- fusion_v6/numerical_backbones_v1/market_prices.parquet
- fusion_v5/event_memory_v1/daily_event_memory.parquet
- fusion_v5/fusion_v54/clip_dabf387d2de180278532.npz

These historical inputs are not distributed in Git.

## Evaluation protocol

- Monthly expanding-window training.
- Training outcomes must mature before the forecast cutoff.
- News information is aligned through the previous calendar day.
- PCA is fitted using eligible historical training observations.
- Nonnegative regularized residual gates.
- Common 2024 forecast origins across six horizons.
- Seven model configurations without optional macro features.

## Reproducibility status

Original implementation recovered and syntax validated.
Saved forecast metrics independently verified.
Full historical retraining has not been repeated in the
final submission environment.

The evaluation is retrospective, with overlapping outcomes,
and does not establish independent statistical significance
or state-of-the-art performance.


## V6.4 extension

The newer frozen-V9-backbone experiment is documented in [v64/README.md](v64/README.md). Its archived forecasts, metrics and paired comparisons live under `results/v64/`. The prior annual experiment above is unchanged.
