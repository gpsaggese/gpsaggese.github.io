## Final V6.4 extension and matched evaluation

GeoEnergy V6.4 retains the frozen OpenAI CLIP ViT-L/14 text tower and original residual-gated fusion design, but replaces the numerical forecast with the frozen V9 expanding-replay numerical expert. The V9 framework uses quarterly Ridge refits and annual compact LSTM candidates when enabled; candidate weights are estimated from matured historical forecast errors. The text branch pools 768-dimensional headline embeddings on five trailing calendar windows (7, 30, 90, 180 and 365 days), uses training-only PCA and log coverage counts, and predicts the residual rather than the complete return. A constrained monthly gate controls the correction for each commodity and horizon.

The 2024–2025 evaluation uses the same numerical forecasts and realized targets for all news arms, discarding origins whose targets do not mature within the period. It is a retrospective, exploratory evaluation, not an untouched test. The forecast archive contains 21,996 rows across 2021–2025; 882 metric rows and 630 paired point estimates were recomputed from the archived predictions. Positive relative RMSE reduction means lower forecasting error; it is not a commodity price change or investment return.

Selected results: the CLIP-only correction reduces Brent 126-session RMSE by 13.24% (pointwise 95% interval 6.38–19.14%) and WTI 126-session RMSE by 9.87% (4.65–16.60%). Brent 63-session gain is 3.79% (0.89–6.22%). Henry Hub combined-news RMSE decreases by 11.88% at 252 sessions, but an interval is unavailable because fewer than two horizon-length blocks are available. At one session, news adds essentially no improvement. These results are not uniform: ungated and combined-news configurations may degrade performance. The 21-session CLIP-plus-counts branch improves over counts-only by 0.70% for Brent (0.06–1.60%) and 0.73% for WTI (0.18–1.51%), even though these branches do not substantially improve over the numerical forecast. All intervals are pointwise and overlap in targets; repeated exploration, coverage variation and multiple comparisons limit inference.

The realized-move diagnostic uses the asset/horizon-specific 75th percentile of absolute outcomes that matured before 2024. At 63 sessions, CLIP-only gains for WTI are 4.16% (29 large outcomes) versus 2.46% (397 other outcomes), and Brent gains are 4.32% (23 large outcomes) versus 3.59% (403 others). Henry Hub has no CLIP-only gain in either 63-session group. One-session gains remain negligible. Because the labels use realized outcomes and no subgroup uncertainty is estimated, this is descriptive, not evidence that large future moves are predictably identified. Some longer-horizon groups are empty.

We present selected, documented experiments and a frozen final architecture rather than claim a comprehensive model-selection protocol. Subsequent exploratory data-source expansion did not establish consistent improvements. The final V6.4 study does not claim a prospective or state-of-the-art advantage, a causal contribution of specific news items, or a live forecast service.

### All matched RMSE results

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

![Forest plot](figures/v64_forest.png)

![Ablations](figures/v64_controls.png)

![Incremental CLIP](figures/v64_incremental_clip.png)
