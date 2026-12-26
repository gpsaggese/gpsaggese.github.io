# GeoEnergy V6.4: frozen V9 numerical expert + original CLIP residual/gate

This is a **separate, completed retrospective experiment**, not a replacement for the existing small CLIP API/tutorial or the earlier annual gated experiments. V6.4 uses the original V6 GDELT CLIP aggregate archive and numerical forecasts from the V9 phase-1 run identified in the archived protocol (20261220T191731464436Z).

## Architecture and time ordering

- Numerical expert: historical spot-price features, several Ridge candidates; the V9 source also supports a lagged fundamentals candidate and compact yearly LSTM candidate. Quarterly weights are based on matured forecast errors. No text enters the numerical expert.
- News expert: frozen ViT-L/14 text tower, 768-dimensional text embeddings, five prior-calendar-day windows of 7, 30, 90, 180 and 365 days, 80% archive coverage threshold. Each window's embedding receives training-only four-component PCA. Counts contribute ten features in the combined arm.
- Monthly residual Ridge: train-only scaling and penalty 4 × n; at least 50 matured training residuals. The residual is actual log return minus the saved numerical expert forecast.
- Monthly gate: nonnegative Ridge fitted only on prior matured out-of-sample residual predictions, bounded at one, requiring at least 40 observations. Missing news or an unavailable correction falls back to the numerical prediction.
- Final return forecast: numerical return + gate × residual; reconstruct the target quote as origin quote × exp(predicted log return). No interpolated target prices.
- Six horizons in shared observed quote sessions: 1, 5, 21, 63, 126 and 252. Evaluation is 2024–2025 exploratory; origins and outcome dates must both lie within the corresponding scoring period.

## Run the saved-result demo (offline)

From the project root:

```bash
python v64_report.py
python -m pytest -q test/test_v64_archive.py
```

Open `demo/GeoEnergy_V64_Demo.ipynb` or the appended V6.4 section of `clip.example.ipynb`. No model download is required for the standalone replay. The API tutorial and the runnable bounded example retain their original data/checkpoint requirements.

## Replay the full historical research code (external inputs required)

The archived programs preserve their source implementation. Set RESEARCH_ROOT to a directory containing the following original paths, not simply this project directory. Exact SHA-256 identities of the actual V6.4 inputs are recorded in `results/v64/protocol.json`. Historical inputs are not redistributed here.

```text
fusion_v9_event/phase1_numerical/20261220T191731464436Z/
  protocol.json
  numerical_oos_residuals.csv.gz
fusion_v5/event_memory_v1/daily_event_memory.parquet
fusion_v5/fusion_v54/clip_dabf387d2de180278532.npz
fusion_v6/numerical_backbones_v1/market_prices.parquet
```

```bash
python experiments/final/v64/GeoEnergy_V64_V9_Backbone.py --self-test
python experiments/final/v64/GeoEnergy_V64_V9_Backbone.py \
    --root "$RESEARCH_ROOT" \
    --phase1 "$RESEARCH_ROOT/fusion_v9_event/phase1_numerical/20261220T191731464436Z" \
    --run-dir "$RESEARCH_ROOT/replay_v64_new"
```

For re-fitting the numerical expert, the source `GeoEnergy_V9_Numerical_Expert.py --help` documents inputs, replay dates, optional fundamentals and LSTM training. Exact reproduction requires the original numerical-phase protocol and frozen inputs; the provided V6.4 archive is not sufficient to recreate these. We do not claim independent end-to-end retraining. The optional archive-comparison branch additionally requires the earlier V6 and V10 archives; their point estimates are included for historical reference but not independently reconstructed in this package.

## Results and limitations

`results/v64/` contains all five original output files. The offline verifier recomputes 882 score rows and 630 paired point estimates from 21,996 forecast rows; the reported pointwise block-bootstrap intervals are archived rather than recomputed. It verifies the gate arithmetic, missing-news fallback, return/price identity and calendar constraints. Long-horizon targets overlap, so the apparent number of origins substantially exceeds the number of independent outcome blocks. The test period was previously examined; no SOTA, trading profitability or causal event claim is warranted. CLIP-only medium-term improvements are much larger than combined-news gains in some cases, and gains do not occur consistently at every horizon. We retain all variants and horizons; the expanded historical article experiment is not included in these results.

The files contain aggregate forecasts and no article text. Data acquisition and rights remain separate from the published experiment.
