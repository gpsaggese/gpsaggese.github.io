# EnergyLab | MSML610 Project 4
Can frozen headline embeddings improve next-observation WTI and Henry Hub spot log returns? This is a private research checkpoint. Keep the supplied FNSPID-derived text and vectors out of public repositories pending a redistribution review.

## Run
Extract the ZIP. Open Start_Here.ipynb in the extracted EnergyLab folder, or upload that notebook to Colab and select the original zip when prompted. For a local Python 3.11/3.12 environment with dependencies installed, run from EnergyLab:

    python -m pip install -r requirements.txt
    python forecast.py

The reference outputs in results/ are preserved. New outputs go in rerun/. inputs.json fingerprints the four inputs. The included run starts from 12,191 preselected headlines and 768-dimensional unit vectors joined by unique ID. No raw FNSPID collection or reconstruction of upstream candidate filters is included. Candidate flags can overlap. Historical data source names are taken from the supplied manifest and price files. See https://fred.stlouisfed.org/series/DCOILWTICO and https://fred.stlouisfed.org/series/DHHNGSP.

## Encoder provenance
The supplied vectors have no checkpoint metadata. Their dimensionality is compatible with CLIP ViT-L/14 but does not establish origin. For a documented run with zero-shot prompt features, use an internet-connected GPU environment:

    python -m pip install torch pillow "transformers>=4.46,<5"
    python encode.py
    python forecast.py --cache verified.npz --out verified_results

This optional stage was not run here. It uses frozen openai/clip-vit-large-patch14, truncates long texts at 77 tokens and averages normalized headline-to-prompt similarities by date. CLIP was pretrained on image-text pairs, which may miss financial nuances. Neither run uses chart images.

## Protocol
Forecast log(P_target/P_previous) before each target date, using the previous observed price and headlines strictly dated before the target. Each headline maps to the first subsequent observed price date, including weekend carryover. Date-only publication and final-vintage spot files make this a retrospective benchmark. Real-time work requires first-seen timestamps, release vintages and a fixed timezone. Nonpositive prices invalidate adjacent returns and windows requiring those returns. Cold-start prices are available before news begins. The end date is truncated to available news coverage.

Train through 2018. Choose Ridge penalty separately per model on four expanding folds forecasting 2015–18, minimizing average fold MSE. Omit five eligible observations before each boundary. Validate 2019–21. Refit on retained training and validation observations for 2022–23. The five-observation boundary gaps remain excluded from fitting. Past observations in gaps remain available for lags. Scaling and PCA are fitted separately within each training window. The test period was evaluated in this run and is now exploratory for further model development. Prior use of these dates in other work cannot be excluded.

## Model key
- zero and mean predict zero and the fitting sample mean.
- price uses five lagged log returns, five-return momentum and 20-return volatility.
- count_model adds log headline count. clip adds 20 PCA features from daily pooled vectors. Missing news gets a zero PCA vector. shuffled permutes only active training dates with a fixed seed, preserving coverage. A single shuffle is a diagnostic.
- events adds log counts for disruption, recovery, macro fundamentals, physical balance and all candidates, their prior exponential averages with 10-observation half-life, and current deviations multiplied by a capped volatility ratio. clip_events adds the same block to clip. These are unsigned keyword proxies. No learned router, cross-attention, or causal attribution is claimed.
- prompts appears only after the optional encoder run.

## Read the outputs
scores.csv gives RMSE and MAE in decimal log returns, out-of-sample R² relative to the fitted mean, and exact sign agreement (zero forecast benchmark omitted for direction). Gain is price RMSE minus model RMSE. Intervals use 3,000 paired circular block resamples of ten observations each, conditional on the fitted forecasts and unadjusted for multiple comparisons. Fold errors, alignment, predictions, cumulative error plots and all headlines associated with ten large absolute combined-versus-price forecast differences on active days are included. Revisions reflect refitting as well as features. Individual stories cannot be credited with the change.

WTI had news on 484/490 test dates, Henry Hub on 455/490. Plain cached embeddings increased test RMSE on both. WTI combined gain was approximately 0.0000153 (95% interval −0.0000030 to 0.000033), and its validation gain was negative. Henry Hub combined gain was −0.000640 (−0.001215 to −0.000127). There is no reliable incremental gain here. The result for the combined model does not isolate CLIP. See the events-only comparator. Large penalties near the grid edge imply strong shrinkage.

## Capstone experiment
1. Freeze this run. Label a training-only sample for duplicate stories, price recaps, affected geography, producer versus consumer, announcement versus physical change and planned effective date. Two September 18, 2023 headlines refer to the same Australian LNG restart. Use this as an audit example only.
2. Build a point-in-time dataset with newer independent news, separate regional benchmarks and publication-time inventory/weather data. Keep later dates unseen until specifications are frozen. Extend history if feasible.
3. Compare count and event baselines with local versus historical text routing and numerical-query cross-attention. Include a no-text path, duplicated-news controls and ablations on identical dates. Evaluate 1, 5 and 20 observation returns and volatility separately. Use horizon-appropriate purge gaps and uncertainty estimates. Distinguish contemporaneous response from future predictability.
4. An industry pilot could evaluate weekly forecast intervals for a specified regional procurement benchmark. Agree on forecast cutoff, delivery horizon, cost of errors and interval coverage with a partner. No company partnership or state-of-the-art result is established.

Research inspiration: Brandt & Gao (2019), doi:10.1016/j.jempfin.2019.01.007; GLoR-Forecast, doi:10.1038/s41598-026-67974-0; TTCA, doi:10.3390/electronics15081734. Their tasks and evaluation protocols differ from this benchmark.
