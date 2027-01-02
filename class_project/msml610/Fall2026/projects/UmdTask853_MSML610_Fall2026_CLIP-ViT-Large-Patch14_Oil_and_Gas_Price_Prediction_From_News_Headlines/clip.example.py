# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # GeoEnergy: forecasting energy returns with frozen CLIP
# MSML610 · University of Maryland · Shashank Ashoka
#
# **Part A** executes a bounded real-data next-observed-quote experiment. **Part B** analyzes saved research results, not a new training run. Run from the project root. Place FRED CSVs and the recovered `news_manifest.csv` in `data/` (see README). First execution downloads CLIP weights; subsequent runs reuse the cache. No synthetic embeddings are substituted for real CLIP.

# %%
from pathlib import Path
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from threadpoolctl import threadpool_limits
from clip_features import load_or_encode_headlines, MODEL_ID
from clip_utils import build_forecast_frame, evaluate_forecasts
from forecast_utils import (read_fred_csv, read_energy_headlines, EVENT_PROMPTS,
    align_date_only_news, split_chronologically, block_bootstrap_rmse_gain)
ROOT = Path.cwd()
DATA = ROOT / "data"
RESULTS = ROOT / "results/gated_ablation"
ASSET = os.getenv("GEOENERGY_ASSET", "WTI")
SERIES = {"WTI":"DCOILWTICO", "Brent":"DCOILBRENTEU", "HenryHub":"DHHNGSP"}
START, END = pd.Timestamp("2018-01-01"), pd.Timestamp("2019-12-31")
MAX_HEADLINES = int(os.getenv("GEOENERGY_MAX_HEADLINES", "256"))
assert MAX_HEADLINES > 0
print(ASSET, MODEL_ID, START.date(), END.date(), MAX_HEADLINES)

# %% [markdown]
# ## 1. Data and coverage
# FRED spot quotes are not futures settlement prices. ABC Australian headlines and the financial-news manifest are separate sources. The latter supplies candidate oil/gas routes. The tutorial uses the manifest for modeling; ABC is profiled if available. Missing observations are not forward-filled.

# %%
prices_all = {a: read_fred_csv(DATA / f"{s}.csv", s) for a,s in SERIES.items()}
manifest = pd.read_csv(DATA / "news_manifest.csv")
manifest["published_date"] = pd.to_datetime(manifest["published_date"], errors="raise")
assert manifest[["headline_text", "published_date"]].notna().all().all()
display(pd.DataFrame([{"asset":a,"rows":len(d),"start":d.date.min(),"end":d.date.max(),
    "missing":d.price.isna().sum(),"nonpositive":d.price.le(0).sum()} for a,d in prices_all.items()]))
display(manifest.groupby("source").size().rename("headlines"))
if (DATA / "abcnews-date-text.csv").exists():
    abc = read_energy_headlines(DATA / "abcnews-date-text.csv")
    print("ABC broad energy filter:", len(abc), abc.published_date.min(), abc.published_date.max())
else:
    print("Optional ABC profile omitted: file not present")
fig, axes = plt.subplots(3,1,figsize=(10,7),sharex=True)
for ax,(a,d) in zip(axes,prices_all.items()):
    ax.plot(d.date,d.price); ax.set_ylabel(a)
axes[-1].set_xlabel("Date"); fig.tight_layout(); plt.show()

# %% [markdown]
# ## 2. Bounded experiment and temporal alignment
# The fixed 2018–2019 window avoids the 2020 negative WTI quote episode in this small demonstration; the underlying utility explicitly handles nonpositive quotes. Select at most 256 headlines using deterministic evenly spaced positions in the sorted candidate list, without looking at returns. This is a retrospective compute-budget sample, not a prospective news sampling policy; counts refer to sampled headlines only. Dates without selected news receive zeros. Date-only headlines become eligible strictly after publication. The target is the next observed log return, not necessarily the next calendar day.

# %%
prices = prices_all[ASSET].loc[lambda d:d.date.between(START,END)].copy()
route = "gas_candidate" if ASSET == "HenryHub" else "oil_candidate"
flag = manifest[route].astype(str).str.lower().isin(["true","1"])
news = manifest.loc[flag & manifest.published_date.between(START,END),
    ["published_date","headline_text"]].drop_duplicates().sort_values(["published_date","headline_text"]).reset_index(drop=True)
assert len(news)>0, "No eligible headlines in the configured window"
print("Candidate headlines:",len(news))
candidate_daily = news.groupby("published_date").size().reindex(
    pd.date_range(START, END), fill_value=0
).rename("candidate_headlines")
display(candidate_daily.describe().to_frame())
print("Calendar days with candidate headlines:", int(candidate_daily.gt(0).sum()))
if len(news)>MAX_HEADLINES:
    news = news.iloc[np.linspace(0,len(news)-1,MAX_HEADLINES,dtype=int)].reset_index(drop=True)
print("Selected headlines:",len(news))
news.groupby(news.published_date.dt.to_period("M")).size().plot.bar(figsize=(10,3),title="Sampled news per month")
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 3. Frozen semantic representations
# CLIP ViT-L/14 maps text to normalized 768-dimensional vectors. The six fixed economic prompts produce cosine similarity features, not calibrated sentiment probabilities. The text tower is frozen. The cache key includes the exact ordered texts, prompts and checkpoint name.

# %%
with threadpool_limits(limits=2):
    embeddings, prompts = load_or_encode_headlines(news, cache_dir=ROOT/".cache/huggingface", batch_size=8)
assert embeddings.shape == (len(news),768)
assert prompts.shape == (len(EVENT_PROMPTS),768)
np.testing.assert_allclose(np.linalg.norm(embeddings,axis=1),1,atol=1e-4)
print("Embedding shape:", embeddings.shape)
display(pd.DataFrame(embeddings[:5] @ prompts.T, columns=EVENT_PROMPTS))

# %% [markdown]
# ## 4. Features and chronological evaluation
# The price branch uses five lagged returns (including the origin return), five-session momentum and 20-session volatility. News features include mean daily CLIP vectors, sampled counts and prompt similarities. Training/validation/test fractions are 65/15/20 before five-row gaps. Hyperparameters are selected only within training using three expanding folds; scaling and 20-component PCA are fitted inside each fold. The validation partition is reserved, not used by this public API.

# %%
frame = build_forecast_frame(prices,news,embeddings,prompts)
parts = split_chronologically(frame)
for a,b in [("train","validation"),("validation","test")]:
    assert parts[a].target_date.max() < parts[b].date.min()
mapped = align_date_only_news(news,frame.date)
assert (mapped.date > mapped.published_date).all()
display(pd.DataFrame([{"split":k,"n":len(v),"start":v.date.min(),"end":v.date.max(),
    "news_coverage":v.has_news.mean()} for k,v in parts.items()]))
print("Frame shape:",frame.shape)

# %% [markdown]
# ## 5. Baselines and CLIP fusion
# Compare zero return, training mean, price Ridge, price plus sampled counts, price plus counts and CLIP, and the latter with economic prompt features. A shuffled-semantic control also refits the CLIP+prompt model with permuted training-day semantic vectors on covered days; counts, labels, missing-news patterns and original test rows remain unchanged. Its Ridge penalty is fixed at the real model’s training-CV-selected value. All models use identical test origins. RMSE and MAE are in log-return units. Direction accuracy excludes zero predictions and zero actual returns; zero baseline direction is undefined. Out-of-sample R² uses the training mean reference.

# %%
with threadpool_limits(limits=2):
    scores, predictions = evaluate_forecasts(frame, include_shuffle=True)
display(scores.sort_values("rmse"))
y = predictions.target_next_return.to_numpy()
for name in ["clip_ridge","clip_events_ridge"]:
    gain,lo,hi = block_bootstrap_rmse_gain(y,predictions.price_ridge.to_numpy(),predictions[name].to_numpy(),n_boot=1000)
    print(f"{name}: price minus model RMSE = {gain:.6f}, pointwise 95% interval [{lo:.6f}, {hi:.6f}]")
fig,ax=plt.subplots(figsize=(11,4))
for col in ["target_next_return","price_ridge","clip_events_ridge"]:
    ax.plot(predictions.date,predictions[col],label=col,alpha=.8)
ax.set_ylabel("Next-observed log return"); ax.legend(); fig.tight_layout(); plt.show()
scores.set_index("model").rmse.plot.bar(title="Fresh tutorial test RMSE",figsize=(9,3)); plt.tight_layout(); plt.show()

# %% [markdown]
# ### 5.1. Did the semantic features help, and when?
# The cumulative squared-error curves use identical test origins. Lower is better. The table lists the largest absolute CLIP news-model forecasts on covered origins and the sampled headlines available before those origins. These are contextual examples, **not** causal or per-headline contributions. The shuffled training control is a diagnostic placebo, not a prospective news policy.

# %%
from course_diagnostics import cumulative_squared_errors, headline_examples
errors = cumulative_squared_errors(predictions)
ax = errors[["zero", "price_ridge", "counts_ridge", "clip_events_ridge",
             "shuffled_clip_events_ridge"]].plot(figsize=(11,4))
ax.set_ylabel("Cumulative squared log-return error")
ax.set_title("Matched chronological test origins")
plt.tight_layout(); plt.show()
display(headline_examples(predictions, mapped, n=5))
print("Largest forecasts above show context, not individual headline attribution.")

# %% [markdown]
# ## 6. Final GeoEnergy research architecture (saved evaluation)
# The recovered implementations in `experiments/final/` extend the tutorial to 24 numerical features, five prior-day news windows (7, 30, 90, 180, 365 calendar days), four PCA components per window and explicit counts. Monthly expanding price Ridge forecasts are corrected by a residual model fitted to matured historical replay errors. Nonnegative regularized gates constrain the residual contribution. The final forecast is price prediction plus gated residual correction. This is a separate historical experiment; the preceding tutorial does not train that gate.

# %%
horizons = [1,5,21,63,126,252]
research = pd.concat([pd.read_csv(RESULTS/str(h)/"metrics.csv").assign(h=h) for h in horizons],ignore_index=True)
assert len(research)==126 and not research.duplicated(["asset","h","model"]).any()
assert research.n.eq(237).all()
wide = research.pivot(index=["asset","h"],columns="model",values="rmse")
gains = (100*(1-wide.gated_news/wide.price_full)).unstack("asset").reindex(horizons)
display(gains.round(4))
fig,ax=plt.subplots(figsize=(7,4))
im=ax.imshow(gains.to_numpy(),aspect="auto",cmap="RdBu",vmin=-25,vmax=25)
ax.set_xticks(range(len(gains.columns)),gains.columns); ax.set_yticks(range(6),horizons)
ax.set_ylabel("Horizon (sessions)"); ax.set_title("Saved RMSE reduction vs price-only (%)")
for i in range(6):
    for j in range(len(gains.columns)): ax.text(j,i,f"{gains.iloc[i,j]:.2f}",ha="center",va="center")
fig.colorbar(im,ax=ax); fig.tight_layout(); plt.show()
annual=wide.xs(252,level="h")
display(annual)
annual.T.plot.bar(figsize=(12,4),title="Saved annual ablation RMSE"); plt.ylabel("Log-return RMSE"); plt.tight_layout(); plt.show()

# %% [markdown]
# ## 7. Forecast-level verification and case study
# If the six historical forecast CSVs are available locally, independently verify all 29,862 records using the supplied verifier and visualize WTI annual predictions. Otherwise the aggregate research tables remain usable. No missing forecasts are fabricated.

# %%
if all((RESULTS/str(h)/"forecasts.csv").is_file() for h in horizons):
    from verify_results import verify
    verify(RESULTS)
    f=pd.read_csv(RESULTS/"252/forecasts.csv",parse_dates=["origin"])
    f=f.loc[f.asset.eq("WTI") & f.model.isin(["price_full","gated_news"])]
    pred=f.pivot(index="origin",columns="model",values="prediction")
    pred["actual"]=f.groupby("origin").actual.first()
    pred.plot(figsize=(11,4),title="Saved WTI annual forecasts: 2024 origins")
    plt.ylabel("252-session log return"); plt.tight_layout(); plt.show()
else:
    print("Forecast-level verification skipped: external historical CSVs not present")

# %% [markdown]
# ## 8. Interpretation and limitations
# The saved annual experiment improves over price-only Ridge for all three assets, while short-horizon gains are negligible or negative. Some annual controls outperform gated news for Henry Hub. Long-horizon targets overlap and the retrospective period was repeatedly examined; these are not independent prospective tests or evidence of state-of-the-art performance. The bounded tutorial may improve or worsen RMSE and does not reproduce the full research corpus. CLIP was trained on image captions rather than financial news; date-only headlines and FRED observation dates do not establish real-time availability. See `experiments/final/README.md` for missing historical caches and `demo/GeoEnergy_Demo.ipynb` for the separate June 2025 case study.

# %% [markdown]
# ## 9. V6.4: stronger numerical forecasts with adaptive CLIP residual correction
#
# The experiment above remains a small, executable CLIP tutorial. The following is the **separate archived V6.4 research experiment**, not a retraining of that tutorial. The frozen V9 numerical expert combines candidate numerical models on rolling historical folds; the news arm retains the frozen CLIP text tower, five temporal windows (7, 30, 90, 180, 365 calendar days), training-only four-component PCA per window, residual Ridge and a monthly gate. The gate only uses matured historical forecast errors.
#
# For a commodity and horizon, the final log-return prediction is
#
# $$\widehat{y}_{t,h}=f_{\theta}(X_t)+\alpha_{t,h}g_{\phi}(Z_t),\qquad 0\leq\alpha_{t,h}\leq1.$$
#
# Price forecasts are reconstructed as $\widehat P_{t+h}=P_t\exp(\widehat y_{t,h})$. CLIP-only, counts-only and combined-news variants share the same frozen numerical baseline. The archive starts in 2021, and the 2024–2025 evaluation is exploratory (previously examined; overlapping targets). It is not proof of a prospective or state-of-the-art forecasting advantage. The expanded historical article experiment is not part of these results.
#

# %%
from v64_report import (load_archive, verify_archive, gain_table, plot_gains,
                        replay_table, plot_replay)
v64_check = verify_archive(ROOT)
print(v64_check)
v64_forecasts, v64_scores, v64_pairs, v64_protocol = load_archive(ROOT)
display(gain_table(v64_scores).round(3))


# %% [markdown]
# ### 9.1. Ablation: when does news reduce error?
#
# Positive values indicate lower log-return RMSE than the frozen V9 expert. The plot retains all horizons and three commodities, including zero or negative improvements. A CLIP-only gain compared with the numerical baseline is distinct from a gain from adding CLIP to an existing headline-count model. The latter is examined by the paired combined-news versus counts comparison. Intervals are pointwise block-bootstrap intervals taken from the saved experiment, not recomputed by this notebook.

# %%
plot_gains(v64_scores)
plt.show()
v64_incremental = v64_pairs.loc[
    v64_pairs.period.eq("exploratory_test") & v64_pairs.scope.eq("all") &
    v64_pairs.model.eq("gated_news") & v64_pairs.reference.eq("gated_counts"),
    ["asset","h","n","gain_pct","lo95","hi95"]]
display(v64_incremental.round(4))


# %% [markdown]
# ### 9.2. Recorded forecast replay
#
# Choose a commodity and horizon. The numerical prediction and both gated CLIP corrections are reconstructed from the saved forecast rows; the actual price is the later observed quote. The x-axis is the **target date**, not the forecast issue date. This is not live news crawling or a counterfactual geopolitical simulation. The archived aggregate vector does not identify which individual headline caused a particular correction.

# %%
V64_ASSET, V64_HORIZON = "Brent", 126
plot_replay(v64_forecasts, V64_ASSET, V64_HORIZON)
plt.show()
v64_replay = replay_table(v64_forecasts, V64_ASSET, V64_HORIZON)
display(v64_replay[["origin","target_end","actual_price","numerical_price",
                    "gated_clip_only_price","gated_news_price","weight_clip_only",
                    "weight_news","news_adjustment_logreturn"]].tail(10).round(5))

