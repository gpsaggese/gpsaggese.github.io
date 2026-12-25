# %% [markdown]
# # GeoEnergy V6.4 — archived forecast replay
# MSML610 · University of Maryland · Shashank Ashoka
#
# This is an **offline analysis of stored forecasts**; it requires no internet access, API key, CLIP checkpoint or retraining. Run from the project root or the demo folder using the supplied Docker image. The CLIP API tutorial and small live modeling example remain separate. The figures are historical, not live forecasts.
#
# The V6.4 architecture keeps a numerical backbone and adjusts its predictions via a monthly, history-calibrated semantic residual correction. A zero gate means no adjustment. Results include both successes and failures, and all three commodities and six horizons were considered.

# %%
from pathlib import Path
import sys
import matplotlib.pyplot as plt
from IPython.display import display
ROOT = next((p for p in (Path.cwd(), *Path.cwd().parents)
             if (p / "v64_report.py").is_file()), None)
if ROOT is None:
    raise FileNotFoundError("Launch within the GeoEnergy project directory.")
sys.path.insert(0, str(ROOT))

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
