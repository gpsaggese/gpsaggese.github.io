# %% [markdown]
# # GeoEnergy — Research journey
# **MSML610 · Shashank Ashoka · Research project**
#
# **Research question:** Can frozen CLIP representations of energy headlines improve future log-return forecasts beyond strong numerical models?
#
# The training experiments have been saved; the cells below calculate tables and regenerate figures live from archived results. The original CLIP API and bounded training notebook are separate. No GPU, training or network is needed for this research walkthrough.
#
# **Important:** Earlier experiments use different datasets/splits and sometimes different price/return targets. Only compare models within the indicated split and task. The V6.4 evaluation is exploratory, not an untouched prospective test.

# %%
from pathlib import Path
import sys
from IPython.display import display
import matplotlib.pyplot as plt
ROOT = Path.cwd()
if not (ROOT / "research_journey.py").exists():
    ROOT = ROOT.parent
assert (ROOT / "research_journey.py").exists(), "Open notebook inside the project root or demo folder."
sys.path.insert(0, str(ROOT))
import research_journey as journey
from v64_report import load_archive, verify_archive
evidence = journey.evidence(ROOT)
print(f"{len(evidence)} recorded evidence tables verified by SHA-256")

# %% [markdown]
# ## 1. Numerical modeling before news
# We tested DLinear, PatchTST, iTransformer, TimeXer, TimeMixer and ensembles. The numerical expert is essential: the headline branch must improve a strong reference, not replace it. These are recorded log-return RMSE values on the same retrospective split within this experiment.

# %%
display(journey.backbone_table(evidence,"WTI").round(6))
display(journey.backbone_table(evidence,"HenryHub").round(6))

# %% [markdown]
# ## 2. Encoder comparisons
# V6 compared price-only, counts, frozen CLIP and oil-specific CrudeBERT sentiment/embeddings. These are separate from the later V9/V10 numerical-expert experiments. The column labels are forecast horizons in quote sessions; the rows come from one archived experiment.

# %%
display(journey.encoder_table(evidence,"WTI").round(6))
display(journey.encoder_table(evidence,"HenryHub").round(6))
journey.plot_prior(evidence)
plt.show()

# %% [markdown]
# ## 3. Financial-domain FinBERT
# The separate paper-aligned retrospective STL experiment compared a no-text model with FinBERT and CLIP. This table was transcribed from the recorded console results; raw forecasts were not supplied for independent recalculation. Units are **price RMSE in USD/barrel**, not returns. Retrospective decomposition is not a causal forecasting protocol and cannot establish SOTA.

# %%
display(evidence["finbert_stl_console"].round(4))
journey.plot_finbert(evidence)
plt.show()

# %% [markdown]
# ## 4. Design iterations (V2–V9)
# The table shows one named architecture and a reference from each recorded WTI next-session run. It is not a ranking between versions: origins, feature coverage and training protocols differ. Negative gain indicates higher error. In V6.2 the reference is the matched feature control, not price-only.

# %%
display(journey.matched_stages(evidence,asset="WTI",h=1).round(6))
qwen=evidence["v92"]
display(qwen[(qwen.asset=="HenryHub")&(qwen.horizon==5)&(qwen.task=="return")&
             (qwen.split=="retrospective")][["model","RMSE","RMSE_gain_pct"]].round(6))

# %% [markdown]
# ### Matched V10 comparison
# The later V10 core run included CLIP/CrudeBERT. Optional FinBERT-plus-CrudeBERT variants are present in the code, but core-run output does not establish that the optional variants were executed. Do not claim measured results for them. The table below uses the recorded V10 intersection with V6.4, not a new fit.

# %%
display(journey.v10_table(ROOT).round(6))

# %% [markdown]
# ## 5. V6.4 — the selected architecture
# The frozen V9 numerical expert produces the initial return. The frozen CLIP text tower encodes headlines; daily pools are aggregated over 7/30/90/180/365-day windows. Training-only PCA and a residual Ridge model predict a correction. A commodity- and horizon-specific monthly gate controls how much to trust the correction using matured past forecast errors.
#
# The saved forecast archive covers 2021–2025, and the evaluation shown below uses 2024–2025 forecast origins whose targets also mature within this interval. Training and targets are temporally constrained. Verification here independently recomputes errors and gate arithmetic, not training.

# %%
print(verify_archive(ROOT))
forecasts, scores, paired, protocol = load_archive(ROOT)
display(journey.v64_table(scores).round(6))

# %% [markdown]
# ## 6. Forest plot and complete controls
# The forest plot uses saved paired block-bootstrap 95% intervals; open markers mean intervals are unavailable. Positive values indicate lower error. The all-controls figure includes no-change, price residual, counts, CLIP only, combined features and ungated news.

# %%
journey.plot_forest(scores)
plt.show()
journey.plot_controls(scores)
plt.show()
journey.plot_incremental(paired)
plt.show()
display(paired.query("period == 'exploratory_test' and scope == 'all' and model == 'gated_news' and reference == 'gated_counts'").round(4))

# %% [markdown]
# ## 7. Does news help on large price moves?
# A large outcome means absolute realized return above the 75th percentile of matured development outcomes (before 2024) for that asset/horizon. Groups are defined from realized targets, so this is an ex-post diagnostic, not a deployable triggering rule. The groups can be small or empty; these conditional gains have no confidence intervals and do not establish a reliably larger effect. All horizons are shown in the table, and the graph compares the course's one-session horizon with an illustrative 63-session horizon.

# %%
display(journey.movement_table(forecasts).round(5))
journey.plot_movement(forecasts)
plt.show()

# %% [markdown]
# ## 8. Price forecasts in market units
# Each prediction is converted from cumulative log return to price using the observed origin quote. Lines are drawn at the target date and compared with the realized FRED/EIA spot quote. Bottom panels show cumulative paired squared-error savings. This is a historical forecast replay, not a prediction for future dates. No external forecast chart is treated as a quantitative baseline unless its original issue dates, units, targets and asset definitions match.

# %%
for asset,h in [("Brent",126),("WTI",126),("HenryHub",252)]:
    journey.plot_forecast(forecasts,asset,h)
    plt.show()

# %% [markdown]
# ## 9. Conclusions
# - Short-horizon improvements are limited; no-change and numerical forecasting are challenging controls.
# - Selected longer-horizon oil configurations and the annual Henry Hub combined-news configuration improve over V9. The annual interval is unavailable because targets overlap heavily.
# - CLIP semantics and coverage counts are different signals; a gated combined branch does not always outperform either branch alone.
# - Later data-source expansion checks did not establish a consistent improvement and are not included in the frozen V6.4 protocol; the report presents selected, documented research experiments, not an exhaustive experiment ledger.
# - No causal, real-time or state-of-the-art claim.

