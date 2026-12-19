# %% [markdown]
# # Do price-based sentiment labels learn the future, or the reaction?
#
# Author: @ypeng12, MSML610 Fall 2026, research project, course issue #861.
#
# Usual sentiment models learn from people who mark a sentence as positive or
# negative. This project uses the stock's own price response as the label. The
# notebook answers five questions:
#
# 1. Does a text model trained on price labels read real content in news?
# 2. Is that content still useful after the market has opened?
# 3. What happened when BERT itself was fine-tuned on price labels?
# 4. How many large moves can be explained by earlier news, and how often does
#    the attributor explain a move that did not happen?
# 5. Can sentiment that builds up over many days guide a trading strategy?
#
# Every cell runs offline, without keys. Article text and prices are not
# shipped: the inputs are derived ranks, daily counts and published results.

# %%
import matplotlib.pyplot as plt
import pandas as pd

import financial_sentiment_utils as utils
import price_label_study as plst

pd.options.display.float_format = "{:.4f}".format

# %% [markdown]
# ## 1. The out-of-sample events
#
# One row is one stock on one trading day, with company news published between
# 16:00 ET on the previous session and 09:25 ET. Models were refit each month
# on earlier sessions only. Values are ranks within a session.

# %%
ranks = plst.load_ranks()
print("events:", len(ranks))
print("sessions:", ranks["session"].nunique())
print("companies:", ranks["symbol"].nunique())
print("period:", ranks["session"].min(), "to", ranks["session"].max())
ranks.head(3)

# %% [markdown]
# ## 2. Which model orders stocks best at the open?
#
# The score is the daily Spearman correlation between the model's ranking and
# the ranking of overnight excess returns, averaged over sessions. A value of 0
# means no skill. The ridge model only differs from FinBERT and the dictionary
# in where its labels came from: prices instead of people.

# %%
gap = plst.compare_models(ranks, "gap_ex")
gap

# %% [markdown]
# **Two checks on memorization.** The "unseen firms" model never saw any news of
# the company that it scores. "Firm average only" ignores the text and predicts
# each company's past average. If the text model only recognized names, the first
# would fail and the second would do well.

# %% [markdown]
# ## 3. Is the signal still there after the open?
#
# The same scores are now compared with the return from the open to the close.
# This is the part that somebody could still trade after reading the news.

# %%
after = plst.compare_models(ranks, "o1_ex")
after

# %%
plst.plot_model_comparison(gap, after)
plt.show()

# %%
plst.plot_cumulative_ic(
    ranks, ["ridge_gap_ex", "lm", "finbert_headline", "firm_gap_ex"]
)
plt.show()

# %% [markdown]
# The text model learns content, but the opening price already contains it. A
# price label therefore teaches a model to describe the market's reaction, which
# is different from teaching it to forecast.

# %% [markdown]
# ### The recomputed numbers match the reported ones

# %%
reported = plst.load_reported("price_label_study")["table"]
for label, table in (("gap_ex", gap), ("o1_ex", after)):
    for key, name in (
        ("ridge_gap_label", "Price-label ridge"),
        ("finbert_headline", "FinBERT (headline)"),
        ("lm", "Loughran-McDonald"),
    ):
        difference = abs(
            table.loc[name, "mean_rank_ic"] - reported[label][key]["ic"]
        )
        assert difference < 1e-4, (label, name, difference)
print("All checked values agree to 4 decimals")

# %% [markdown]
# ## 4. Fine-tuning BERT on price labels
#
# The earlier 2023 experiment fine-tuned the last encoder layer of BERT with a
# regression head: 272 training and 154 test rows for three companies. This cell
# loads the saved result and does not retrain the network. Errors are in
# percentage points, and `train_mean` is the benchmark to beat.

# %%
bert, strategy, _ = utils.load_evidence()
models_2023 = pd.DataFrame(utils.model_comparison(bert))
assert len(models_2023) == 27
models_2023.pivot(index="model", columns="company", values="MAE_pp")

# %%
models_2023.pivot(index="model", columns="company", values="direction_accuracy")

# %% [markdown]
# BERT beats the training mean for one company out of three. With so few rows, no
# model is better everywhere.
#
# ### A live refit
#
# Four small models are fit here from scratch on numeric features of real
# headlines, and checked against the predictions of an independent solver.

# %%
refit = pd.DataFrame(utils.refit_baselines())
assert refit["max_prediction_difference"].max() < 1e-6
refit

# %% [markdown]
# ## 5. Did text help a trading simulation?
#
# C uses prices only. B adds text. Both started with $50,000 over the same 32
# sessions with an assumed cost of 2 basis points per side.

# %%
audit = utils.audit_strategy(strategy)
print(f"Text increment, B minus C: ${audit['text_increment_B_minus_C']:.2f}")
pd.DataFrame(audit["models"])[
    ["model", "net_simulated_pnl", "reported_intraday_drawdown", "fill_count"]
]

# %% [markdown]
# ## 6. Accumulated sentiment and the reversal strategy
#
# One morning of news is already priced in. Scores that add up over two weeks mark
# stocks that the news keeps praising, and these tend to fall back. The strategy
# sells such a stock short after it gained at least 10% more than SPY in three
# sessions while still at least 7% below its 60-session high, and covers at the
# close of the fifth session.

# %%
daily, trades = plst.load_reversal()
summary = plst.reversal_summary(daily, trades)
pd.Series(summary).round(2)

# %%
reversal = plst.load_reported("reversal_study")
plst.plot_reversal(daily, reversal)
plt.show()

# %%
pd.DataFrame(reversal["ablation"]).set_index("rule")

# %% [markdown]
# This is a historical simulation, and the rule was designed on July to November
# data. The stricter test repeats the whole rule search each month on earlier data
# only, and trades the next month.

# %%
walk = reversal["walk_forward_search"]
print(f"Walk-forward total: +{walk['total_pct']}%")
pd.Series(walk["return_pct"], index=walk["months"], name="return_pct")

# %% [markdown]
# ### Could random stocks do as well?
#
# Each morning, the chosen stocks are replaced with random ones that pass the same
# price conditions. Per signal, the difference is small and not significant. In the
# full capital simulation, only 6 of 1,000 random runs reach the strategy's gain.

# %%
candidates = plst.load_candidates()
print(plst.same_day_random_test(candidates))
robust = reversal["robustness"]
pd.Series(robust["random_capital_price"], name="random stocks, capital")

# %% [markdown]
# ### Does it need a falling market?
#
# The strategy earns less when SPY rises during the trade. Its price conditions can
# be tested since 2017, without news. Alone, they lose money in most strong years.

# %%
pd.DataFrame(robust["market_direction"]).T[["signals", "win", "mean"]]

# %%
pd.DataFrame(robust["price_conditions_by_year"]).T[["spy_year", "signals", "mean"]]

# %% [markdown]
# ### From the notebook to a live system
#
# The strategy also runs in a web application, **[Quant.ai](https://ypeng12-quant-ai.hf.space)**
# ([source code](https://github.com/ypeng12/Quant.ai)). The simulation and the live
# system call the same decision functions.
#
# | Page | What it shows |
# | --- | --- |
# | [Strategy](https://ypeng12-quant-ai.hf.space/?tab=strategy) | Simulated capital, monthly returns and all 78 trades |
# | [Trade Replay](https://ypeng12-quant-ai.hf.space/?tab=replay) | Each trade on a candlestick chart, with its news and the rule checks |
# | [News Now](https://ypeng12-quant-ai.hf.space/?tab=news) | The latest news with model scores, and the next candidates |
# | [Financial Sentiment](https://ypeng12-quant-ai.hf.space/?tab=financial_sentiment) | The research in simple steps |
#
# **Trade Replay.** The chart marks the short sale and the purchase that closes it.
# Beside it are the news published before the open and the result of each rule.
#
# ![Trade Replay in Quant.ai](figures/trade_replay.png)
#
# **News Now.** The trained model scores new headlines and lists the stocks that
# could be traded next. Paper trading with this strategy starts on December 21, 2026.
#
# ![News Now in Quant.ai](figures/news_now.png)

# %% [markdown]
# ## 7. Explaining large moves
#
# A large move is an excess return of at least 3 trailing standard deviations. A
# classifier reads the news that came *before* the move and either accepts it as
# an explanation or returns "unexplained". The same classifier runs on calm days,
# where there is nothing to explain, which measures its false attributions.

# %%
counts = plst.load_attribution_counts()
rates = plst.attribution_rates(counts)
table = plst.bootstrap_rates(counts)
table.insert(0, "estimate", pd.Series(rates).drop("large_moves"))
print("large moves:", rates["large_moves"])
table

# %%
plst.plot_attribution(plst.load_reported("attribution_study"))
plt.show()

# %% [markdown]
# ### A blind human review
#
# The author read 40 items without the answer key. Decoys pair a large move with
# news of the same company from an unrelated calm day.

# %%
pd.DataFrame(plst.load_reported("human_review")).T

# %% [markdown]
# The share of "yes" is 16 of 30 for true pairs and 4 of 10 for decoys. The sample
# is too small to separate them.

# %% [markdown]
# ## 8. What these results do and do not show
#
# - **Shown:** price labels teach a text model real content, also for companies
#   that it never saw.
# - **Shown:** that content is in the opening price, so it did not forecast the
#   rest of the day.
# - **Shown in simulation:** a reversal strategy that uses accumulated sentiment
#   gains 206% over 6.5 months, and 21.7% in the stricter walk-forward test.
# - **Not shown:** that the strategy earns this with real money, or in a strong bull
#   market. It earned less when SPY rose.
# - **Not shown:** that a flagged headline *caused* a move. The attributor
#   measures association, and it does not see news published during the session.
# - **Limit:** the main test covers 110 sessions in one market period.
