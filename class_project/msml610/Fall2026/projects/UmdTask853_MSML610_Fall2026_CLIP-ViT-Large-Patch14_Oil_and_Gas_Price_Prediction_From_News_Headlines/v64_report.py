"""Offline, forecast-level verification and plots for the archived V6.4 experiment.

This module does not fit or download a model. The archive contains forecast values,
not source news text. All error comparisons use the same origin/target rows.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

PERIODS = {
    "validation": ("2023-01-01", "2023-12-31"),
    "exploratory_test": ("2024-01-01", "2025-12-31"),
    "test_2024": ("2024-01-01", "2024-12-31"),
    "test_2025": ("2025-01-01", "2025-12-31"),
}
MODELS = ("no_change", "numerical", "gated_price_residual", "gated_counts",
          "gated_clip_only", "gated_news", "ungated_news")
LABELS = {"no_change":"No change", "numerical":"Frozen V9 numerical",
          "gated_price_residual":"Price residual", "gated_counts":"Gated counts",
          "gated_clip_only":"Gated CLIP only", "gated_news":"Gated CLIP + counts",
          "ungated_news":"Ungated CLIP + counts"}


def load_archive(root=None):
    root = Path(root) if root is not None else Path(__file__).resolve().parent
    path = root / "results/v64"
    protocol = json.loads((path / "protocol.json").read_text())
    if protocol.get("status") != "complete" or protocol.get("implementation") != "v64_v9_backbone_1":
        raise ValueError("Unexpected or incomplete V6.4 run")
    f = pd.read_csv(path / "forecasts.csv.gz", parse_dates=["origin", "target_end"])
    scores = pd.read_csv(path / "metrics.csv")
    paired = pd.read_csv(path / "paired_comparisons.csv")
    return f, scores, paired, protocol


def select(f, asset, h, period="exploratory_test", scope="all"):
    start, end = PERIODS[period]
    t = f.loc[(f.asset == asset) & (f.h == h) & f.origin.between(start, end)
              & f.target_end.le(pd.Timestamp(end)) & f.actual.notna()].copy()
    if scope == "complete_news":
        t = t.loc[t.news_available]
    elif scope != "all":
        raise ValueError("Unknown coverage scope")
    return t.sort_values("origin")


def verify_archive(root=None):
    f, scores, paired, protocol = load_archive(root)
    assert not f.duplicated(["asset", "origin", "h"]).any()
    assert set(f.asset) == {"WTI", "Brent", "HenryHub"}
    assert set(f.h) == {1, 5, 21, 63, 126, 252}
    assert f.origin.le(pd.Timestamp("2025-12-31")).all()
    known = f.actual.notna()
    assert f.loc[known, "target_end"].le(pd.Timestamp("2025-12-31")).all()
    assert f.loc[known, "target_end"].gt(f.loc[known, "origin"]).all()
    assert np.isfinite(f[list(MODELS)]).all().all()
    np.testing.assert_allclose(
        f.loc[known, "actual"],
        np.log(f.loc[known, "actual_price"] / f.loc[known, "origin_price"]), atol=1e-9)
    for k in ("price_residual", "counts", "clip_only", "news"):
        assert f["weight_"+k].between(0, 1).all()
        np.testing.assert_allclose(f["gated_"+k],
            f.numerical + f["weight_"+k]*f["delta_"+k].fillna(0), atol=1e-10)
        assert f.loc[f["ncal_"+k] < 40, "weight_"+k].eq(0).all()
    np.testing.assert_allclose(f.no_change, 0, atol=1e-12)
    np.testing.assert_allclose(f.loc[~f.news_available, "gated_news"],
                               f.loc[~f.news_available, "numerical"], atol=1e-10)
    keys = ["asset","h","period","scope","model"]
    assert not scores.duplicated(keys).any()
    groups = {}
    for k, g in scores.groupby(keys[:-1]):
        t = select(f, *k)
        assert len(t) >= 20
        assert set(g.model) == set(MODELS)
        y, p, ap = t.actual.to_numpy(), t.origin_price.to_numpy(), t.actual_price.to_numpy()
        base = np.sqrt(np.mean((y-t.numerical.to_numpy())**2))
        rmse = {}
        for r in g.itertuples():
            z = t[r.model].to_numpy()
            pred_p = p*np.exp(z)
            rm = np.sqrt(np.mean((y-z)**2))
            rmse[r.model] = rm
            assert int(r.n) == len(t)
            expected = [rm,np.mean(abs(y-z)),np.sqrt(np.mean((ap-pred_p)**2)),
                        100*np.mean(abs(ap-pred_p)/ap),100*(1-rm/base)]
            np.testing.assert_allclose(
                [r.rmse,r.mae,r.price_rmse,r.mape,r.gain_vs_numerical_pct],
                expected, rtol=1e-8, atol=1e-9)
        groups[k] = (len(t), rmse)
    assert not paired.duplicated(keys+["reference"]).any()
    for r in paired.itertuples():
        n, rms = groups[(r.asset,r.h,r.period,r.scope)]
        assert int(r.n) == n
        np.testing.assert_allclose(r.gain_pct, 100*(1-rms[r.model]/rms[r.reference]), atol=1e-9)
    return {"forecast_rows":len(f),"metric_rows_verified":len(scores),
            "paired_point_estimates_verified":len(paired),"first_origin":str(f.origin.min().date()),
            "last_origin":str(f.origin.max().date()),
            "limitations":"Point estimates and arithmetic verified; no independent retraining, interval recreation, or historical source-vintage audit."}


def gain_table(scores, period="exploratory_test", scope="all"):
    t = scores.loc[(scores.period == period) & (scores.scope == scope)]
    return t.pivot(index=["asset","h"], columns="model", values="gain_vs_numerical_pct")[list(MODELS)]


def plot_gains(scores):
    import matplotlib.pyplot as plt
    table = gain_table(scores)
    models = ["gated_counts", "gated_clip_only", "gated_news"]
    fig, axes = plt.subplots(1,3,figsize=(14,4.1),sharey=True)
    for ax, asset in zip(axes,["WTI","Brent","HenryHub"]):
        t = table.loc[asset,models]
        x = np.arange(len(t))
        for i,k in enumerate(models):
            ax.bar(x+(i-1)*.24,t[k],width=.24,label=LABELS[k],color=["#90989e","#286b80","#378553"][i])
        ax.axhline(0,color="black",lw=.8)
        ax.set(xticks=x,xticklabels=list(t.index),title=asset,xlabel="Horizon (quote sessions)")
        ax.grid(axis="y",alpha=.23)
    axes[0].set_ylabel("RMSE reduction vs frozen V9 (%)")
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",ncol=3,frameon=False)
    fig.suptitle("V6.4 · 2024–2025 exploratory replay")
    fig.tight_layout(rect=[0,.10,1,.93])
    return fig


def replay_table(f, asset="Brent", h=126):
    t=select(f,asset,h)
    cols=["origin","target_end","origin_price","actual_price","news_available",
          "weight_clip_only","weight_news","delta_clip_only","delta_news"]
    t2=t[cols].copy()
    for k in ("numerical","gated_counts","gated_clip_only","gated_news","no_change"):
        t2[k+"_price"]=t.origin_price*np.exp(t[k])
    t2["clip_adjustment_logreturn"]=t.gated_clip_only-t.numerical
    t2["news_adjustment_logreturn"]=t.gated_news-t.numerical
    return t2


def plot_replay(f, asset="Brent", h=126):
    import matplotlib.pyplot as plt
    t=replay_table(f,asset,h)
    fig,ax=plt.subplots(figsize=(11,4))
    for k,label,color in [("actual_price","Actual target quote","#222222"),
                           ("numerical_price","Frozen V9","#777777"),
                           ("gated_clip_only_price","V6.4 gated CLIP only","#286b80"),
                           ("gated_news_price","V6.4 gated CLIP + counts","#378553")]:
        ax.plot(t.target_end,t[k],label=label,color=color,lw=1.35)
    ax.set(title=f"{asset} · {h} sessions · archived forecasts by target date",
           xlabel="Target date",ylabel="USD/MMBtu" if asset=="HenryHub" else "USD/barrel")
    ax.grid(alpha=.2); ax.legend(frameon=False,ncol=2); fig.tight_layout()
    return fig


if __name__ == "__main__":
    print(json.dumps(verify_archive(), indent=2))
