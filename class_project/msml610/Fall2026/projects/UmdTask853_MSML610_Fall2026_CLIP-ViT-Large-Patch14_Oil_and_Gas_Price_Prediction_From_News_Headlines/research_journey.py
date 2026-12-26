"""Read recorded research evidence and compute fresh figures; no retraining."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from v64_report import load_archive, select, verify_archive

ROOT = Path(__file__).resolve().parent
ASSETS = ["WTI", "Brent", "HenryHub"]
HORIZONS = [1, 5, 21, 63, 126, 252]
C = {"numerical":"#737B80","gated_clip_only":"#146B80","gated_news":"#338260",
     "gated_counts":"#A88B47","ungated_news":"#A74D43","no_change":"#363C40"}
NAMES = {"numerical":"Frozen numerical", "gated_clip_only":"CLIP only",
         "gated_news":"CLIP + counts", "gated_counts":"Counts only",
         "ungated_news":"Ungated news","no_change":"No change",
         "gated_price_residual":"Price residual"}

def evidence(root=ROOT):
    d=Path(root)/"experiments/final/research_journey"
    index=json.loads((d/"inventory.json").read_text())
    out={}
    for r in index:
        p=d/"metrics"/(r["key"]+".csv")
        assert hashlib.sha256(p.read_bytes()).hexdigest()==r["sha256"], p
        out[r["key"]]=pd.read_csv(p)
    return out

def matched_stages(e, asset="WTI", h=1):
    """One specified contrast per historical run; not a leaderboard."""
    specs=[
      ("v2","numeric","guarded",None,None),
      ("v3","numeric","fusion",None,None),
      ("v4","numeric","joint_full","split","development_2023"),
      ("v54","numeric","fusion","fold","replay24_25"),
      ("v6_encoders","price","clip_crudebert","split","retrospective_test"),
      ("v61","price","gated","split","retrospective_test"),
      ("v62","control","enriched","split","retrospective_test"),
      ("v63","price","full","split","retrospective_test"),
      ("v71","price","full","split","retrospective_test"),
      ("v81","price","full","split","retrospective_test"),
      ("v82","price","full","split","retrospective_test"),
      ("v91","price","full","split","retrospective_test"),
      ("v92","price_full","qwen_standard","split","retrospective"),
    ]
    rows=[]
    for key,ref,mod,split_col,split in specs:
        t=e[key].copy()
        t=t[t.asset.str.replace(" ","").eq(asset.replace(" ","")) & t["h" if "h" in t else "horizon"].eq(h)]
        if split_col: t=t[t[split_col].eq(split)]
        if "task" in t: t=t[t.task.eq("return")]
        if key=="v3": split="2023"
        if key=="v2": split="recorded evaluation"
        val="rmse" if "rmse" in t else ("RMSE" if "RMSE" in t else "return_rmse")
        a=t[t.model.eq(ref)]; b=t[t.model.eq(mod)]
        assert len(a)==len(b)==1,(key,a.shape,b.shape)
        r=float(a[val].iloc[0]); m=float(b[val].iloc[0])
        count_col=next((k for k in ("n","N","observations") if k in t),None)
        count=int(b[count_col].iloc[0]) if count_col else None
        rows.append(dict(experiment=key,split=split,reference=ref,model=mod,n=count,
                         reference_rmse=r,model_rmse=m,gain_pct=100*(1-m/r)))
    return pd.DataFrame(rows)

def encoder_table(e, asset="WTI"):
    t=e["v6_encoders"]
    t=t[(t.asset==asset)&(t.split=="retrospective_test")]
    return t.pivot(index="model",columns="horizon",values="rmse").loc[
        ["zero","price","counts","sentiment","embedding","crudebert","clip","clip_crudebert"]]

def backbone_table(e,asset="WTI"):
    t=e["v6_backbones"]
    t=t[(t.asset==asset)&(t.split=="retrospective_test")]
    return t.pivot(index="model",columns="horizon",values="RMSE")

def v64_table(scores):
    s=scores[(scores.period=="exploratory_test")&(scores.scope=="all")]
    return s.pivot(index=["asset","h"],columns="model",values="rmse")

def plot_forest(scores):
    import matplotlib.pyplot as plt
    s=scores[(scores.period=="exploratory_test")&(scores.scope=="all")].copy()
    fig,axes=plt.subplots(1,3,figsize=(12,6.1),sharey=True,sharex=True)
    for ax,asset in zip(axes,ASSETS):
        for model,offset in [("gated_clip_only",-0.15),("gated_news",.15)]:
            t=s[(s.asset==asset)&(s.model==model)].set_index("h").loc[HORIZONS]
            g=t.gain_vs_numerical_pct.to_numpy();lo=t.lo95.to_numpy();hi=t.hi95.to_numpy()
            y=np.arange(6)+offset
            ok=np.isfinite(lo)&np.isfinite(hi)
            ax.scatter(g[~ok],y[~ok],facecolors="none",edgecolors=C[model],s=40)
            ax.errorbar(g[ok],y[ok],xerr=np.maximum(0,np.vstack([g[ok]-lo[ok],hi[ok]-g[ok]])),
                        fmt="o",color=C[model],label=NAMES[model],capsize=3,ms=4)
        ax.axvline(0,color="#777777",lw=.8);ax.set_title(asset,weight="bold")
        ax.grid(axis="x",color="#DEDEDE");ax.set_xlabel("RMSE reduction (%)")
    axes[0].set_yticks(range(6),[f"{h} session"+("s" if h!=1 else "") for h in HORIZONS])
    axes[0].invert_yaxis();handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=2,loc="lower center",bbox_to_anchor=(.5,.045),frameon=False)
    fig.suptitle("V6.4: paired comparison with the frozen numerical expert",weight="bold",fontsize=13)
    fig.text(.5,.015,"95% pointwise intervals; open markers: unavailable intervals. Positive = lower RMSE.",ha="center",fontsize=9)
    fig.tight_layout(rect=(0,.10,1,.94));return fig

def plot_controls(scores):
    import matplotlib.pyplot as plt
    t=scores[(scores.period=="exploratory_test")&(scores.scope=="all")]
    fig,axes=plt.subplots(1,3,figsize=(13,4.6),sharey=True)
    models=["no_change","gated_price_residual","gated_counts","gated_clip_only","gated_news","ungated_news"]
    colors=["#777777","#BAAFC5","#B69A52","#146B80","#338260","#A74D43"]
    for ax,asset in zip(axes,ASSETS):
        q=t[t.asset==asset].pivot(index="h",columns="model",values="gain_vs_numerical_pct")
        x=np.arange(len(HORIZONS))
        for i,(m,c) in enumerate(zip(models,colors)):
            ax.bar(x+(i-2.5)*.13,q.loc[HORIZONS,m],.13,label=NAMES[m],color=c)
        ax.axhline(0,color="#555555",lw=.8)
        ax.set_xticks(x,HORIZONS);ax.set_title(asset,weight="bold")
        ax.set_xlabel("Horizon (sessions)");ax.grid(axis="y",alpha=.2)
    axes[0].set_ylabel("RMSE reduction vs numerical (%)")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=3,frameon=False)
    fig.suptitle("Ablations: distinguish semantic content, counts and gating",weight="bold")
    fig.tight_layout(rect=(0,.16,1,.91));return fig

def plot_prior(e):
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.5),sharey=True)
    for ax,t,title in [(axes[0],encoder_table(e),"Matched V6 encoder ablation: WTI"),
                        (axes[1],backbone_table(e),"Separate V6 numeric experiment: WTI")]:
        for label,row in t.iterrows():
            ax.plot(row.index,row.to_numpy(),marker="o",lw=1.2,label=label)
        ax.set_xticks([1,5,21]);ax.set_xlabel("Quote sessions")
        ax.set_title(title,fontsize=10,weight="bold")
        ax.grid(alpha=.2);ax.legend(fontsize=7,frameon=False)
    axes[0].set_ylabel("Log-return RMSE")
    fig.suptitle("Recorded experiments · compare within each panel, not across runs",weight="bold")
    fig.tight_layout();return fig

def plot_finbert(e):
    import matplotlib.pyplot as plt
    d=e["finbert_stl_console"]
    fig,ax=plt.subplots(figsize=(8,4.4))
    for col in d.columns[1:]:
        ax.plot(d.week,d[col],marker="o",label=col)
    ax.set(xlabel="Paper horizon (weeks)",ylabel="Price RMSE (USD/barrel)",xticks=d.week)
    ax.set_title("Paper-aligned retrospective STL encoder comparison",weight="bold")
    ax.legend(frameon=False,fontsize=8);ax.grid(alpha=.2);fig.tight_layout();return fig

def movement_table(f, model="gated_clip_only"):
    """Conditional error by pre-specified 75th percentile from matured development returns.
    Ex-post realized move subgroup is a diagnostic, not a tradable forecast rule."""
    rows=[]
    for a in ASSETS:
        for h in HORIZONS:
            allrows=f[(f.asset==a)&(f.h==h)]
            dev=allrows[allrows.origin.lt("2024-01-01") & allrows.target_end.lt("2024-01-01") & allrows.actual.notna()]
            threshold=float(dev.actual.abs().quantile(.75))
            q=select(f,a,h);large=q.actual.abs().ge(threshold)
            for label,mask in [("large",large),("other",~large)]:
                t=q[mask];r=np.sqrt(np.mean((t.actual-t.numerical)**2));m=np.sqrt(np.mean((t.actual-t[model])**2))
                rows.append(dict(asset=a,h=h,scope=label,n=len(t),threshold=threshold,
                                 numerical_rmse=r,model_rmse=m,gain_pct=100*(1-m/r) if r>0 else np.nan))
    return pd.DataFrame(rows)

def plot_movement(f):
    import matplotlib.pyplot as plt
    t=movement_table(f)
    fig,axes=plt.subplots(1,2,figsize=(10,4.2))
    for ax,h in zip(axes,[1,63]):
        d=t[t.h==h]
        z=d.pivot(index="asset",columns="scope",values="gain_pct").loc[ASSETS]
        z[["other","large"]].plot.bar(ax=ax,color=["#A7B8C1","#146B80"],rot=0)
        ax.axhline(0,color="#777777",lw=.8);ax.set_ylabel("RMSE reduction vs V9 (%)")
        ax.set_xlabel("");ax.set_title(f"{h} quote session(s)",weight="bold")
        ax.legend(["Other outcomes","Large realized outcomes"],frameon=False,fontsize=8)
        ax.grid(axis="y",alpha=.2)
    fig.suptitle("Realized-move diagnostic (CLIP only; separate axis scales)",weight="bold")
    fig.tight_layout();return fig

def plot_forecast(f,asset="Brent",h=126):
    import matplotlib.pyplot as plt
    t=select(f,asset,h)
    fig,axes=plt.subplots(2,1,figsize=(10.5,6.2))
    axes[0].plot(t.target_end,t.actual_price,color="#181818",label="Realized FRED/EIA spot quote",lw=1.7)
    for k in ("numerical","gated_clip_only","gated_news"):
        axes[0].plot(t.target_end,t.origin_price*np.exp(t[k]),color=C[k],label=NAMES[k],lw=1.2)
    axes[0].set_ylabel("USD/MMBtu" if asset=="HenryHub" else "USD/barrel")
    axes[0].set_xlabel("Target date")
    for k in ("gated_counts","gated_clip_only","gated_news"):
        savings=(t.actual-t.numerical)**2-(t.actual-t[k])**2
        axes[1].plot(t.origin,savings.cumsum(),label=NAMES[k],color=C[k])
    axes[1].axhline(0,color="#666666",lw=.8)
    axes[1].set_ylabel("Cumulative squared-error\nsaving vs numerical")
    axes[1].set_xlabel("Forecast origin")
    for ax in axes: ax.legend(frameon=False,fontsize=8,ncol=2);ax.grid(alpha=.2)
    fig.suptitle(f"{asset} · {h}-session forecast replay (2024–2025)",weight="bold")
    fig.tight_layout();return fig

def v10_table(root=ROOT):
    """Use the recorded V10 matched intersection's archived reference RMSE."""
    d=pd.read_csv(Path(root)/"results/v64/matched_archives.csv")
    q=d[(d.archive=="v10_2024_25")&(d.scope=="all_intersection")&(d.model=="numerical")]
    w=q.pivot(index=["asset","h","n"],columns="reference",values="rmse_reference").reset_index()
    w["v10_gain_pct"]=100*(1-w.v10_clip_crudebert/w.v10_numerical)
    return w

def plot_incremental(paired):
    import matplotlib.pyplot as plt
    d=paired[(paired.period=="exploratory_test")&(paired.scope=="all")&
             (paired.model=="gated_news")&(paired.reference=="gated_counts")]
    fig,axes=plt.subplots(1,3,figsize=(11,5),sharey=True,sharex=True)
    for ax,a in zip(axes,ASSETS):
        t=d[d.asset==a].set_index("h").loc[HORIZONS]
        y=np.arange(6);g=t.gain_pct.to_numpy();lo=t.lo95.to_numpy();hi=t.hi95.to_numpy()
        ok=np.isfinite(lo)&np.isfinite(hi)
        ax.errorbar(g[ok],y[ok],xerr=np.maximum(0,np.vstack([g[ok]-lo[ok],hi[ok]-g[ok]])),
                    fmt="o",color="#146B80",capsize=3,ms=4)
        ax.scatter(g[~ok],y[~ok],facecolors="none",edgecolors="#146B80",s=40)
        ax.axvline(0,color="#666666",lw=.8);ax.set_title(a,weight="bold")
        ax.set_xlabel("RMSE reduction (%)");ax.grid(axis="x",alpha=.2)
    axes[0].set_yticks(range(6),[f"{h} session"+("s" if h!=1 else "") for h in HORIZONS])
    axes[0].invert_yaxis()
    fig.suptitle("Incremental CLIP content vs matched counts-only gate",weight="bold")
    fig.text(.5,.01,"Pointwise 95% intervals; open markers indicate unavailable intervals.",ha="center",fontsize=9)
    fig.tight_layout(rect=(0,.035,1,.94));return fig
