"""GeoEnergy V6.4: original V6 gated residual architecture on frozen V9 OOS forecasts.

No GPU, downloads, new encoder, or numerical expert retraining.
Only change to news model: replace original Ridge price predictions with V9 predictions
when constructing historical residual labels. Original V6 input caches, windows, PCA,
standardization, Ridge penalty, monthly fitting and gate are retained. Available
training history is necessarily limited to the saved V9 replay.
"""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

CAL = pd.date_range("2019-10-01", "2025-12-31")
ASSETS = ("WTI", "Brent", "HenryHub")
HORIZONS = (1, 5, 21, 63, 126, 252)
WINDOWS = (7, 30, 90, 180, 365)
MODELS = ("no_change", "numerical", "gated_price_residual", "gated_counts",
          "gated_clip_only", "gated_news", "ungated_news")
END = pd.Timestamp("2025-12-31")
VERSION = "v64_v9_backbone_1"

def log(*a):
    print(*a, flush=True)

def check(ok, msg):
    if not ok:
        raise ValueError(msg)

def dates(x):
    return pd.DatetimeIndex(pd.to_datetime(x, utc=True)).tz_localize(None)

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def atomic_csv(d, p, **kw):
    p = Path(p)
    tmp = p.with_name(p.name + ".tmp")
    d.to_csv(tmp, index=False, **kw)
    tmp.replace(p)

def load_inputs(root, p1):
    fp = p1 / "numerical_oos_residuals.csv.gz"
    cfg = json.loads((p1 / "protocol.json").read_text())
    check(cfg.get("status") == "complete", "V9 phase1 is not complete")
    f = pd.read_csv(fp, parse_dates=["origin", "target_end"])
    req = ["asset", "origin", "h", "target_end", "actual", "numerical",
           "origin_price", "actual_price"]
    check(set(req).issubset(f.columns), "Unexpected V9 prediction schema")
    check(not f.duplicated(["asset", "origin", "h"]).any(), "Duplicate numerical origins")
    check(set(f.asset) == set(ASSETS) and set(f.h) == set(HORIZONS), "Unexpected assets or horizons")
    check(f.origin.notna().all() and (f.origin <= END).all(), "2026 or invalid origins")
    check(np.isfinite(f.numerical).all(), "Non-finite frozen numerical forecast")
    check((f.target_end.dropna() > f.loc[f.target_end.notna(), "origin"]).all(),
          "Invalid target maturity")
    # Guard against use of a future numerical fit, if its provenance is recorded.
    for col in ("ridge_fit_cutoff", "lstm_fit_cutoff"):
        if col in f:
            cutoff = pd.Series(dates(f[col]), index=f.index)
            check((cutoff.isna() | (cutoff <= f.origin)).all(), f"Future expert fit: {col}")
    f.loc[f.target_end.isna() | (f.target_end > END), ["actual", "actual_price"]] = np.nan
    check((f.origin_price > 0).all(), "Invalid origin price")
    known = f.actual.notna()
    check((f.loc[known, "actual_price"] > 0).all(), "Invalid realised price")
    np.testing.assert_allclose(f.loc[known, "actual"],
        np.log(f.loc[known, "actual_price"] / f.loc[known, "origin_price"]),
        rtol=1e-6, atol=1e-8, err_msg="V9 return/price identity")
    f = f[req].sort_values(["asset", "h", "origin"]).reset_index(drop=True)
    daily_path = root / "fusion_v5/event_memory_v1/daily_event_memory.parquet"
    clip_path = root / "fusion_v5/fusion_v54/clip_dabf387d2de180278532.npz"
    price_path = root / "fusion_v6/numerical_backbones_v1/market_prices.parquet"
    for p in (daily_path, clip_path, price_path):
        check(p.is_file(), f"Missing original V6 input: {p}")
    daily = pd.read_parquet(daily_path)
    m = pd.read_parquet(price_path).sort_index().loc[:"2025-12-31", list(ASSETS)]
    m.index = dates(m.index).normalize()
    check(m.index.is_unique and m.index.is_monotonic_increasing, "Invalid price-control calendar")
    # Exact numerical covariates of the original V6 price-residual control.
    r = np.log(m.where(m > 0)).diff()
    P = pd.concat([r.rolling(k).sum() for k in (5,21,60,126,252)] +
                  [r.rolling(k).std() for k in (21,60,252)], axis=1)
    bank = {}
    with np.load(clip_path, allow_pickle=False) as z:
        for route in ("oil", "gas"):
            t = daily[daily.route == route].sort_values("date")
            check(dates(t.date).equals(CAL), f"Bad V6 daily calendar: {route}")
            check(dates(t.available_from_utc).equals(CAL + pd.Timedelta(days=1)),
                  f"Bad V6 availability convention: {route}")
            check(t.usable.isin([True,False,0,1]).all(), f"Bad coverage: {route}")
            valid = t.usable.to_numpy(bool)
            E = z[route][1].astype(float)
            check(E.shape == (len(CAL), 768), f"Unexpected original CLIP shape {route}: {E.shape}")
            C = np.log1p(t[["articles", "unique_titles"]].fillna(0).to_numpy(float))
            def pool(A,w):
                return pd.DataFrame(np.where(valid[:,None],A,np.nan)).rolling(
                    w,min_periods=max(1,int(w*.8))).mean().to_numpy()
            bank[route] = (np.column_stack([pool(C,w) for w in WINDOWS]),
                           [pool(E,w) for w in WINDOWS])
            log("Loaded original V6", route, E.shape)
    meta = {str(p): sha(p) for p in (fp, daily_path, clip_path, price_path)}
    return f, bank, P, meta

def ridge_predict(X, train, y, now):
    """Exactly V6: fit-only scaling, clipped z-scores, strong Ridge, no intercept."""
    a, s = X[train].mean(0), X[train].std(0)
    s = np.where(s > 1e-10, s, 1)
    z = np.clip((X[train]-a)/s,-6,6)
    zz = np.clip((X[now]-a)/s,-6,6)
    return Ridge(alpha=4*train.sum(),fit_intercept=False).fit(z,y[train]).predict(zz)

def gate(delta, residual, matured):
    """Exactly V6: >=40 matured replay errors, positive ridge, weight sum <= 1."""
    good = matured & np.isfinite(delta) & np.isfinite(residual)
    n = int(good.sum())
    if n < 40:
        return 0., n
    A = delta[good,None]
    penalty = max(np.sum(A*A),1e-10)
    w = float(Ridge(alpha=penalty,positive=True,fit_intercept=False)
              .fit(A,residual[good]).coef_[0])
    return w/max(1.,w), n

def replay_one(g, counts, embeddings, price):
    g = g.sort_values("origin").reset_index(drop=True).copy()
    o = pd.DatetimeIndex(g.origin)
    d = CAL.get_indexer(o-pd.Timedelta(days=1))
    safe = np.maximum(d,0)
    C = counts[safe]
    E = [x[safe] for x in embeddings]
    available = ((d>=364) & np.isfinite(C).all(1) &
                 np.logical_and.reduce([np.isfinite(x).all(1) for x in E]))
    P = price.reindex(o).to_numpy(float)
    residual = (g.actual-g.numerical).to_numpy(float)
    known = np.isfinite(residual) & g.target_end.notna().to_numpy()
    base = g.numerical.to_numpy(float)
    names = ("price_residual","counts","clip_only","news")
    delta = {k: np.full(len(g),np.nan) for k in names}
    weights = {k: np.zeros(len(g)) for k in names}
    ncal = {k: np.zeros(len(g),int) for k in names}
    ntrain = {k: np.zeros(len(g),int) for k in names}
    n_pca = np.zeros(len(g),int)
    months = o.to_period("M")
    # Each month generates true historical forward predictions, regardless of whether
    # their targets have matured yet. They can train later months ONLY after maturity.
    for month in months.unique():
        now = np.asarray(months == month)
        cutoff = o[now][0]
        full = known & np.asarray(g.target_end < cutoff)
        assert (g.loc[full,"origin"] < cutoff).all()
        assert (g.loc[full,"target_end"] < cutoff).all()
        fit = full & available
        n_pca[now] = fit.sum()
        groups = {"price_residual": P, "counts": C}
        if fit.sum() >= 50:
            pcs = [PCA(4,random_state=610,svd_solver="randomized")
                   .fit(x[fit]).transform(np.nan_to_num(x)) for x in E]
            groups["clip_only"] = np.column_stack(pcs)
            groups["news"] = np.column_stack([C,*pcs])
        # Gate uses historical branch predictions only, before new month predictions.
        for k in names:
            w,n = gate(delta[k],residual,full)
            weights[k][now],ncal[k][now] = w,n
        for k,X in groups.items():
            ok = available & np.isfinite(X).all(1)
            train = full & ok
            ntrain[k][now] = train.sum()
            if train.sum() >= 50 and (now & ok).any():
                delta[k][now & ok] = ridge_predict(X,train,residual,now & ok)
    g["news_available"] = available
    g["n_pca"] = n_pca
    g["no_change"] = 0.
    for k in names:
        g["delta_"+k] = delta[k]
        g["weight_"+k] = weights[k]
        g["ncal_"+k] = ncal[k]
        g["nfit_"+k] = ntrain[k]
        g["gated_"+k] = base + weights[k]*np.nan_to_num(delta[k])
    g["ungated_news"] = base + np.nan_to_num(delta["news"])
    check(np.isfinite(g[list(MODELS)]).all().all(),"Nonfinite V6.4 forecasts")
    return g

def block_gain(y, a, b, h, rng, draws=2000):
    ea, eb = (y-a)**2,(y-b)**2
    den = np.sqrt(eb.mean())
    if den <= 1e-12:
        return np.nan,np.nan,np.nan
    gain = 100*(1-np.sqrt(ea.mean())/den)
    n = len(y)
    # Overlapping targets: use at least the horizon in circular moving blocks.
    # At longer horizons CIs are descriptive; effective independent blocks are few.
    block = max(42,int(h))
    if n < 2*block:
        return gain,np.nan,np.nan  # avoid degenerate intervals with fewer than two blocks
    starts = rng.integers(0,n,size=(draws,int(np.ceil(n/block))))
    idx = ((starts[...,None]+np.arange(block))%n).reshape(draws,-1)[:,:n]
    d = 100*(1-np.sqrt(ea[idx].mean(1)/np.maximum(eb[idx].mean(1),1e-24)))
    lo,hi=np.quantile(d,[.025,.975])
    return gain,lo,hi

def metrics(f, out):
    rng = np.random.default_rng(610)
    periods = (("validation","2023-01-01","2023-12-31"),
               ("exploratory_test","2024-01-01","2025-12-31"),
               ("test_2024","2024-01-01","2024-12-31"),
               ("test_2025","2025-01-01","2025-12-31"))
    rows,pairs = [],[]
    for (asset,h),g in f.groupby(["asset","h"]):
        for period,start,end in periods:
            g0=g[g.origin.between(start,end)&(g.target_end<=pd.Timestamp(end))&g.actual.notna()]
            for scope,t in (("all",g0),("complete_news",g0[g0.news_available])):
                if len(t)<20: continue
                y=t.actual.to_numpy()
                baseline=np.sqrt(np.mean((y-t.numerical.to_numpy())**2))
                for model in MODELS:
                    v=t[model].to_numpy()
                    rmse=np.sqrt(np.mean((y-v)**2))
                    pred_price=t.origin_price.to_numpy()*np.exp(v)
                    actual_price=t.actual_price.to_numpy()
                    gain,lo,hi=block_gain(y,v,t.numerical.to_numpy(),h,rng)
                    rows.append(dict(asset=asset,h=h,period=period,scope=scope,
                        n=len(t),model=model,rmse=rmse,mae=np.mean(abs(y-v)),
                        price_rmse=np.sqrt(np.mean((pred_price-actual_price)**2)),
                        mape=100*np.mean(abs(pred_price-actual_price)/actual_price),
                        gain_vs_numerical_pct=gain,lo95=lo,hi95=hi))
                for model,ref in (("gated_news","gated_counts"),("gated_clip_only","numerical"),
                                  ("gated_news","gated_price_residual"),
                                  ("gated_news","ungated_news"),("gated_news","no_change")):
                    gain,lo,hi=block_gain(y,t[model].to_numpy(),t[ref].to_numpy(),h,rng)
                    pairs.append(dict(asset=asset,h=h,period=period,scope=scope,n=len(t),
                         model=model,reference=ref,gain_pct=gain,lo95=lo,hi95=hi))
    m,p=pd.DataFrame(rows),pd.DataFrame(pairs)
    atomic_csv(m,out/"metrics.csv")
    atomic_csv(p,out/"paired_comparisons.csv")
    t=m[(m.period=="exploratory_test")&(m.scope=="all")]
    log("\n2024–25 all eligible V9 origins: relative RMSE gain (%)")
    log(t.pivot(index=["asset","h"],columns="model",values="gain_vs_numerical_pct").round(3).to_string())
    log("\nIncremental CLIP vs counts (same origins, pointwise CIs)")
    log(p[(p.period=="exploratory_test")&(p.scope=="all")&
          (p.model=="gated_news")&(p.reference=="gated_counts")].round(4).to_string(index=False))

def compare_archives(f, root, out, v10_path):
    """Optional matched-origin comparisons; never compare different target dates."""
    keys=["asset","origin","h","target_end"]
    t=f[f.origin.between("2024-01-01","2025-12-31") &
        (f.target_end<=END)&f.actual.notna()].copy()
    rng=np.random.default_rng(610)
    comparisons=[]
    def compare(joined,label,refs,news_flag=None):
        for (asset,h),g in joined.groupby(["asset","h"]):
            scopes=[("all_intersection",g)]
            if news_flag is not None:
                scopes.append(("both_complete_news",g[g.news_available & g[news_flag]]))
            for scope,x in scopes:
                if len(x)<20: continue
                y=x.actual.to_numpy()
                for model in ("numerical","gated_clip_only","gated_news"):
                    for ref in refs:
                        a,b=x[model].to_numpy(),x[ref].to_numpy()
                        if not (np.isfinite(a).all() and np.isfinite(b).all()): continue
                        gain,lo,hi=block_gain(y,a,b,h,rng)
                        comparisons.append(dict(archive=label,scope=scope,asset=asset,h=h,n=len(x),
                             model=model,reference=ref,rmse=np.sqrt(np.mean((y-a)**2)),
                             rmse_reference=np.sqrt(np.mean((y-b)**2)),gain_pct=gain,lo95=lo,hi95=hi))
    def match(a,refs,label,news=None):
        for k in ("origin","target_end"):
            a[k]=pd.to_datetime(a[k])
        check(not a.duplicated(keys).any(),f"Duplicate {label} archive predictions")
        j=t.merge(a[keys+["actual",*refs]+([news] if news else [])].rename(
            columns={"actual":"actual_ref"}),on=keys,how="inner",validate="one_to_one")
        good=np.isclose(j.actual,j.actual_ref,rtol=1e-6,atol=1e-8)
        log(label, "matched forecasts",len(j),"same target/value",int(good.sum()))
        compare(j.loc[good],label,refs,news)
    old=root/"fusion_v6/gated_ablation/20261219T013200231525Z"
    parts=[]
    oldzip=old.with_suffix(".zip")
    if oldzip.is_file() or old.is_dir():
        z=zipfile.ZipFile(oldzip) if oldzip.is_file() else None
        try:
            for h in HORIZONS:
                local=old/str(h)/"forecasts.csv"
                if local.is_file():
                    a=pd.read_csv(local)
                elif z:
                    ns=[n for n in z.namelist() if n==f"{h}/forecasts.csv" or n.endswith(f"/{h}/forecasts.csv")]
                    if len(ns)!=1: continue
                    a=pd.read_csv(z.open(ns[0]))
                else: continue
                a["h"]=h
                a=a[a.model.isin(["price_full","gated_news","gated_clip_only"])]
                if not len(a): continue
                idx=keys+["actual"]
                w=a.pivot(index=idx,columns="model",values="prediction").reset_index()
                w=w.rename(columns={"price_full":"v6_price","gated_news":"v6_news",
                                    "gated_clip_only":"v6_clip"})
                parts.append(w)
        finally:
            if z: z.close()
    if parts:
        a=pd.concat(parts,ignore_index=True)
        refs=[r for r in ("v6_price","v6_news","v6_clip") if r in a]
        match(a,refs,"original_v6_2024")
    else:
        log("Original V6 forecast archive not found; skipping historical head-to-head comparison.")
    if v10_path and v10_path.is_file():
        a=pd.read_csv(v10_path).rename(columns={"clip_crudebert":"v10_clip_crudebert",
                                                "news_available":"v10_news_available",
                                                "numerical":"v10_numerical"})
        match(a,["v10_clip_crudebert","v10_numerical"],"v10_2024_25","v10_news_available")
    else:
        log("V10 forecast archive unavailable; skipping optional comparison.")
    if comparisons:
        c=pd.DataFrame(comparisons)
        atomic_csv(c,out/"matched_archives.csv")
        log("\nExact matched-archive RMSE comparisons saved to matched_archives.csv")

def self_test():
    rng=np.random.default_rng(610)
    # Strictly synthetic dates, residuals and daily features. No real data reads.
    o=pd.bdate_range("2021-01-04","2025-12-15")
    end=pd.Series(o)+pd.Timedelta(days=5)
    bank=rng.normal(size=(len(CAL),4))
    indexes=CAL.get_indexer(o-pd.Timedelta(days=1))
    e=.01*bank[indexes,0]+rng.normal(0,.01,len(o))
    y=.001+e
    g=pd.DataFrame(dict(asset="WTI",h=5,origin=o,target_end=end,actual=y,
                        numerical=.001,origin_price=70.,actual_price=70*np.exp(y)))
    emb=[bank+rng.normal(0,.02,bank.shape) for _ in WINDOWS]
    prices=pd.DataFrame(rng.normal(size=(len(o),4)),index=o)
    r=replay_one(g,bank,emb,prices)
    assert (r.weight_news.between(0,1)).all()
    assert r.ncal_news.max()>=40
    assert r.weight_news.max()>0
    np.testing.assert_allclose(r.gated_news,r.numerical+r.weight_news*r.delta_news.fillna(0))
    # Future-label perturbation cannot change historical forecasts before target maturity.
    cutoff=pd.Timestamp("2024-01-01")
    g2=g.copy();g2.loc[g2.target_end>=cutoff,"actual"]+=.9
    r2=replay_one(g2,bank,emb,prices)
    before=r.origin<cutoff
    np.testing.assert_allclose(r.loc[before,list(MODELS)],r2.loc[before,list(MODELS)],atol=1e-12)
    c=bank.copy()
    c[:]=np.nan
    unavailable=replay_one(g,c,emb,prices)
    np.testing.assert_allclose(unavailable.gated_news,unavailable.numerical)
    assert not unavailable.news_available.any()
    log("PASS: synthetic replay, matured-label guard, train-only PCA, gate bounds, missing-news numerical fallback")

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",default="/content/drive/MyDrive/GeoEnergy")
    ap.add_argument("--phase1",default=None)
    ap.add_argument("--run-dir",default=None)
    ap.add_argument("--self-test",action="store_true")
    ap.add_argument("--v10-forecasts",default=None)
    args=ap.parse_args()
    with threadpool_limits(limits=2):
        if args.self_test:
            self_test()
            return
        root=Path(args.root)
        p1=Path(args.phase1) if args.phase1 else root/"fusion_v9_event/phase1_numerical/20261220T191731464436Z"
        out=Path(args.run_dir) if args.run_dir else root/"fusion_v6/v64_v9_backbone"/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        out.mkdir(parents=True,exist_ok=True)
        check(not (out/"protocol.json").exists(),"Run directory already has a protocol; select a fresh run directory")
        f,bank,P,meta=load_inputs(root,p1)
        protocol=dict(status="running",implementation=VERSION,input_sha256=meta,
          phase1=str(p1),windows=WINDOWS,horizons=HORIZONS,
          architecture="Original V6 residual head (raw log-return residual), V9 frozen numerical OOS backbone",
          news="Original CLIP cache channel 1; original V6 previous-day rolling 80% coverage",
          ridge="V6 train-only scaling; alpha=4*n; 50 historical matured residuals",
          gate="V6 positive Ridge, alpha=sum(delta^2), <=1, >=40 matured historical OOS pairs",
          evaluation="2024–25 exploratory; 2026 outcomes excluded; matched archived controls only",
          limitation="V9 replay starts later than original V6; overlapping labels and pointwise intervals (omitted if fewer than two blocks); not independent SOTA evidence")
        (out/"protocol.json").write_text(json.dumps(protocol,indent=2))
        parts=[]
        for (asset,h),g in f.groupby(["asset","h"],sort=True):
            route="gas" if asset=="HenryHub" else "oil"
            r=replay_one(g,*bank[route],P)
            parts.append(r)
            log(f"{asset} {h:3d}: {len(r)} origins | news {r.news_available.sum()} | max CLIP cal n={r.ncal_clip_only.max()}")
        f=pd.concat(parts,ignore_index=True)
        atomic_csv(f,out/"forecasts.csv.gz",compression="gzip")
        metrics(f,out)
        v10=Path(args.v10_forecasts) if args.v10_forecasts else root/"fusion_v9_event/phase2_v10_clip_crudebert/reviewed_core_s610_40ep/forecasts.csv.gz"
        try:
            compare_archives(f,root,out,v10)
        except (ValueError, KeyError, OSError, zipfile.BadZipFile) as exc:
            log("Optional archive comparison could not be completed:",str(exc))
            protocol["archive_comparison_warning"]=str(exc)
        protocol["status"]="complete"
        (out/"protocol.json").write_text(json.dumps(protocol,indent=2))
        log("\nV6.4 COMPLETE:",out)

if __name__=="__main__":
    main()
