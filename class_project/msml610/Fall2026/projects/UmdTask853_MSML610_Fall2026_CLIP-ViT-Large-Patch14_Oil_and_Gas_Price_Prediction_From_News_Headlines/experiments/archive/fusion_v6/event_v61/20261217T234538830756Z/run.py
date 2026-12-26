"""GeoEnergy 6.1. Retrospective daily event selection and residual forecasts. Run with Drive mounted."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import time
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

ROOT = Path("/content/drive/MyDrive/GeoEnergy")
CAL = pd.date_range("2019-10-01", "2025-12-31")
ASSETS = ("WTI", "Brent", "HenryHub")
H = (1, 5, 21)
GRID = (0.25, 1.0, 4.0, 16.0)
SEED, DRAWS, BLOCK = 610, 2000, 42
SENTIMENT = ["sentiment_mean", "sentiment_std", "sentiment_p10", "sentiment_p90",
             "sentiment_absolute_mean", "neutral_mean"]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def dates(x):
    return pd.DatetimeIndex(pd.to_datetime(x, utc=True)).tz_localize(None)


def file_digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def locate(folder, name, pattern):
    path = folder / name
    if path.is_file():
        return path
    found = sorted(folder.glob(pattern))
    if len(found) == 1:
        return found[0]
    raise FileNotFoundError(f"Expected {path}. Matching candidates {found}")


def load_windows(path):
    with np.load(path, allow_pickle=False) as z:
        o, e = dates(z["origins"]), dates(z["target_ends"])
        mu, sd = z["scaler_mean"].reshape(3), z["scaler_scale"].reshape(3)
        x, y = z["X"], z["Y"]
        masks = [z[k].astype(bool) for k in ("train_mask", "val_mask", "test_mask")]
    check(o.is_unique and o.is_monotonic_increasing and o.equals(o.normalize())
          and (e > o).all(), "Invalid forecast dates")
    check(x.shape == (len(o), 60, 3) and y.shape == (len(o), 21, 3),
          "Expected the saved 60 by 3 inputs and 21 by 3 targets")
    check((sd > 0).all() and all(np.isfinite(v).all() for v in (mu, sd, x, y)),
          "Nonfinite market input or invalid scaler")
    expected = (e <= "2022-12-31", (o > "2022-12-31") & (e <= "2023-12-31"),
                (o >= "2024-01-01") & (e <= "2025-12-31"))
    for a, b in zip(masks, expected):
        check(np.array_equal(a, b), "Split differs from the saved V6 chronology")
    sizes = tuple(int(m.sum()) for m in masks)
    check(sizes == (4213, 222, 468), f"Wrong V6 split {sizes}. Check the windows file.")
    # Keep the V6 evaluation calendar intact. Historical rows before coverage
    # are outside the matched training comparison. Seven prior news days required.
    use = np.logical_or.reduce(masks) & (o >= CAL[0] + pd.Timedelta(days=7))
    check(use[masks[1] | masks[2]].all(), "Evaluation dates lost before fitting")
    o, e = o[use], e[use]
    train, val, test = (m[use] for m in masks)
    check(e[train].max() < o[val].min() and e[val].max() < o[test].min(),
          "Training or validation labels cross the split")
    d = CAL.get_indexer(o - pd.Timedelta(days=1))
    check((d >= 6).all(), "An origin lies outside news coverage")
    print(f"V6 training origins with prior news coverage {train.sum()} of {sizes[0]}")
    print(f"Validation {val.sum()} | Retrospective test {test.sum()}", flush=True)
    return o, e, d, train, val, test, x[use]*sd+mu, y[use]*sd+mu, mu, sd


def optional_clip(root):
    # Match the exact input fingerprint of the V5.4 daily vector cache.
    v5 = root / "fusion_v5"
    mem, cache = v5 / "event_memory_v1", v5 / "embeddings_v1"
    sources = [mem / s for s in ("event_scores.parquet", "daily_event_memory.parquet",
                                 "title_ids.parquet", "protocol.json")]
    sources += [cache / s for s in ("headline_lookup.parquet", "encoding_summary.json")]
    if not all(p.is_file() for p in sources):
        return None
    dig = {p.relative_to(root).as_posix(): file_digest(p) for p in sources}
    tag = hashlib.sha256(("rank_pool_v1" + json.dumps(dig, sort_keys=True)).encode()).hexdigest()[:20]
    p = v5 / "fusion_v54" / ("clip_" + tag + ".npz")
    return p if p.is_file() else None


def read_news(memfile, metafile, vectorfile):
    dm = pd.read_parquet(memfile).copy()
    meta = pd.read_parquet(metafile).copy()
    vec = np.load(vectorfile, allow_pickle=False)
    check(vec.shape == (len(meta), 768) and np.isfinite(vec).all(),
          "CrudeBERT vectors are incomplete or have the wrong dimensions")
    check(len(meta) == 4534 and len(dm) == 2*len(CAL), "Unexpected event-memory version")
    for col in ("day_id", "embedding_row", "unique_headlines"):
        check(meta[col].notna().all() and (meta[col] == meta[col].astype(int)).all(),
              f"Noninteger {col}")
        meta[col] = meta[col].astype(int)
    check(np.array_equal(np.sort(meta.embedding_row), np.arange(len(meta))),
          "embedding_row must be a permutation of the saved vector rows")
    check(set(meta.route) == set(dm.route) == {"oil", "gas"}, "Unknown or missing route")
    check(meta.day_id.between(0, len(CAL)-1).all(), "Invalid day_id")
    proba = meta[["positive_mean", "negative_mean", "neutral_mean"]].to_numpy(float)
    check(np.isfinite(meta[SENTIMENT]).all().all() and np.isfinite(proba).all() and
          (proba >= -1e-5).all() and (proba <= 1.00001).all() and
          np.allclose(proba.sum(1), 1, atol=1e-3) and
          np.allclose(proba[:, 0]-proba[:, 1], meta.sentiment_mean, atol=1e-3),
          "Check CrudeBERT probabilities and sentiment = positive minus negative")
    dm["date"] = dates(dm.date)
    dm["available_from_utc"] = dates(dm.available_from_utc)
    dm["day_id"] = CAL.get_indexer(dm.date)
    check(dm.day_id.ge(0).all() and
          (dm.available_from_utc == dm.date + pd.Timedelta(days=1)).all(),
          "V5 news date or next-day availability changed")
    # Join on the full calendar before masking. Row order differs across the two files.
    joined = dm.merge(meta, on=["route", "day_id"], how="left", validate="one_to_one")
    check(joined.embedding_row.notna().sum() == len(meta), "Unmatched pooled rows")
    daily = {}
    for route in ("oil", "gas"):
        t = joined.loc[joined.route == route].sort_values("day_id").reset_index(drop=True)
        check(dates(t.date).equals(CAL), f"Incomplete {route} day index")
        for flag in ("raw_gap", "boundary", "usable"):
            check(t[flag].notna().all() and t[flag].isin([True,False]).all(), "Invalid quality flag")
        good = t.usable.to_numpy(bool)
        check(np.array_equal(good, ~(t.raw_gap.to_numpy(bool) | t.boundary.to_numpy(bool))),
              "Usability mask disagrees with gap and boundary flags")
        check(np.array_equal(t.raw_gap.to_numpy(bool),
                             CAL.isin(pd.date_range("2025-06-15", "2025-07-01"))) and
              np.array_equal(t.boundary.to_numpy(bool),
                             CAL.isin(pd.to_datetime(["2025-06-14", "2025-07-02"]))),
              f"Changed outage dates for {route}")
        check(good.sum() == 2265 and t.embedding_row.notna().sum() == 2267 and
              t.loc[t.raw_gap.astype(bool), "embedding_row"].isna().all(),
              f"Unexpected pooled coverage for {route}")
        check(np.array_equal(t.unique_titles[good], t.unique_headlines[good]) and
              t.unique_titles[good].gt(0).all() and t.articles[good].ge(t.unique_titles[good]).all(),
              f"{route} daily headline counts disagree. Check day_id and pooling.")
        daily[route] = t
        print(f"{route} | pooled {t.embedding_row.notna().sum()} | usable {good.sum()} | "
              f"raw gaps {int(t.raw_gap.sum())} | partial days {int(t.boundary.sum())}")
    return daily, vec


def market_features(x):
    # All three assets, with no future returns. Include today's move.
    return np.column_stack([x[:, -k:, :].sum(1) for k in (1, 5, 21, 60)] +
                           [x[:, -k:, :].std(1) for k in (5, 21, 60)])


def standardize(x, fit):
    avg, scale = x[fit].mean(0), x[fit].std(0)
    return np.clip((x-avg) / np.where(scale > 1e-10, scale, 1.), -6., 6.)


def bootstrap_weights(n):
    rng = np.random.default_rng(SEED)
    starts = rng.integers(n, size=(DRAWS, (n+BLOCK-1)//BLOCK, 1))
    pos = ((starts + np.arange(BLOCK)) % n).reshape(DRAWS, -1)[:, :n]
    weights = np.zeros((DRAWS, n), dtype=float)
    np.add.at(weights, (np.arange(DRAWS)[:, None], pos), 1./n)
    return weights



def run(root=ROOT):
    start = time.monotonic()
    root = Path(root)
    base = root/"fusion_v6/numerical_backbones_v1"
    news = root/"fusion_v6/news_features_v1"
    mem = root/"fusion_v5/event_memory_v1/daily_event_memory.parquet"
    windows = base/"numerical_windows.npz"
    if not windows.is_file():
        windows = locate(root/"fusion_v6", "numerical_windows.npz", "**/numerical_windows.npz")
        base = windows.parent
    meta = locate(news, "crudebert_daily_metadata.parquet", "*crude*meta*.parquet")
    vectors = locate(news, "crudebert_daily_embeddings.npy", "*crude*embed*.npy")
    o, e, d, train, val, test, x, y, mu, sd = load_windows(windows)
    daily, _ = read_news(mem, meta, vectors)
    clip = optional_clip(root)
    check(clip is not None, "V5.4 CLIP fingerprint mismatch. Use the same Drive as V6.")
    events = pd.read_parquet(mem.parent/"event_scores.parquet")
    check(not events.duplicated(["route","day_id","hid"]).any(), "Duplicate event")
    probs = load_scores(root,events)
    audit, records, scores, forecasts = [], [], [], []
    P = market_features(x)
    for route, names in [("oil", ASSETS[:2]), ("gas", ASSETS[2:])]:
        t = daily[route]
        ev = events.loc[events.route==route].copy()
        table, picks = select(ev, probs, t)
        audit.append(picks)
        with np.load(clip,allow_pickle=False) as z:
            weighted, uniform = z[route].astype(float)
        ok = t.usable.to_numpy(bool)
        check(np.isfinite(weighted).all() and np.isfinite(uniform).all(), "CLIP missing")
        # Same projection for both forms of CLIP. Fit on training days only.
        days = np.unique((d[train,None]+np.arange(-6,1)).ravel())
        proj = PCA(6,svd_solver="randomized",random_state=SEED).fit(uniform[days])
        def pool(a, lag=0):
            idx = d[:,None] - lag + np.arange(-6,1)
            mask = (idx.min(1)>=0) & ok[idx.clip(min=0)].all(1)
            vals = np.nan_to_num(np.asarray(a,float)[idx.clip(min=0)])
            block = np.column_stack([vals[:,-1], vals.mean(1)])
            block[~mask] = 0
            return block, mask
        C, active = pool(np.log1p(t[["articles","unique_titles"]].to_numpy(float)))
        check(active[train].all(), "Unexpected gap in training period")
        B = np.column_stack([P,C])
        # Only prior UTC days. Event relevance and novelty ranks are computed within day.
        both = np.column_stack([proj.transform(weighted),table["selected"]])
        delayed, delay_ok = pool(both,28)
        banks = dict(sentiment=pool(table["mean"])[0], representative=pool(table["one"])[0],
                     selected=pool(table["selected"])[0], clip_uniform=pool(proj.transform(uniform))[0],
                     clip_ranked=pool(proj.transform(weighted))[0], joint=pool(both)[0],
                     delayed28=delayed)
        for asset in names:
            j = ASSETS.index(asset)
            vol = x[:,:,j].std(1)
            v = x[:,-5:,j].std(1)/np.maximum(vol,1e-7)
            for h in H:
                actual = y[:,:h,j].sum(1)
                task = dict(asset=asset,horizon=h)
                pred, signs, n = fit(P,B,banks,actual,train,val|test,o,e,active,delay_ok,v,task,records)
                for split, mask in (("validation",val),("retrospective_test",test)):
                    idx = mask[val|test]
                    frame = pd.DataFrame(dict(origin=o[mask],split=split,**task,actual=actual[mask],
                                              news_active=active[mask],delay_active=delay_ok[mask],
                                              **{k:p[idx] for k,p in pred.items()},
                                              **{k:p[idx] for k,p in signs.items()}))
                    forecasts.append(frame)
                    scores.extend(measure(frame,task,split,pred,signs))
            print(asset,"finished | out-of-fold training rows",n,flush=True)
    out = root/"fusion_v6/event_v61"/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True)
    picked = pd.concat(audit,ignore_index=True)
    corpus = root/"cross_benchmark/E4/crudebert_input_corpus.parquet"
    if corpus.is_file():
        texts = pd.read_parquet(corpus,columns=["hid","headline"])
        picked = picked.merge(texts,on="hid",how="left",validate="many_to_one")
        check(picked.headline.notna().all(),"Missing selected headline text")
        import html
        picked["headline"] = picked.headline.map(html.unescape).map(
            lambda s: "'" + s if s.lstrip().startswith(("=","+","-","@")) else s)
    picked.to_csv(out/"chosen_headlines.csv",index=False)
    (out/"protocol.json").write_text(json.dumps(dict(
        design="Exploratory. Same V6 target dates. Same-day market returns assumed known. News through preceding UTC day.",
        inputs="Price summaries plus log counts. Last day and 7-day means. Any partial window falls back to price.",
        regression="Ridge with alpha 4*n, no intercept. Quarterly price+counts forecast errors for 2021-22. Text correction trained only on those errors.",
        selected="Mean and SD of signed CrudeBERT scores for five highest average within-day ranks of CLIP/E5 novelty and route affinity.",
        representative="Highest confidence in daily majority class. Class vote ties use confidence then ID.",
        joint="Rank-weighted CLIP (six training PCs) and selected CrudeBERT scores.",
        gated="Joint correction times min(1, current 5/60 volatility ratio divided by training 75th percentile).",
        early="Direct regression combining price, counts and joint text. No STL, macroeconomic series or full articles.",
        delayed="28 calendar days older news. gain_delayed compares each arm with gated_delay on common active days.",
        uncertainty="Pointwise 95% paired circular bootstrap, 42-origin blocks and 2000 draws. No multiple comparison adjustment.",
        train=int(train.sum()), validation=int(val.sum()), test=int(test.sum()), clip=clip.name,seed=SEED
    ),indent=2),encoding="utf8")
    pd.concat(forecasts).to_csv(out/"forecasts.csv",index=False)
    pd.DataFrame(records).to_csv(out/"folds.csv",index=False)
    m = pd.DataFrame(scores)
    m.to_csv(out/"metrics.csv",index=False)
    if "__file__" in globals() and Path(__file__).is_file():
        (out/"run.py").write_bytes(Path(__file__).read_bytes())
    for split,group in m.groupby("split",sort=False):
        print("\n",split,"| RMSE gain % vs price plus counts")
        print(group.pivot(index=["asset","horizon"],columns="model",values="gain_counts").dropna(axis=1,how="all").round(3).to_string())
        print("Gated correction | pointwise paired intervals | positive favors news")
        print(group.loc[group.model=="gated",["asset","horizon","gain_counts","low95","high95","gain_price","gain_zero","gain_delayed","direction"]].round(4).to_string(index=False))
        print("Directional accuracy % excluding flat outcomes")
        print(group[group.model.str.startswith("sign_")].pivot(index=["asset","horizon"],columns="model",values="direction").round(2).to_string())
    print("Retrospective only. Output",out,"| seconds",round(time.monotonic()-start,1))
    return out


def load_scores(root,events):
    folder=root/"cross_benchmark/E4/crudebert_embeddings_v1"
    paths=sorted(folder.rglob("*.npz"))
    check(paths, f"Cannot find CrudeBERT shards in {folder}")
    prob=np.full((565911,3),np.nan)
    for path in paths:
        with np.load(path,allow_pickle=False) as z:
            def read(keys):
                for k in keys:
                    if k in z.files: return z[k]
                raise ValueError(f"Unknown shard schema {path.name} {z.files}")
            ids=read(["hid","hids","headline_hids"]).astype(int).ravel()
            check((ids>=0).all() and (ids<len(prob)).all() and len(np.unique(ids))==len(ids)
                  and np.isnan(prob[ids]).all(),"Invalid or duplicate hid")
            prob[ids]=read(["probabilities","probs","prob"])
    check(np.isfinite(prob).all() and prob.min()>=0 and prob.max()<=1
          and np.allclose(prob.sum(1),1,atol=.001),"Incomplete probability cache")
    check(events.hid.between(0,len(prob)-1).all(),"Unknown headline ID")
    print("Checked",len(prob),"headline probabilities")
    return prob


def select(g,prob,t):
    p=prob[g.hid.to_numpy(int)]
    g["cls"]=p.argmax(1)
    g["confidence"]=p.max(1)
    g["signal"]=p[:,0]-p[:,1]
    cols=["clip_novelty_7d","clip_affinity_28d","e5_novelty_7d","e5_affinity_28d"]
    ranks=g.groupby("day_id")[cols].rank(pct=True).fillna(.5)
    g["rank_score"]=ranks.mean(axis=1)
    # Majority vote, then strongest confidence in that class. Ties use confidence and hid.
    g["votes"]=g.groupby(["day_id","cls"]).hid.transform("size")
    g=g[g.day_id.isin(np.flatnonzero(t.usable.to_numpy(bool)))]
    one=g.sort_values(["votes","confidence","hid"],ascending=[False,False,True]).drop_duplicates("day_id")
    top=g.sort_values(["rank_score","hid"],ascending=[False,True]).groupby("day_id").head(5)
    def summary(a):
        s=a.groupby("day_id").signal.agg(["mean","std"]).reindex(range(len(CAL)))
        return s.fillna(0).to_numpy()
    avg=summary(g)
    ok=t.usable.to_numpy(bool)
    np.testing.assert_allclose(avg[ok,0],t.sentiment_mean[ok],atol=.001)
    np.testing.assert_array_equal(g.groupby("day_id").size().reindex(range(len(CAL))).to_numpy()[ok],
                                  t.unique_titles[ok])
    picks=pd.concat([one.assign(method="representative"),top.assign(method="top5")])
    picks["date"]=CAL[picks.day_id.to_numpy(int)]
    return dict(mean=avg,one=summary(one),selected=summary(top)),picks[
        ["date","route","method","hid","signal","rank_score","confidence"]]


def predict(a,y,f,q):
    z=standardize(a,f)
    return Ridge(alpha=4.*f.sum(),fit_intercept=False).fit(z[f],y[f]).predict(z[q])


def fit(P,B,banks,y,tr,q,o,e,active,delay_ok,v,task,records):
    # Fixed regularization. Quarterly residual labels use strictly earlier completed forecasts.
    err=np.full(len(y),np.nan)
    for start in pd.date_range("2021-01-01","2022-10-01",freq="QS"):
        f=tr & (e<start)
        score=tr & (o>=start) & (o<start+pd.DateOffset(months=3))
        if not score.any(): continue
        check(f.sum()>=80 and e[f].max()<o[score].min(),"Training target overlap")
        err[score]=y[score]-predict(B,y,f,score)
        records.append(dict(**task,fit_n=f.sum(),last_fit_target=e[f].max(),
                            first_scored=o[score].min(),score_n=score.sum()))
    use=np.isfinite(err)&tr&active&delay_ok
    check(use.sum()>200,"Insufficient residual examples")
    price=predict(P,y,tr,q)
    ctrl=np.where(active[q],predict(B,y,tr,q),price)
    pred=dict(zero=np.zeros(len(ctrl)),price=price,counts=ctrl)
    for key,a in banks.items():
        correction=predict(a,err,use,q)
        valid=active[q] & (delay_ok[q] if key=="delayed28" else True)
        pred[key]=ctrl+np.where(valid,correction,0.)
    joint=banks["joint"]
    early=np.column_stack([B,joint])
    pred["early"]=np.where(active[q],predict(early,y,tr,q),price)
    # Fixed gate. Shrink corrections during quiet markets, cap the multiplier at one.
    gate=np.clip(v[q]/max(np.quantile(v[tr],.75),1e-8),0,1)
    pred["gated"]=ctrl+gate*(pred["joint"]-ctrl)
    pred["gated_delay"]=ctrl+gate*(pred["delayed28"]-ctrl)
    from sklearn.linear_model import LogisticRegression
    f=tr & (np.abs(y)>1e-8)
    def logit(A):
        z=standardize(A,f)
        model=LogisticRegression(C=1/f.sum(),max_iter=500).fit(z[f],y[f]>0)
        return model.predict(z[q]).astype(int)*2-1
    sp=logit(P)
    signs=dict(sign_price=sp,sign_counts=np.where(active[q],logit(B),sp),
               sign_joint=np.where(active[q],logit(early),sp),
               sign_majority=np.full(len(ctrl),1 if np.mean(y[f]>0)>=.5 else -1))
    return pred,signs,use.sum()


def measure(frame,task,split,pred,signs):
    y=frame.actual.to_numpy()
    nz=np.abs(y)>1e-8
    w=bootstrap_weights(len(y))
    losses={k:(frame[k].to_numpy()-y)**2 for k in pred}
    def gain(a,b):
        return 100*(1-np.sqrt(np.mean(a)/np.mean(b)))
    for k in [*pred,*signs]:
        arr=frame[k].to_numpy()
        row=dict(**task,split=split,model=k,n=len(y),news_n=frame.news_active.sum(),
                 direction=100*(np.sign(arr[nz])==np.sign(y[nz])).mean() if k!="zero" else np.nan)
        if k in pred:
            a=losses[k]
            lo,hi=np.percentile(100*(1-np.sqrt((w@a)/(w@losses["counts"]))),[2.5,97.5])
            common=(frame.news_active & frame.delay_active).to_numpy()
            row.update(rmse=np.sqrt(a.mean()),mae=np.abs(arr-y).mean(),
                       gain_counts=gain(a,losses["counts"]),low95=lo,high95=hi,
                       gain_price=gain(a,losses["price"]),gain_zero=gain(a,losses["zero"]),
                       gain_delayed=gain(a[common],losses["gated_delay"][common]))
        yield row


def main(root=ROOT):
    with threadpool_limits(limits=2):
        return run(Path(root))


if __name__=="__main__":
    main()
