"""Offline GeoEnergy V6.2. All forecasts are retrospective. No cloud queries."""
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
    # are outside the matched training comparison. Require 35 days for the 28-day placebo.
    use = np.logical_or.reduce(masks) & (o >= pd.Timestamp("2021-02-05"))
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


def directory():
    rel="MyDrive/GeoEnergy/fusion_v6/gal_enrichment_v2"
    base=Path("/content")
    roots=[p/rel for p in [base/"drive",*base.glob("geo_drive_*")]
           if (p/rel/"historical_manifest.parquet").is_file()]
    if len(roots)!=1:
        raise RuntimeError(f"Expected one mounted GeoEnergy manifest. Found {roots}. Pass folder=Path(...) explicitly.")
    return roots[0]

def prepare(frame):
    df=frame.copy()
    df["observed"]=pd.to_datetime(df.observed,utc=True)
    df=df.loc[df.observed.dt.year.between(2021,2025)].copy()
    if not df.record_id.str.fullmatch(r"\d{14}-T?\d+",na=False).all():
        raise ValueError("Unrecognized record ID. Inspect the manifest.")
    df["month"]=df.record_id.str[:6]
    day_ok=df.observed.dt.strftime("%Y%m%d").eq(df.record_id.str[:8])
    issue=df.record_id.duplicated(keep=False)|~day_ok
    return df.loc[~issue].copy(),df.loc[issue].copy()

import html, re, zipfile
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

def words(s):
    return " ".join(re.findall(r"\w+",html.unescape(s).casefold()))

def audit(folder,out,expected=623575):
    source=folder/'bq_monthly_v1'
    import pyarrow.parquet as pq
    path=folder/'historical_manifest.parquet'
    cols=pq.read_schema(path).names
    title=next((c for c in ('headline','title','headline_text','headline_id') if c in cols),None)
    check(title is not None,f'Missing original titles or IDs in {cols}')
    manifest=pd.read_parquet(path,columns=['record_id','observed','oil','gas',title])
    if title=='headline_id':
        bank=folder.parents[1]/'cross_benchmark/E4/crudebert_input_corpus.parquet'
        lookup=pd.read_parquet(bank,columns=['headline_id','headline']).set_index('headline_id')
        manifest['headline']=manifest.headline_id.map(lookup.headline)
        check(manifest.headline.notna().all(),'Original headline lookup incomplete')
    else:
        manifest=manifest.rename(columns={title:'headline'})
    eligible,bad=prepare(manifest)
    del manifest
    check(len(eligible)==expected,"Wrong manifest size")
    print("Eligible",len(eligible),"quarantined",len(bad))
    frames=[]; stats=[]
    for key,m in eligible.groupby('month',sort=True):
        files=[p for p in source.glob(key+'_*.parquet') if re.fullmatch(key+r'_[0-9a-f]{16}\.parquet',p.name)]
        check(len(files)==1,f"Expected one checkpoint for {key}. Found {files}")
        fields=['record_id','status','gal_title','gal_date','domain','description','lang']
        q=pd.read_parquet(files[0],columns=fields)
        check(q.record_id.is_unique and set(q.record_id)==set(m.record_id),f"IDs differ for {key}")
        a=m.merge(q,on='record_id',validate='one_to_one')
        a['day']=a.observed.dt.tz_localize(None).dt.normalize()
        s=a.description.fillna('').astype(str)
        d=s.map(words)
        h=a.headline.fillna('').map(words)
        gal=dates(a.gal_date)
        time_ok=(gal.normalize()==dates(a.day)) & (gal<dates(a.day)+pd.Timedelta(days=1))
        ok=(a.status.eq('matched') & time_ok & h.ne('') & h.eq(a.gal_title.fillna('').map(words))
            & d.str.len().ge(40) & ~s.str.contains(r'<img|javascript:|<script|https?://',case=False)
            & pd.Series([len(set(v.split())-set(u.split()))>=5 for u,v in zip(h,d)],index=a.index))
        stats.append(dict(month=key,rows=len(a),matched=int(a.status.eq('matched').sum()),
            ambiguous=int(a.status.eq('ambiguous').sum()),nonempty=int(s.str.strip().ne('').sum()),
            strict=int(ok.sum()),english_strict=int((ok & a.lang.eq('en')).sum())))
        # Keep all original headlines in the frozen CLIP bank. Deduplicate descriptions within day and route.
        frames.append(pd.DataFrame(dict(day=a.day[ok],oil=a.oil[ok],gas=a.gas[ok],text=d[ok])))
        if key.endswith('12'): print('Audited through',key,flush=True)
    coverage=pd.DataFrame(stats)
    check(len(coverage)==60,"Incomplete archive")
    coverage.to_csv(out/'coverage.csv',index=False)
    print(coverage.groupby(coverage.month.str[:4]).sum(numeric_only=True).to_string())
    print('Strict descriptions',coverage.strict.sum(),'of',len(eligible))
    return pd.concat(frames,ignore_index=True)

def run(folder=None,expected=623575):
    folder=directory() if folder is None else Path(folder)
    root=folder.parents[1]
    out=folder/'results_v62'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out.mkdir(parents=True)
    clip=optional_clip(root)
    check(clip is not None,"Missing matching V5.4 frozen CLIP cache")
    o,e,d,tr,val,test,x,y,_,_=load_windows(root/'fusion_v6/numerical_backbones_v1/numerical_windows.npz')
    daily=pd.read_parquet(root/'fusion_v5/event_memory_v1/daily_event_memory.parquet')
    desc=audit(folder,out,expected)
    P=market_features(x)
    W={k:bootstrap_weights(k) for k in (val.sum(),test.sum())}
    rows=[]; forecasts=[]
    for route,assets in [('oil',(0,1)),('gas',(2,))]:
        t=daily[daily.route==route].sort_values('date')
        check(dates(t.date).equals(CAL) and dates(t.available_from_utc).equals(CAL+pd.Timedelta(days=1)),"Unexpected calendar")
        valid=t.usable.to_numpy(bool)
        q=desc[desc[route].fillna(False).astype(bool)].drop_duplicates(['day','text'])
        docs=q.groupby('day').text.agg(' '.join).reindex(CAL,fill_value='')
        docs.loc[~valid]=''
        volume=np.log1p(q.groupby('day').size().reindex(CAL,fill_value=0).to_numpy())[:,None]
        idx=d[:,None]+np.arange(-6,1)
        check(idx.min()>=28 and (CAL[d]<o).all(),"Invalid lag")
        good=valid[idx].all(1)
        earlier=valid[idx-28].all(1)
        fit=tr & good & earlier
        days=np.unique(idx[fit].ravel())
        check(len(days)>50 and CAL[days].max()<o[val].min(),"Insufficient or overlapping train data")
        with np.load(clip,allow_pickle=False) as z: vectors=z[route][1].astype(float)
        pc=PCA(8,svd_solver='randomized',random_state=610).fit(vectors[days]).transform(vectors)
        # Separate train-only vocabulary and projection per route.
        tf=TfidfVectorizer(max_features=12000,sublinear_tf=True,min_df=3,dtype=np.float32)
        tf.fit(docs.iloc[days])
        A=tf.transform(docs)
        sv=TruncatedSVD(8,random_state=610).fit(A[days])
        T=sv.transform(A)
        def pool(a,k=0):
            return np.column_stack((a[d-k],a[idx-k].mean(1)))
        C=np.column_stack((P,pool(np.log1p(t[['articles','unique_titles']].fillna(0).to_numpy(float)))))
        L=np.column_stack((C,pool(pc)))
        B=np.column_stack((L,pool(volume)))
        Z=np.column_stack((B,pool(T)))
        D=np.column_stack((B,pool(T,28)))
        Y=np.column_stack([y[:,:h,j].sum(1) for j in assets for h in H])
        preds={'zero':np.zeros_like(Y)}
        for name,X in [('price',P),('counts',C),('clip',L),('control',B),('enriched',Z),('delayed',D)]:
            U=standardize(X,fit)
            pred=Ridge(alpha=4.*fit.sum(),fit_intercept=False).fit(U[fit],Y[fit]).predict(U)
            if name!='price': pred[~good]=preds['price'][~good]
            if name=='delayed': pred[~earlier]=preds['control'][~earlier]
            preds[name]=pred
        print(route,'fit',fit.sum(),'active test',good[test].sum(),flush=True)
        for split,mask in [('validation',val),('retrospective_test',test)]:
            for k,(j,h) in enumerate((j,h) for j in assets for h in H):
                actual=Y[mask,k]
                meta=dict(split=split,asset=ASSETS[j],h=h)
                p={n:v[mask,k] for n,v in preds.items()}
                forecasts.append(pd.DataFrame(dict(**meta,origin=o[mask],actual=actual,active=good[mask],
                                                     lag_available=earlier[mask],**p)))
                sq={n:(v-actual)**2 for n,v in p.items()}
                rm={n:np.sqrt(v.mean()) for n,v in sq.items()}
                nz=np.abs(actual)>1e-8
                for n,v in p.items():
                    draws=100*(1-np.sqrt((W[len(v)]@sq[n])/(W[len(v)]@sq['control'])))
                    lo,hi=np.percentile(draws,[2.5,97.5])
                    common=good[mask]&earlier[mask]
                    rows.append(dict(**meta,model=n,n=len(v),rmse=rm[n],mae=np.abs(v-actual).mean(),
                        direction_pct=100*(np.sign(v[nz])==np.sign(actual[nz])).mean() if n!='zero' else np.nan,
                        gain_control=100*(1-rm[n]/rm['control']),low95=lo,high95=hi,
                        gain_price=100*(1-rm[n]/rm['price']),gain_zero=100*(1-rm[n]/rm['zero']),
                        gain_delayed_common=100*(1-np.sqrt(sq[n][common].mean()/sq['delayed'][common].mean()))))
    M=pd.DataFrame(rows)
    M.to_csv(out/'metrics.csv',index=False)
    f=pd.concat(forecasts,ignore_index=True)
    check(len(f)==6210 and not f.duplicated(['asset','h','origin']).any(),"Calendar mismatch")
    f.to_csv(out/'forecasts.csv',index=False)
    for split,g in M[M.model=='enriched'].groupby('split',sort=False):
        print('\n',split,'| positive gain_control favors description text')
        print(g[['asset','h','gain_control','low95','high95','gain_price','gain_zero','gain_delayed_common']].round(4).to_string(index=False))
    (out/'README.txt').write_text("""GeoEnergy V6.2 exploratory daily regression, 2021-25 inputs.
Train from 5 Feb 2021 through targets ending by Dec 2022, validate 2023 and replay 2024-25.
All arms share training origins, fixed penalty 4*n, and identical evaluation dates.
Price uses daily returns through origin. Counts adds log article and title counts.
Clip adds 8 train-only PCs of cached daily uniform headline CLIP. Control adds log unique eligible description counts.
Enriched adds daily description TF-IDF with 8 train-only SVD dimensions. Delayed shifts the description features 28 days.
News features include day t-1 and mean t-7 to t-1. An incomplete news week falls back to price.
Strict filter uses same-day metadata, exact normalized titles, >=40 characters and >=5 additional terms.
No original article availability guarantee. GAL dates are metadata proxies. Unverified, retrospective, no trading claims.
Gains are percent reductions in RMSE. low95/high95 are pointwise paired 42-origin circular block intervals vs control, 2000 draws.
gain_delayed_common uses only dates with both complete news windows. Direction excludes near-zero outcomes.
""")
    if '__file__' in globals() and Path(__file__).is_file():
        (out/'analysis.py').write_bytes(Path(__file__).read_bytes())
    bundle=out.parent/(out.name+'.zip')
    with zipfile.ZipFile(bundle,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        for p in out.iterdir(): archive.write(p,p.name)
    print('RESULTS ZIP',bundle)
    return bundle

def main(folder=None):
    with threadpool_limits(limits=2):
        return run(folder)

# Extension: original run() remains unchanged for exact short-horizon replay.
def extend(root, out):
    root, out = Path(root), Path(out)
    folder = root/'fusion_v6/gal_enrichment_v2'
    market = pd.read_parquet(root/'fusion_v6/numerical_backbones_v1/market_prices.parquet')
    market = market.loc[:'2025-12-31', list(ASSETS)].sort_index()
    market.index = dates(market.index)
    check(market.index.is_unique, 'Duplicate market dates')
    logp = np.log(market.where(market>0))
    ret = logp.diff()
    a = ret.to_numpy()
    h=252
    pos=np.arange(59,len(a)-h)
    pos=np.array([i for i in pos if np.isfinite(a[i-59:i+h+1]).all()])
    o=market.index[pos]; e=market.index[pos+h]
    use=o>=pd.Timestamp('2021-02-05'); pos=pos[use]; o=o[use]; e=e[use]
    d=CAL.get_indexer(o-pd.Timedelta(days=1)); idx=d[:,None]+np.arange(-6,1)
    check(idx.min()>=28 and (d>=0).all(), 'Invalid annual news alignment')
    P=market_features(np.stack([a[i-59:i+1] for i in pos]))
    Y=logp.to_numpy()[pos+h]-logp.to_numpy()[pos]
    tr=e<=pd.Timestamp('2022-12-31'); test=(o>=pd.Timestamp('2024-01-01')) & (e<=pd.Timestamp('2025-12-31'))
    val=(o>=pd.Timestamp('2023-01-01')) & (e<=pd.Timestamp('2023-12-31'))
    print('Annual origins:', int(tr.sum()),int(val.sum()),int(test.sum()))
    daily=pd.read_parquet(root/'fusion_v5/event_memory_v1/daily_event_memory.parquet')
    clip=optional_clip(root); check(clip is not None,'Missing verified CLIP cache')
    desc=audit(folder,out)
    rows=[]
    for route, assets in [('oil',(0,1)),('gas',(2,))]:
        t=daily[daily.route==route].sort_values('date')
        check(dates(t.date).equals(CAL) and dates(t.available_from_utc).equals(CAL+pd.Timedelta(days=1)), 'News calendar mismatch')
        valid=t.usable.to_numpy(bool); good=valid[idx].all(1); earlier=valid[idx-28].all(1)
        fit=tr & good & earlier; check(fit.sum()>=50,'Insufficient annual matched training rows')
        days=np.unique(idx[fit].ravel())
        q=desc[desc[route].fillna(False).astype(bool)].drop_duplicates(['day','text'])
        docs=q.groupby('day').text.agg(' '.join).reindex(CAL,fill_value=''); docs.loc[~valid]=''
        volume=np.log1p(q.groupby('day').size().reindex(CAL,fill_value=0).to_numpy())[:,None]
        with np.load(clip,allow_pickle=False) as z: vectors=z[route][1].astype(float)
        pc=PCA(8,svd_solver='randomized',random_state=610).fit(vectors[days]).transform(vectors)
        tf=TfidfVectorizer(max_features=12000,sublinear_tf=True,min_df=3,dtype=np.float32).fit(docs.iloc[days])
        A=tf.transform(docs); T=TruncatedSVD(8,random_state=610).fit(A[days]).transform(A)
        def pool(v,k=0): return np.column_stack((v[d-k],v[idx-k].mean(1)))
        C=np.column_stack((P,pool(np.log1p(t[['articles','unique_titles']].fillna(0).to_numpy(float)))))
        L=np.column_stack((C,pool(pc))); B=np.column_stack((L,pool(volume)))
        Z=np.column_stack((B,pool(T))); D=np.column_stack((B,pool(T,28)))
        preds={'zero':np.zeros_like(Y)}
        for name,X in [('price_full',P),('price',P),('counts',C),('clip',L),('control',B),('enriched',Z),('delayed',D)]:
            mask=tr if name=='price_full' else fit
            # Full history baseline is added separately below; this arm uses all eligible news-era origins.
            U=standardize(X,mask); pred=Ridge(alpha=4.*mask.sum(),fit_intercept=False).fit(U[mask],Y[mask]).predict(U)
            if name not in ('price','price_full'): pred[~good]=preds['price'][~good]
            if name=='delayed': pred[~earlier]=preds['control'][~earlier]
            preds[name]=pred
        for split,mask in [('validation',val),('retrospective_test',test)]:
            for j in assets:
                for name,p in preds.items():
                    rows.append(pd.DataFrame(dict(asset=ASSETS[j],h=252,split=split,origin=o[mask],target_end=e[mask],actual=Y[mask,j],prediction=p[mask,j],model=name,train_n=int((tr if name=='price_full' else fit).sum()))))
    f=pd.concat(rows,ignore_index=True); f.to_csv(out/'annual_forecasts.csv',index=False)
    return f

def long_price(root,out):
    # Separate per-commodity calendars, endpoint log returns, expanding annual-origin backtest.
    rows=[]; status=[]
    for asset,sid in zip(ASSETS,('DCOILWTICO','DCOILBRENTEU','DHHNGSP')):
        paths=sorted((root/'data/raw/fred').rglob(sid+'.csv'))
        check(bool(paths),f'Missing raw FRED series {sid}')
        df=pd.read_csv(paths[0]); dc=next(c for c in df if c.lower() in ('date','observation_date'))
        s=pd.Series(pd.to_numeric(df[sid],errors='coerce').to_numpy(),index=pd.to_datetime(df[dc])).sort_index().loc[:'2025-12-31'].dropna()
        check(s.index.is_unique,'Duplicate FRED dates')
        lp=np.log(s.where(s>0)); r=lp.diff(); X=pd.concat([r.rolling(k).sum() for k in (1,5,21,60,252)]+[r.rolling(k).std() for k in (5,21,60,252)],axis=1).to_numpy()
        for h in (252,1260,2520):
            y=(lp.shift(-h)-lp).to_numpy(); n=len(s); ends=np.arange(n)+h
            valid=np.isfinite(X).all(1)&np.isfinite(y)&(ends<n)
            # One origin per year, not a claim of independent multi-year outcomes.
            candidates=np.flatnonzero(valid); origins=pd.Series(candidates,index=s.index[candidates]).groupby(s.index[candidates].year).last().to_numpy()
            count=0
            for i in origins:
                fit=valid & (ends<i)
                # Require at least one horizon of eligible training origins, conservatively skip otherwise.
                if fit.sum()<h: continue
                U=standardize(X,fit); m=Ridge(alpha=4.*fit.sum(),fit_intercept=False).fit(U[fit],y[fit]); p=float(m.predict(U[i:i+1])[0])
                for name,v in [('zero',0.),('price_ridge',p)]: rows.append(dict(asset=asset,h=h,split='expanding_annual_origins',origin=s.index[i],target_end=s.index[i+h],actual=y[i],prediction=v,model=name,train_n=int(fit.sum())))
                count+=1
            status.append(dict(asset=asset,h=h,first_price=s.index.min(),last_price=s.index.max(),evaluation_origins=count,approx_nonoverlap_upper_bound=count/(h/252),status='exploratory' if count else 'insufficient_history'))
    pd.DataFrame(status).to_csv(out/'long_horizon_coverage.csv',index=False)
    f=pd.DataFrame(rows); f.to_csv(out/'long_price_forecasts.csv',index=False); return f

def metrics(f):
    if f.empty: return pd.DataFrame()
    f=f.copy(); f['sq']=(f.actual-f.prediction)**2; f['ae']=abs(f.actual-f.prediction)
    keys=['asset','h','split']; m=f.groupby(keys+['model']).agg(n=('sq','size'),mse=('sq','mean'),mae=('ae','mean')).reset_index(); m['rmse']=np.sqrt(m.pop('mse'))
    for control in ('zero','price','counts','control'):
        ref=m[m.model==control][keys+['rmse']].rename(columns={'rmse':'ref'})
        m=m.merge(ref,on=keys,how='left'); m['gain_vs_'+control]=100*(1-m.rmse/m.pop('ref'))
    return m

def main_multihorizon(root=None,reproduce=True):
    root=directory().parents[1] if root is None else Path(root)
    out=root/'fusion_v6/multihorizon'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'); out.mkdir(parents=True)
    with threadpool_limits(limits=2):
        if reproduce:
            bundle=run(root/'fusion_v6/gal_enrichment_v2')
            with zipfile.ZipFile(bundle) as z:
                for name in ('metrics.csv','forecasts.csv'): (out/('original_'+name)).write_bytes(z.read(name))
        annual=extend(root,out); long=long_price(root,out)
        metrics(annual).to_csv(out/'annual_metrics.csv',index=False); metrics(long).to_csv(out/'long_price_metrics.csv',index=False)
    (out/'README.txt').write_text('Original V6.2 short horizons unchanged. Annual news model uses fixed pre-2023 labels, same architecture and 7-day news features; annual validation may be empty. Annual price_full means all eligible news-era origins, not all historical prices. Long price models use separate FRED calendars, endpoint log returns and expanding annual origins, no news. Overlapping outcomes, retrospective selection, no independent confirmation. Five/ten-year results may be unavailable. No live price forecasts or calibrated intervals.\n')
    bundle=out.with_suffix('.zip')
    with zipfile.ZipFile(bundle,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in out.iterdir(): z.write(p,p.name)
    print('RESULTS',bundle); return bundle

if __name__=='__main__':
    main_multihorizon()
