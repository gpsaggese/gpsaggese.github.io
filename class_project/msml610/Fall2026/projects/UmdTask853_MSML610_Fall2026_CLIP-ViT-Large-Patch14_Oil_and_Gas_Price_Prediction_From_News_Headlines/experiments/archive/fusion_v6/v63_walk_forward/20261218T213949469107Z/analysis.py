"""GeoEnergy V6.3. Frozen E5 weights require a download.. All forecasts are retrospective. No cloud queries."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import numpy as np
import pandas as pd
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
        fields=['record_id','status','gal_title','gal_date','domain','description','lang','amounts','organizations']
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
        ok &= a.lang.eq("en").fillna(False)
        # Keep all original headlines in the frozen CLIP bank. Deduplicate descriptions within day and route.
        frames.append(pd.DataFrame(dict(day=a.day[ok],oil=a.oil[ok],gas=a.gas[ok],text=d[ok],title=h[ok],domain=a.domain[ok],
            amount=a.amounts[ok].fillna(''),org=a.organizations[ok].fillna(''),
            raw=s[ok].map(html.unescape))))
        if key.endswith('12'): print('Audited through',key,flush=True)
    coverage=pd.DataFrame(stats)
    check(len(coverage)==60,"Incomplete archive")
    coverage.to_csv(out/'coverage.csv',index=False)
    print(coverage.groupby(coverage.month.str[:4]).sum(numeric_only=True).to_string())
    print('Strict descriptions',coverage.strict.sum(),'of',len(eligible))
    return pd.concat(frames,ignore_index=True)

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


TOPICS={
 'supply':r'production|output|supply|drilling|rig counts?|opec|supply cuts?',
 'demand':r'demand|consumption|refinery|refineries|heating|cooling|cold snap|heat wave',
 'storage':r'inventor(?:y|ies)|stockpiles?|storage|withdrawals?|injections?|strategic petroleum reserve',
 'disruption':r'outages?|explosion|hurricane|shutdown|disruption|sabotage|force majeure|shut in|strikes?',
 'trade':r'exports?|imports?|pipelines?|lng|shipments?|tanker[s]?|strait of hormuz',
 'policy':r'sanctions?|embargo|invasion|ceasefire|missiles?|attacks?|blockade|price cap',
}
QUANTITY=r'\b\d[\d,.]*\s*(?:(?:million|billion|thousand|mn)\s*)?(?:barrels?|bbl|bpd|mbpd|bcf|mcf|tcf|bcm|cubic (?:metres|meters|feet)|mtpa)\b'
MODEL='intfloat/e5-large-v2'

def events(a,out):
    s=a.title+' '+a.text
    for key,pat in TOPICS.items():
        a[key]=s.str.contains(r'\b(?:'+pat+r')\b')
    a['physical']=a.raw.str.contains(QUANTITY,case=False)|a.amount.str.contains(QUANTITY,case=False)
    a['institution']=a.org.str.contains(r'\b(?:OPEC|EIA|IEA|Energy Information Administration|International Energy Agency|Organization of the Petroleum Exporting Countries)\b',case=False)
    keep=a[list(TOPICS)].any(axis=1)&~s.str.contains(r'\b(?:dividend|share repurchase|price target|cagr|stock rating|insider trading)\b')
    a=a.loc[keep].sort_values(['day','text','title','domain']).reset_index(drop=True)
    check(len(a)>0,'No event records')
    a['month']=a.day.dt.strftime('%Y%m')
    a.groupby('month')[list(TOPICS)+['physical','institution']].sum().to_csv(out/'topics.csv')
    print('English event candidates',len(a),flush=True)
    return a

def encode(a,cache,out):
    import torch
    from transformers import AutoTokenizer,AutoModel
    from huggingface_hub import model_info
    check(torch.cuda.is_available(),'Select GPU in Colab and reconnect Drive.')
    cache.mkdir(exist_ok=True,parents=True)
    rev=cache/'revision.txt'
    if not rev.exists(): rev.write_text(model_info(MODEL).sha)
    sha=rev.read_text().strip()
    check(bool(re.fullmatch('[a-f0-9]{40}',sha)),'Check cached model revision')
    (out/'encoder.txt').write_text(MODEL+'@'+sha+' mean pooling, normalized, passage prefix, max length 128')
    model=None
    print('E5 revision',sha,flush=True)
    a['code']=-1
    chunks=[]
    start=0
    for month,g in a.groupby('month'):
        texts,idx=np.unique(('passage: '+g.title+'. '+g.raw.str.slice(0,1500)).to_numpy(str),return_inverse=True)
        a.loc[g.index,'code']=start+idx.reshape(-1)
        start+=len(texts)
        tag=hashlib.sha256((sha+json.dumps(texts.tolist())).encode()).hexdigest()[:20]
        p=cache/f'{month}_{tag}.npy'
        if p.exists():
            v=np.load(p,allow_pickle=False)
        else:
            if model is None:
                tok=AutoTokenizer.from_pretrained(MODEL,revision=sha)
                model=AutoModel.from_pretrained(MODEL,revision=sha).half().cuda().eval()
            batches=[]
            with torch.inference_mode():
                for j in range(0,len(texts),32):
                    x=tok(texts[j:j+32].tolist(),padding=True,truncation=True,max_length=128,return_tensors='pt').to('cuda')
                    h=model(**x).last_hidden_state.float()
                    mask=x['attention_mask'].unsqueeze(-1)
                    emb=(h*mask).sum(1)/mask.sum(1).clamp_min(1)
                    batches.append(torch.nn.functional.normalize(emb,dim=1).cpu().numpy().astype('float16'))
            v=np.vstack(batches)
            check(np.isfinite(v).all(),'Nonfinite E5 output')
            tmp=p.with_suffix('.tmp.npy')
            np.save(tmp,v)
            tmp.replace(p)
        check(v.shape==(len(texts),1024) and np.isfinite(v).all(),'Invalid E5 cache '+str(p))
        chunks.append(v)
        print(month,len(v),'E5 vectors ready',flush=True)
    return np.vstack(chunks)

def kernels(a,V,t,clip,d,out,route):
    valid=t.usable.to_numpy(bool)
    idx=d[:,None]+np.arange(-6,1)
    check(idx.min()>=28,'Insufficient lag history')
    groups=a.loc[a[route].fillna(False).astype(bool)].drop_duplicates(['day','text'])
    cols=list(TOPICS)+['physical','institution']
    daily=np.zeros((len(CAL),len(cols)+3))
    vec=np.zeros((len(CAL),V.shape[1]),dtype='float32')
    for day,g in groups.groupby('day'):
        i=CAL.get_loc(day)
        if not valid[i]: continue
        v=V[g.code.to_numpy(int)].astype('float32')
        old=vec[max(i-7,0):i]
        # Semantic distance from the most similar prior daily centroid.
        novelty=1-np.clip((v@old.T).max(axis=1),0,1)
        w=(.1+novelty)*(1+.5*g.physical.to_numpy(float)+.25*g.institution.to_numpy(float))
        z=w@v
        vec[i]=z/max(np.linalg.norm(z),1e-8)
        daily[i]=[*np.log1p(g[cols].sum().to_numpy(float)),np.log1p(len(g)),np.log1p(g.domain.nunique()),novelty.mean()]
    check(daily.sum()>0,'Empty event route')
    pd.DataFrame(daily,index=CAL,columns=['log_'+c for c in cols]+['log_events','log_domains','novelty']).to_csv(out/f'{route}_daily.csv')
    counts=np.log1p(t[['articles','unique_titles']].fillna(0).to_numpy(float))
    sentiment=t[SENTIMENT].fillna(0).to_numpy(float)
    with np.load(clip,allow_pickle=False) as data: cl=data[route][1].astype('float32')
    cl[~valid]=0
    def gram(x,k=0):
        z=np.column_stack([x[d-k],x[idx-k].mean(1)]).astype(float)
        check(np.isfinite(z).all(),'Invalid features')
        return z@z.T
    parts=[gram(x) for x in (counts,cl,sentiment,daily[:,-3:-1],daily,vec)]
    heads=parts[:3]
    content=np.column_stack((daily[:,:-3],daily[:,-1]))
    return dict(counts=parts[:1],headlines=heads,volume=parts[:4],events=heads+[parts[4]],
                full=parts[:4]+[gram(content),parts[5]],delayed=parts[:4]+[gram(content,28),gram(vec,28)]),valid[idx].all(1),valid[idx-28].all(1)

def walk(o,e,P,Y,K,good,earlier):
    # Only previously matured labels enter the price and residual regressions.
    from scipy.linalg import solve
    raw={k:np.zeros_like(Y) for k in K}
    pred={k:np.zeros_like(Y) for k in K}
    weights={k:np.zeros_like(Y) for k in K}
    price=np.zeros_like(Y)
    done=np.zeros(len(o),bool)
    ready=done.copy()
    logs=[]
    for month in o.to_period('M').unique():
        now=np.flatnonzero(o.to_period('M')==month)
        past=e<o[now[0]]
        if past.sum()<80: continue
        X=standardize(P,past)
        price[now]=Ridge(alpha=4*past.sum(),fit_intercept=False).fit(X[past],Y[past]).predict(X[now])
        hist=np.flatnonzero(past&done&good&earlier)
        done[now]=True
        if len(hist)<64: continue
        err=Y-price
        logs.append(dict(month=str(month),first=o[now[0]],last_label=e[past].max(),n_price=past.sum(),n_residual=len(hist)))
        # Center each feature block on history and normalize by its historical total variance.
        memo={}
        def centered(G):
            if id(G) not in memo:
                train=G[np.ix_(hist,hist)]
                test=G[np.ix_(now,hist)]
                m=train.mean(0)
                center=train-m-m[:,None]+m.mean()
                scale=max(1e-10,center.trace()/len(hist))
                memo[id(G)]=(center/scale,(test-m-test.mean(1,keepdims=True)+m.mean())/scale)
            return memo[id(G)]
        for name,blocks in K.items():
            A,B=map(sum,zip(*(centered(G) for G in blocks)))
            A.flat[::len(hist)+1]+=len(hist)*len(blocks)
            correction=B@solve(A,err[hist],assume_a='pos')
            active=good[now] & (earlier[now] if name=='delayed' else True)
            raw[name][now]=correction*active[:,None]
            # Learn nonnegative shrinkage separately for each asset and horizon.
            cal=past&ready&good&earlier
            if cal.sum()>=42:
                r=raw[name][cal]
                w=np.clip((r*err[cal]).sum(0)/((r*r).sum(0)+1e-12),0,1)
                w*=cal.sum()/(cal.sum()+60)
                weights[name][now]=w
            pred[name][now]=raw[name][now]*weights[name][now]
        ready[now]=True
    check(ready[o.year>=2023].all(),'Missing forecast')
    forecasts={k:price+v for k,v in pred.items()}
    forecasts.update(price=price,zero=np.zeros_like(Y),ungated=price+raw['full'])
    return forecasts,weights,logs

def report(f,out):
    rows=[]
    for split,g in f.groupby('split'):
        W=bootstrap_weights(g.origin.nunique())
        for (asset,h),q in g.groupby(['asset','h']):
            a=q.actual.to_numpy()
            scores={k:(q[k].to_numpy()-a)**2 for k in ['zero','price','counts','headlines','volume','events','full','ungated','delayed']}
            common=(q.active & q.lag_available).to_numpy()
            for name,v in scores.items():
                nz=abs(a)>1e-8
                record=dict(split=split,asset=asset,h=h,model=name,n=len(a),rmse=np.sqrt(v.mean()),mae=np.sqrt(v).mean(),
                    direction=100*(np.sign(q[name].to_numpy()[nz])==np.sign(a[nz])).mean() if name!='zero' else np.nan)
                for ref in ['price','zero','volume','events','delayed']:
                    u=scores[ref]
                    mask=common if ref=='delayed' else np.ones(len(a),bool)
                    record['gain_'+ref]=100*(1-np.sqrt(v[mask].sum()/u[mask].sum()))
                    if name=='full':
                        diff=100*(1-np.sqrt((W@(mask*v))/(W@(mask*u))))
                        record['lo_'+ref],record['hi_'+ref]=np.percentile(diff,[2.5,97.5])
                rows.append(record)
    m=pd.DataFrame(rows)
    m.to_csv(out/'metrics.csv',index=False)
    for split,g in m[m.model=='full'].groupby('split',sort=False):
        print(split,flush=True)
        print(g[['asset','h','gain_price','lo_price','hi_price','gain_zero','gain_volume','gain_events','gain_delayed','direction']].round(4).to_string(index=False))

def run(folder=None,expected=623575):
    folder=directory() if folder is None else Path(folder)
    root=folder.parents[1]
    base=root/'fusion_v6/v63_walk_forward'
    out=base/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out.mkdir(parents=True)
    clip=optional_clip(root)
    check(clip is not None,'Missing V5.4 CLIP cache')
    o,e,d,tr,val,test,x,y,_,_=load_windows(root/'fusion_v6/numerical_backbones_v1/numerical_windows.npz')
    news=root/'fusion_v6/news_features_v1'
    daily,_=read_news(root/'fusion_v5/event_memory_v1/daily_event_memory.parquet',
        locate(news,'crudebert_daily_metadata.parquet','*crude*meta*.parquet'),
        locate(news,'crudebert_daily_embeddings.npy','*crude*embed*.npy'))
    a=events(audit(folder,out,expected),out)
    V=encode(a,base/'e5_cache_v1',out)
    P=market_features(x)
    frames=[]
    for route,assets in [('oil',[0,1]),('gas',[2])]:
        K,good,earlier=kernels(a,V,daily[route],clip,d,out,route)
        tasks=[(j,h) for j in assets for h in H]
        Y=np.column_stack([y[:,:h,j].sum(1) for j,h in tasks])
        F,W,logs=walk(o,e,P,Y,K,good,earlier)
        pd.DataFrame(logs).to_csv(out/f'{route}_fit.csv',index=False)
        print(route,'active',sum(good&test),'of',test.sum(),flush=True)
        for split,mask in [('validation',val),('retrospective_test',test)]:
            for k,(j,h) in enumerate(tasks):
                frames.append(pd.DataFrame(dict(split=split,asset=ASSETS[j],h=h,origin=o[mask],actual=Y[mask,k],
                    active=good[mask],lag_available=earlier[mask],**{n:v[mask,k] for n,v in F.items()},
                    **{'weight_'+n:v[mask,k] for n,v in W.items()})))
        del K
    f=pd.concat(frames,ignore_index=True)
    check(len(f)==6210 and not f.duplicated(['asset','h','origin']).any() and not f.isna().any().any(),'Forecast check failed')
    f.to_csv(out/'forecasts.csv',index=False)
    report(f,out)
    (out/'README.txt').write_text("""GeoEnergy V6.3 exploratory replay. Monthly expanding fits from February 2021.
Only 21-session label ends strictly before the first origin of the month enter training.
Earlier outcomes in each replay year can train later months. Original V6 windows and evaluation dates.
Price ridge on lagged returns and volatility. Corrections use historical out-of-sample price residuals.
Daily features use previous UTC day and preceding 7 days including that day. Missing weeks use price.
Headline arm includes volume, uniform CLIP and daily CrudeBERT sentiment. Volume adds event and domain counts.
Events adds topic, physical quantity mention, institution and novelty features. Full adds frozen E5.
Delayed shifts the event content and E5 by 28 calendar days and keeps current volume and headline features.
Ungated applies full corrections without historical shrinkage. Each gated arm learns its own weights.
Physical amounts are mention indicators, not signed shocks. Rules do not establish causal relevance.
Daily log counts after exact normalized description deduplication per route. Topic counts may overlap.
Gains are percent RMSE reductions. Delayed comparison restricted to common complete windows.
Intervals are pointwise paired 42-origin circular block bootstrap, 2000 draws. No multiple testing adjustment.
GAL timestamps are proxies. Pretrained models may postdate historical news. No independent holdout claim.
""")
    (out/'analysis.py').write_bytes(Path(__file__).read_bytes())
    bundle=out.with_suffix('.zip')
    with zipfile.ZipFile(bundle,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in out.iterdir(): z.write(p,p.name)
    print('Results',bundle)
    return bundle

def main(folder=None):
    with threadpool_limits(limits=2):
        return run(folder)

if __name__=='__main__': main()
