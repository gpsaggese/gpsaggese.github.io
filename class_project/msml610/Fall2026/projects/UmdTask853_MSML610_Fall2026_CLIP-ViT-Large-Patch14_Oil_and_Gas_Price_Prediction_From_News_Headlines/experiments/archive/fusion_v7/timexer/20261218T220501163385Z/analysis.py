"""GeoEnergy V7. Compact TimeXer adaptation with article tokens.. All forecasts are retrospective. No cloud queries."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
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

import torch
from torch import nn
import copy
SEEDS=(610,42,2026)
MODES=('price','headlines','delayed','full')
K=6
REV='f169b11e22de13617baa190a028a32f3493550b6'

def cached(a,cache):
    sha=(cache/'revision.txt').read_text().strip()
    check(sha==REV,'Expected the V6.3 E5 revision')
    a['code']=-1
    chunks=[]
    start=0
    for month,g in a.groupby('month'):
        texts,idx=np.unique(('passage: '+g.title+'. '+g.raw.str.slice(0,1500)).to_numpy(str),return_inverse=True)
        tag=hashlib.sha256((sha+json.dumps(texts.tolist())).encode()).hexdigest()[:20]
        p=cache/f'{month}_{tag}.npy'
        check(p.exists(),f'Missing matching V6.3 cache {p}')
        v=np.load(p,allow_pickle=False)
        check(v.shape==(len(texts),1024) and np.isfinite(v).all(),'Invalid E5 data')
        a.loc[g.index,'code']=start+idx.reshape(-1)
        start+=len(v)
        chunks.append(v)
    check(a.code.ge(0).all(),'Incomplete indexing')
    print('Verified monthly E5 caches',len(chunks),flush=True)
    return np.vstack(chunks)

def project(x,train,k):
    p=PCA(k,svd_solver='randomized',random_state=610)
    p.fit(x[train])
    z=p.transform(x)
    return standardize(z,train).astype('float32')

def features(a,V,daily,clip,d,tr,out):
    idx=d[:,None]-np.arange(7)
    check(idx.min()>=28,'Lag outside calendar')
    train=np.unique(idx[tr].ravel())
    bank=[]
    for route in ['oil','gas']:
        t=daily[route]
        valid=t.usable.to_numpy(bool)
        with np.load(clip,allow_pickle=False) as file:
            cl=file[route][1].astype('float32')
        cl[~valid]=0
        meta=t[SENTIMENT].fillna(0).to_numpy(float)
        counts=np.log1p(t[['articles','unique_titles']].fillna(0).to_numpy(float))
        head=np.column_stack([project(cl,train,12),standardize(np.column_stack([meta,counts]),train)])
        head[~valid]=0
        q=a[a[route].fillna(False).astype(bool)].copy()
        q['priority']=q.physical.astype(int)*2+q.institution.astype(int)+q[list(TOPICS)].sum(axis=1)
        q=q.sort_values(['day','priority','text'],ascending=[True,False,True])
        q=q.drop_duplicates(['day','text']).drop_duplicates(['day','domain']).groupby('day').head(K).copy()
        q['i']=CAL.get_indexer(q.day)
        check(q.i.ge(0).all(),'Unexpected article date')
        q=q.loc[valid[q.i]].copy()
        q['slot']=q.groupby('day').cumcount()
        q[['day','domain','slot','priority']].to_csv(out/f'{route}_selection.csv',index=False)
        z=project(V[q.code.to_numpy(int)].astype('float32'),q.i.isin(train).to_numpy(),24)
        tok=np.zeros((len(CAL),K,32),dtype='float32')
        mask=np.zeros((len(CAL),K),bool)
        tok[q.i,q.slot]=np.column_stack([z,q[list(TOPICS)+['physical','institution']].to_numpy(float)])
        mask[q.i,q.slot]=True
        # Null feature slots cannot receive attention.
        bank.append((head,tok,mask,valid))
        print(route,'selected day-article pairs',len(q),flush=True)
    def pack(j):
        h,b,m,v=[np.stack([row[k][j] for row in bank],axis=1)[:,[0,0,1]] for k in range(4)]
        ok=v.all(-1)
        return h.astype('float32'),b,m & ok[:,:,None,None],ok
    H0,B,M,G=pack(idx)
    _,L,R,A=pack(idx-28)
    return H0,B,M,G,L,R,A

# Independent implementation of the TimeXer patch/global-token architecture
# (thuml/Time-Series-Library, models/TimeXer.py). Cross-attention receives
# other price series, daily headline tokens and optional article tokens.
class TimeXerNews(nn.Module):
    def __init__(self,width=24):
        super().__init__()
        w=width
        self.patch=nn.Linear(5,w)
        self.ex=nn.Linear(60,w)
        self.asset=nn.Parameter(torch.randn(3,w)*.02)
        self.pos=nn.Parameter(torch.randn(1,13,w)*.02)
        self.glb=nn.Parameter(torch.randn(1,1,w)*.02)
        self.sa=nn.MultiheadAttention(w,4,.1,batch_first=True)
        self.ca=nn.MultiheadAttention(w,4,.1,batch_first=True)
        self.n1,self.n2,self.n3=[nn.LayerNorm(w) for _ in range(3)]
        self.ff=nn.Sequential(nn.Linear(w,48),nn.GELU(),nn.Dropout(.1),nn.Linear(48,w))
        self.title=nn.Linear(20,w)
        self.article=nn.Linear(32,w)
        self.age=nn.Parameter(torch.randn(1,7,w)*.02)
        self.readout=nn.Sequential(nn.Flatten(),nn.Dropout(.1),nn.Linear(w*13,3))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)
        self.register_buffer('others',torch.tensor([[1,2],[0,2],[0,1]]))
    def forward(self,x,h,b,m,g,mode):
        n=x.size(0)
        p=x.transpose(1,2).contiguous()
        patches=self.patch(p.reshape(n*3,12,5))
        state=torch.cat([patches,self.glb.expand(3*n,-1,-1)],1)+self.pos+self.asset.repeat(n,1)[:,None]
        state=self.n1(state+self.sa(state,state,state,need_weights=False)[0])
        ex=(self.ex(p)+self.asset)[:,self.others].reshape(n*3,2,-1)
        keep=torch.ones((3*n,2),device=x.device,dtype=torch.bool)
        if mode!='price':
            ex=torch.cat([ex,self.title(h.flatten(0,1))+self.age],1)
            keep=torch.cat([keep,g.reshape(-1,1).expand(-1,7)],1)
        if mode in ('full','delayed'):
            articles=self.article(b.flatten(0,1))+self.age.unsqueeze(2)
            ex=torch.cat([ex,articles.flatten(1,2)],1)
            keep=torch.cat([keep,m.reshape(3*n,-1)],1)
        glob=state[:,-1:]
        glob=self.n2(glob+self.ca(glob,ex,ex,key_padding_mask=~keep,need_weights=False)[0])
        state=torch.cat([state[:,:-1],glob],1)
        return self.readout(self.n3(state+self.ff(state))).reshape(n,3,3)

def train(data,Y,tr,val,out,epochs,seeds):
    device='cuda' if torch.cuda.is_available() else 'cpu'
    print('Training on',device,flush=True)
    x,h,b,m,g,l,r,a=[torch.as_tensor(u,device=device) for u in data]
    scale=np.sqrt(np.mean(Y[tr]**2,axis=0))
    check((scale>0).all(),'Invalid target scale')
    y=torch.as_tensor(Y/scale,dtype=torch.float32,device=device)
    train_ids=np.flatnonzero(tr)
    val_ids=np.flatnonzero(val)
    preds={name:[] for name in MODES}
    log=[]
    for seed in seeds:
        for mode in MODES:
            torch.manual_seed(seed)
            rng=np.random.default_rng(seed)
            model=TimeXerNews().to(device)
            opt=torch.optim.AdamW(model.parameters(),lr=.0006,weight_decay=.02)
            B,M=(l,r&g[:,:,None,None]) if mode=='delayed' else (b,m)
            def forward(i):
                return model(x[i],h[i],B[i],M[i],g[i],mode)
            best=float('inf')
            for epoch in range(1,epochs+1):
                model.train()
                order=rng.permutation(train_ids)
                for start in range(0,len(order),32):
                    i=order[start:start+32]
                    opt.zero_grad(set_to_none=True)
                    loss=(forward(i)-y[i]).square().mean()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                    opt.step()
                model.eval()
                with torch.no_grad():
                    v=float((torch.cat([forward(i) for i in np.array_split(val_ids,4)])-y[val_ids]).square().mean())
                log.append(dict(model=mode,seed=seed,epoch=epoch,validation_mse=v))
                if v<best:
                    best=v
                    chosen=epoch
                    state=copy.deepcopy(model.state_dict())
                if epoch-chosen>=6: break
            model.load_state_dict(state)
            model.eval()
            with torch.no_grad():
                p=torch.cat([forward(i) for i in np.array_split(np.arange(len(Y)),20)]).cpu().numpy()*scale
            preds[mode].append(p)
            torch.save({k:t.cpu() for k,t in state.items()},out/f'{mode}_{seed}.pt')
            print(mode,seed,'best epoch',chosen,'validation',round(best,5),flush=True)
    pd.DataFrame(log).to_csv(out/'training.csv',index=False)
    np.savez_compressed(out/'seed_predictions.npz',**{k:np.stack(v) for k,v in preds.items()})
    return {k:np.mean(v,axis=0) for k,v in preds.items()}

def score(o,Y,preds,G,A,val,test,out):
    frames=[]
    rows=[]
    for split,mask in [('validation',val),('retrospective_test',test)]:
        W=bootstrap_weights(mask.sum())
        for j,asset in enumerate(ASSETS):
            for k,h in enumerate(H):
                y=Y[mask,j,k]
                p={name:z[mask,j,k] for name,z in preds.items()}
                meta=dict(split=split,asset=asset,h=h)
                frames.append(pd.DataFrame(dict(**meta,origin=o[mask],actual=y,active=G[mask,j],lag_available=A[mask,j],**p)))
                err={name:(z-y)**2 for name,z in p.items()}
                for name,z in p.items():
                    nz=np.abs(y)>1e-8
                    row=dict(**meta,model=name,n=len(y),rmse=np.sqrt(err[name].mean()),mae=abs(z-y).mean(),
                             direction=100*(np.sign(y[nz])==np.sign(z[nz])).mean() if name!='zero' else np.nan)
                    for ref in ('zero','price','headlines','delayed','ridge','v63_price'):
                        if ref not in p: continue
                        common=(G[mask,j]&A[mask,j]) if ref=='delayed' else np.ones(len(y),bool)
                        u,v=err[name]*common,err[ref]*common
                        row['gain_'+ref]=100*(1-np.sqrt(u.sum()/v.sum()))
                        if name=='full':
                            draws=100*(1-np.sqrt((W@u)/(W@v)))
                            row['lo_'+ref],row['hi_'+ref]=np.percentile(draws,[2.5,97.5])
                    rows.append(row)
    f=pd.concat(frames,ignore_index=True)
    check(len(f)==6210 and f.notna().all().all() and not f.duplicated(['origin','asset','h']).any(),'Bad forecast panel')
    f.to_csv(out/'forecasts.csv',index=False)
    scores=pd.DataFrame(rows)
    scores.to_csv(out/'metrics.csv',index=False)
    for split,t in scores[scores.model=='full'].groupby('split',sort=False):
        print(split,'| positive RMSE gain favors full')
        print(t[['asset','h','gain_price','lo_price','hi_price','gain_headlines','gain_delayed','gain_zero','gain_ridge','direction']].round(4).to_string(index=False))

def run(folder=None,epochs=30,seeds=SEEDS,expected=623575):
    from sklearn.linear_model import Ridge
    folder=directory() if folder is None else Path(folder)
    root=folder.parents[1]
    base=root/'fusion_v6/v63_walk_forward'
    out=root/'fusion_v7/timexer'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out.mkdir(parents=True)
    clip=optional_clip(root)
    check(clip is not None,'Missing V5.4 CLIP')
    o,e,d,tr,val,test,x,y,_,_=load_windows(root/'fusion_v6/numerical_backbones_v1/numerical_windows.npz')
    news=root/'fusion_v6/news_features_v1'
    daily,_=read_news(root/'fusion_v5/event_memory_v1/daily_event_memory.parquet',
        locate(news,'crudebert_daily_metadata.parquet','*crude*meta*.parquet'),
        locate(news,'crudebert_daily_embeddings.npy','*crude*embed*.npy'))
    articles=events(audit(folder,out,expected),out)
    V=cached(articles,base/'e5_cache_v1')
    H0,B,M,G,L,R,A=features(articles,V,daily,clip,d,tr,out)
    del V,articles
    X=x.astype('float32')
    X=np.clip((X-X[tr].mean((0,1)))/X[tr].std((0,1)),-8,8)
    Y=np.stack([y[:,:h].sum(1) for h in H],axis=2)
    check(np.isfinite(X).all() and (CAL[d]<o).all(),'Invalid feature alignment')
    print('Active test windows',G[test].sum(0),'Train',tr.sum(),flush=True)
    np.savez_compressed(out/'inputs.npz',x=X,head=H0,articles=B,mask=M,good=G,delayed=L,delayed_mask=R,
                        lag_good=A,origins=o.to_numpy(),train=tr,val=val,test=test,targets=Y)
    pred=train((X,H0,B,M,G,L,R,A),Y,tr,val,out,epochs,seeds)
    pred['zero']=np.zeros_like(Y)
    P=standardize(market_features(x),tr)
    pred['ridge']=Ridge(alpha=4*tr.sum(),fit_intercept=False).fit(P[tr],Y[tr].reshape(tr.sum(),9)).predict(P).reshape(Y.shape)
    old=base/'20261218T213949469107Z.zip'
    if old.exists():
        with zipfile.ZipFile(old) as z:
            v=pd.read_csv(z.open('forecasts.csv'),parse_dates=['origin'])
        ref=np.zeros_like(Y)
        for j,asset in enumerate(ASSETS):
            for k,h in enumerate(H):
                q=v[(v.asset==asset)&(v.h==h)].set_index('origin').loc[o[val|test]]
                check(np.allclose(q.actual,Y[val|test,j,k]),'V6.3 targets differ')
                ref[val|test,j,k]=q.price
        pred['v63_price']=ref
    score(o,Y,pred,G,A,val,test,out)
    (out/'README.txt').write_text(f"""GeoEnergy V7 | Compact TimeXer adaptation, PyTorch {torch.__version__}.
Frozen train through 2022. Validation 2023 for early stopping, retrospective 2024-25.
Seeds {seeds}, averaged predictions. Targets sum daily returns at 1/5/21 sessions.
A single patch self-attention and global cross-attention layer, width 24. Other asset series always provided.
Headlines adds daily CLIP PCs, CrudeBERT sentiment and counts. Full also adds article-level E5 PCs
and event flags from English titles and descriptions. Six articles per day and route maximum,
priority by topic count, physical and institution flags, at most one per domain. Prior 7 UTC days.
Missing weeks mask news tokens. Delayed shifts only the article branch 28 days.
All arms trained separately. Full vs headlines includes both E5 and structured features.
E5 {MODEL}@{REV}. Only PCA and normalizers fit on train. Metadata dates do not prove availability.
Gains are RMSE reductions (%). Delayed gains restricted to common valid windows.
Pointwise paired circular 42-origin intervals, 2000 draws. No adjustment for exploration.
Ridge is fixed and matched. Optional V6.3 price uses monthly refits and is descriptive.
Checkpoints, seed outputs and input tensors remain in the timestamped Drive folder.
Architecture reference https://github.com/thuml/Time-Series-Library/blob/4e938a176710/models/TimeXer.py
""")
    (out/'analysis.py').write_bytes(Path(__file__).read_bytes())
    bundle=out.with_suffix('.zip')
    with zipfile.ZipFile(bundle,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in out.iterdir():
            if p.suffix in ('.py','.csv','.txt'): z.write(p,p.name)
    print('RESULTS ZIP',bundle)
    return bundle

def main(folder=None):
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        return run(folder)
if __name__=='__main__': main()
