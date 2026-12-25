"""GeoEnergy 5.4 | Fixed retrospective fusion experiment, CPU, no downloads.
Run in Colab with GeoEnergy on Drive. Encoders remain frozen. Every text
decision uses UTC day d or earlier and is first available at d+1.
This is a historical analysis with revised inputs, not a live trading test.
"""
from pathlib import Path
import hashlib, json, gc, time
import numpy as np
import pandas as pd
from scipy.linalg import solve
from threadpoolctl import threadpool_limits
from tqdm.auto import tqdm

ROOT=Path('/content/drive/MyDrive/GeoEnergy')
V5=ROOT/'fusion_v5'
CACHE=V5/'embeddings_v1'
ARCHIVE=ROOT/'data/processed/gdelt'
MEM=V5/'event_memory_v1'
WORK=V5/'fusion_v54'
CAL=pd.date_range('2019-10-01','2025-12-31')
NAMES=('WTI','Brent','Henry Hub')
ENC={'e5':'e5_large_v1','clip':'direct_clip_v1'}
ROUTES=('oil','gas')
FOLDS={'dev22':('2022-01-01','2023-01-01'),'dev23':('2023-01-01','2024-01-01'),
       'replay24_25':('2024-01-01','2026-01-01')}
H=(1,5,21)
VARIANTS=('zero','price','numeric','counts','clip','e5','uniform','additive','delay90','fusion')
PARTS=('price','fundamental_delta','coverage_delta','clip_main','e5_main','clip_interaction','e5_interaction')
def read(p):
    return json.loads(p.read_text())
def checksum(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hashlib.sha256(f.read()).hexdigest()

def matrix(lookup,key):
    width=1024 if key=='e5_large_v1' else 768
    result=np.empty((len(lookup),width),np.float32)
    col=key+'_shard_offset'
    mf0=read(ARCHIVE/key/'manifest.json')
    mf1=read(CACHE/key/'manifest.json')
    assert mf1['source_cache_digest']==mf0['input_digest']
    assert all(mf0[k]==mf1[k] for k in ['model','revision','dimension','max_length'])
    seen=0
    for (subset,start),g in tqdm(lookup.groupby(['subset',col],sort=True),desc='Checking '+key):
        folder=ARCHIVE if subset=='history' else CACHE
        path=folder/key/f'shard_{int(start):07d}.npz'
        pos=g[key+'_row'].to_numpy(int)
        with np.load(path,allow_pickle=False) as z:
            vec=z['vectors']
            assert vec.shape==(len(g),width) and np.isfinite(vec).all()
            assert np.array_equal(np.sort(pos),np.arange(len(g)))
            assert np.array_equal(z['ids'][pos],g.headline_id.to_numpy('S64'))
            assert np.allclose(np.linalg.norm(vec,axis=1),1,rtol=0,atol=1e-4)
            result[g.index.to_numpy()]=vec[pos]
        seen+=len(g)
    assert seen==len(lookup)
    return result
def price_features(prices, asset):
    p = prices[asset].dropna().sort_index()
    logp = np.log(p.where(p > 0))
    ret = logp.diff()
    # Magnitude normalization only. Labels are never clipped for scoring.
    vol = np.sqrt(ret.pow(2).ewm(halflife=21, min_periods=15).mean()).clip(0.006, 0.16)
    f = pd.DataFrame(index=p.index)
    for k in [0, 1, 2, 3, 4]:
        f[f"return lag {k}"] = (ret / vol).shift(k)
    for k in (5, 21, 63):
        f[f"trend {k}"] = logp.diff(k) / (vol * np.sqrt(k))
        f[f"displacement {k}"] = (logp - logp.rolling(k, min_periods=k // 2).mean()) / (
            vol * np.sqrt(k)
        )
    f["vol regime"] = np.log(vol / vol.rolling(120, min_periods=30).mean())
    f["vol change"] = ret.rolling(5, min_periods=3).std() / vol - 1
    f["up spike"] = (ret / vol - 1.5).clip(lower=0)
    f["down spike"] = (ret / vol + 1.5).clip(upper=0)
    f["price spike"] = (f["displacement 21"] - 1.5).clip(lower=0)
    f["price dip"] = (f["displacement 21"] + 1.5).clip(upper=0)
    f["season sin"] = np.sin(2 * np.pi * p.index.dayofyear / 365.25)
    f["season cos"] = np.cos(2 * np.pi * p.index.dayofyear / 365.25)
    f["Friday"] = (p.index.weekday == 4) * 1.0
    # Align only the last strictly earlier peer market observations.
    for peer in NAMES:
        q = prices[peer].dropna()
        lq = np.log(q.where(q > 0))
        peer_r = lq.diff()
        v = np.sqrt(peer_r.pow(2).ewm(halflife=21).mean()).clip(0.006, 0.16)
        f[peer + " lagged move"] = (
            (peer_r / v).reindex(p.index - pd.Timedelta(days=1), method="ffill").values
        )
    spread = np.log(
        prices["Brent"].where(prices.Brent > 0) / prices.WTI.where(prices.WTI > 0)
    ).dropna()
    gap = spread - spread.rolling(63).mean()
    f["lagged basis"] = (
        (gap / spread.rolling(63).std().clip(lower=0.005))
        .reindex(p.index - pd.Timedelta(days=1), method="ffill")
        .values
    )
    return f.clip(-5, 5).fillna(0), logp, vol

def pool(v,g,label,day):
    # Unique daily titles receive one vote each in the uniform ablation.
    # For the primary model boost novelty and route affinity via within-day ranks.
    # No headline is excluded for receiving a low score.
    cols=[label+'_novelty_7d',label+'_affinity_28d']
    rank=g.groupby('day_id')[cols].rank(pct=True,method='average').fillna(.5)
    weights=np.exp(rank.sum(axis=1).to_numpy()-1.)
    ii=g.hid.to_numpy(np.int64)
    di=g.day_id.to_numpy()
    assert (np.diff(di)>=0).all() and ii.min()>=0 and ii.max()<len(v)
    ptr=np.searchsorted(di,np.arange(len(day)+1))
    np.testing.assert_array_equal(np.diff(ptr)[day.usable],day.unique_titles[day.usable].to_numpy())
    result=np.zeros((2,len(day),v.shape[1]),np.float32)
    for t in np.flatnonzero(day.usable.to_numpy() & (np.diff(ptr)>0)):
        a,b=ptr[t:t+2]
        x=v[ii[a:b]]
        result[0,t]=np.average(x,axis=0,weights=weights[a:b])
        result[1,t]=x.mean(0)
    assert np.isfinite(result).all()
    return result

def load_days():
    daily=pd.read_parquet(MEM/'daily_event_memory.parquet')
    days={}
    for route in ROUTES:
        d=daily.loc[daily.route==route].set_index('date').sort_index()
        assert d.index.equals(CAL) and (d.available_from_utc==CAL+pd.Timedelta(days=1)).all()
        assert d.raw_gap.sum()==17 and d.boundary.sum()==2
        assert d.history_7d_ok.sum()==2251 and d.history_28d_ok.sum()==2209
        assert d.articles.isna().equals(~d.usable)
        days[route]=d
    return days

def banks(days,fp):
    events=pd.read_parquet(MEM/'event_scores.parquet')
    ids=pd.read_parquet(MEM/'title_ids.parquet').sort_values('hid')
    lookup=pd.read_parquet(CACHE/'headline_lookup.parquet').reset_index(drop=True)
    np.testing.assert_array_equal(ids.hid,np.arange(len(lookup)))
    np.testing.assert_array_equal(ids.headline_id,lookup.headline_id)
    assert len(lookup)==565911 and lookup.headline_id.is_unique
    assert not events.duplicated(['route','day_id','hid']).any()
    bank={}
    for label,key in ENC.items():
        dest=WORK/(label+'_'+fp[:20]+'.npz')
        if not dest.exists():
            v=matrix(lookup,key)
            arrays={}
            for route in ROUTES:
                g=events.loc[events.route==route]
                arrays[route]=pool(v,g,label,days[route])
            del v
            gc.collect()
            tmp=dest.with_suffix('.pending')
            with tmp.open('wb') as f: np.savez(f,**arrays)
            tmp.replace(dest)
            del arrays
        else: print('Resuming daily vectors',label)
        with np.load(dest,allow_pickle=False) as z:
            for route in ROUTES:
                x=z[route]
                assert x.shape==(2,len(CAL),1024 if label=='e5' else 768) and np.isfinite(x).all()
                bank[label,route]=x
    return bank

def diff_windows(x,d):
    # Two time scales. For each, subtract a disjoint 28-day reference.
    # Observed zero-title days count as zero volume, without inventing a vector.
    have=(d.usable & d.unique_titles.gt(0)).to_numpy()
    c=np.vstack([np.zeros((1,x.shape[1])),np.cumsum(x*have[:,None],axis=0,dtype='float64')])
    n=np.r_[0,have.cumsum()]
    miss=np.r_[0,(~d.usable).to_numpy().cumsum()]
    end=np.arange(len(d))+1
    result=[]
    for span in (1,7):
        mid=np.maximum(end-span,0)
        start=np.maximum(mid-28,0)
        good=(end>=span+28)&(miss[end]==miss[start])&(n[end]>n[mid])&(n[mid]>n[start])
        now=(c[end]-c[mid])/np.maximum(1,n[end]-n[mid])[:,None]
        old=(c[mid]-c[start])/np.maximum(1,n[mid]-n[start])[:,None]
        change=now-old
        length=np.linalg.norm(change,axis=1)
        change*=np.where(good,1/np.maximum(length,1e-8),0)[:,None]
        result.append(change.astype('float32'))
    return np.concatenate(result,axis=1)/np.float32(np.sqrt(2))

def gather(x,i):
    assert (i<len(x)).all()
    z=x[np.maximum(i,0)].copy()
    z[i<0]=0
    return z

def kernels(bank,route,d,i):
    # Fixed nonlinear feature map. The Gram matrices may be precomputed because
    # no fit, normalization across dates or label access occurs here.
    out={}
    for label in ENC:
        for j in [0,1]:
            feat=diff_windows(bank[label,route][j],d)
            x=gather(feat,i)
            k=(x@x.T).astype('float64')
            if j==0:
                out[label]=k
                later=gather(feat,i-90)
                later[~np.any(x!=0,axis=1)]=0
                out[label+'_delay']= (later@later.T).astype('float64')
            else: out[label+'_uniform']=k
    return out

def market_files():
    prices={}
    for name,series in zip(NAMES,['DCOILWTICO','DCOILBRENTEU','DHHNGSP']):
        p=pd.read_csv(ROOT/'data/raw/fred'/(series+'.csv'),parse_dates=['observation_date'])
        p=pd.to_numeric(p.set_index('observation_date')[series],errors='coerce').sort_index()
        assert p.index.is_unique
        prices[name]=p.loc['1997-01-01':'2025-12-31']
    f=pd.read_parquet(ROOT/'data/processed/fundamentals/daily_fundamental_features.parquet')
    if 'date' in f: f=f.set_index('date')
    f.index=pd.to_datetime(f.index,utc=True).tz_localize(None).normalize()
    f=f.sort_index().reindex(CAL)
    return pd.DataFrame(prices),f

def context(f,d,route):
    # Use existing release-lagged fundamentals, observed strictly before origin.
    # Omit slow, revision-prone monthly/quarterly macro series.
    stock='oil_commercial_stocks' if route=='oil' else 'gas_storage_total_lower_48'
    cols=['macro_DGS10_change_21','macro_DTWEXBGS_change_21','macro_VIXCLS_level']
    cols+=[stock+'_change_'+str(k)+'w' for k in (1,4,52)]
    cols+= (['oil_production_change_4w','oil_refinery_utilization_change_4w','oil_petroleum_demand_change_4w']
              if route=='oil' else ['gas_net_change_east_region','gas_net_change_midwest_region','gas_net_change_south_central_region'])
    def surprise(frame):
        r=frame.shift(1).rolling(180,min_periods=28)
        return ((frame-r.mean())/r.std().clip(lower=1e-5)).clip(-4,4).fillna(0).to_numpy()
    assert f[cols].notna().sum().min()>1500
    fund=surprise(f[cols])
    counts=np.log1p(d[['articles','unique_titles']])
    news=np.column_stack([surprise(counts.rolling(k,min_periods=k).mean()) for k in [1,7,21]])
    assert (news[~d.usable]==0).all()
    return fund,news

def linear(x,r,train,test,penalty):
    if train.sum()<90: return np.zeros(test.sum())
    mu=x[train].mean(0)
    sd=x[train].std(0).clip(.1)
    z=(x-mu)/sd
    a=z[train]
    return z[test]@solve(a.T@a+penalty*np.eye(a.shape[1]),a.T@r[train].clip(-4,4),assume_a='pos')

def references(price,fund,coverage,dates,targets,z,valid,usable):
    # Annual out-of-fold predictions through 2023. Freeze the 2024 fit for both replay years.
    P=np.full(len(z),np.nan)
    F=P.copy()
    C=P.copy()
    for year in range(2019,2025):
        cut=pd.Timestamp(year,1,1)
        pred=(dates>=max(CAL[0]+pd.Timedelta(days=1),cut))&(dates<pd.Timestamp(year+1 if year<2024 else 2026,1,1))
        tr=valid&(dates>='1999-01-01')&(targets<cut)
        assert (dates[tr]<cut).all() and tr.sum()>1000
        P[pred]=linear(price,z,tr,pred,.8*tr.sum())
        known=tr & np.isfinite(P)
        F[pred]=linear(fund,z-P,known,pred,5000+1.5*known.sum())
        ok=known & usable & np.isfinite(F)
        C[pred]=linear(coverage,z-P-F,ok,pred,5000+1.5*ok.sum())*usable[pred]
    return P,F,C

def fit(k,state,tr,te,residual,h):
    # A product kernel learns signed text effects that vary with numerical state.
    # Constant regularization per horizon. No selection using replay scores.
    def block(x): return x[np.ix_(tr,tr)]
    gram=block(k)
    if state is not None: gram*=.5*(1+block(state))
    lam=40*np.sqrt(h)
    gram.flat[::len(gram)+1]+=lam
    coeff=solve(gram,residual[tr].clip(-4,4),assume_a='pos',check_finite=True)
    cross=k[np.ix_(te,tr)]
    if state is not None: cross*=.5*(1+state[np.ix_(te,tr)])
    return cross@coeff,coeff

def forecast_asset(name,prices,f,days,bank):
    route='gas' if name=='Henry Hub' else 'oil'
    d=days[route]
    pf,lp,vol=price_features(prices,name)
    dates=lp.index
    i=CAL.get_indexer(dates-pd.Timedelta(days=1))
    idx=np.flatnonzero(i>=0)
    assert (CAL[i[idx]]<dates[idx]).all()
    fund,counts=context(f,d,route)
    fund,counts=gather(fund,i),gather(counts,i)
    usable=gather(d.usable.to_numpy(),i)
    k=kernels(bank,route,d,i[idx])
    active=(np.diag(k['e5'])+np.diag(k['clip']))>0
    # Interactions are driven by recent returns, trend, volatility, inventories and VIX.
    state=np.column_stack([pf[['return lag 0','trend 5','trend 21','vol regime']].to_numpy(),fund[:,[2,3,4]]])[idx]
    state=np.tanh(state)
    state=state@state.T/state.shape[1]
    full=(k['e5']+k['clip'])/2
    alternatives={'clip':(k['clip'],state),'e5':(k['e5'],state),
        'uniform':((k['e5_uniform']+k['clip_uniform'])/2,state),
        'additive':(full,None),'delay90':((k['e5_delay']+k['clip_delay'])/2,state),'fusion':(full,state)}
    frames=[]
    for h in H:
        target=pd.DatetimeIndex(dates.to_series().shift(-h))
        y=(lp.shift(-h)-lp).to_numpy()
        scale=vol.to_numpy()*np.sqrt(h)
        z=y/scale
        valid=np.isfinite(z)&target.notna()
        p,fd,cd=references(pf.to_numpy(),fund,counts,dates,target,z,valid,usable)
        residual=(z-p-fd-cd)[idx]
        for fold,(cut,end) in FOLDS.items():
            tr=np.flatnonzero((valid & (target<cut))[idx]&active)
            te=np.flatnonzero((valid & (dates>=cut) & (target<end))[idx])
            u=idx[te]
            assert len(tr)>250 and len(te)>130 and target[idx[tr]].max()<dates[u].min()
            S=scale[u]
            out=pd.DataFrame(dict(date=dates[u],target_date=target[u],asset=name,h=h,fold=fold,
                fit_cut=cut,last_training_target=target[idx[tr]].max(),n_train=len(tr),actual=y[u],
                text_active=active[te],feed_usable=usable[u],zero=0.,price=p[u]*S,
                fundamental_delta=fd[u]*S,coverage_delta=cd[u]*S))
            out['numeric']=out.price+out.fundamental_delta
            out['counts']=out.numeric+out.coverage_delta
            for model,(gram,interact) in alternatives.items():
                delta,coef=fit(gram,interact,tr,te,residual,h)
                out[model]=out.counts+S*delta
                if model=='fusion':
                    for label in ENC:
                        cross=k[label][np.ix_(te,tr)]*.25
                        out[label+'_main']=S*(cross@coef)
                        out[label+'_interaction']=S*((cross*state[np.ix_(te,tr)])@coef)
            assert np.isfinite(out[list(VARIANTS)]).all().all()
            np.testing.assert_allclose(out[list(PARTS)].sum(axis=1),out.fusion,atol=1e-10)
            off=~out.text_active
            np.testing.assert_allclose(out.loc[off,'fusion'],out.loc[off,'counts'],atol=1e-10)
            np.testing.assert_allclose(out.loc[~out.feed_usable,'fusion'],out.loc[~out.feed_usable,'numeric'],atol=1e-10)
            frames.append(out)
    return pd.concat(frames,ignore_index=True)

def old_model(pred):
    # Only attach exact pairs. Historical price revisions can change targets.
    path=ROOT/'results/baselines/final_test_predictions.csv'
    if not path.exists():
        print('Prior model file absent. Running all within-V5 comparisons.')
        return pred
    old=pd.read_csv(path)
    if not {'date','target_date','commodity','horizon','role','actual','prediction'}<=set(old):
        print('Skipped prior model: different schema.')
        return pred
    old=old.loc[old.role.eq('Best validation model')].rename(columns={
        'horizon':'h','commodity':'asset','actual':'old_actual','prediction':'previous_locked'}).copy()
    for c in ('date','target_date'):
        old[c]=pd.to_datetime(old[c],utc=True).dt.tz_localize(None)
    keys=['asset','date','target_date','h']
    if old.duplicated(keys).any():
        print('Skipped prior model: duplicate keys.')
        return pred
    x=pred.merge(old[keys+['old_actual','previous_locked']],on=keys,how='left',validate='1:1')
    take=x.fold.eq('replay24_25')
    matched=np.isclose(x.actual,x.old_actual,atol=1e-9,rtol=0)&np.isfinite(x.previous_locked)
    if not matched[take].all():
        print('Prior model comparison omitted: unmatched origins, targets or returns.',int((take&~matched).sum()))
        return pred
    print('Verified previous model on',int(take.sum()),'identical origin/target pairs.')
    return x.drop(columns='old_actual')

def compare(pred):
    metrics=[]; paired=[]
    rng=np.random.default_rng(540)
    for (fold,name,h),g in pred.groupby(['fold','asset','h']):
        g=g.sort_values('date')
        models=list(VARIANTS)
        if fold=='replay24_25' and 'previous_locked' in g: models.append('previous_locked')
        assert g.date.is_unique
        err=g[models].to_numpy()-g.actual.to_numpy()[:,None]
        sq=err**2
        rmse=np.sqrt(sq.mean(axis=0))
        mae=np.abs(err).mean(axis=0)
        assert np.all(np.isfinite(rmse)) and (rmse>0).all()
        for j,mod in enumerate(models):
            metrics.append(dict(fold=fold,asset=name,h=h,model=mod,n=len(g),rmse=rmse[j],
                mae=mae[j],gain_vs_zero_pct=100*(1-rmse[j]/rmse[0]),text_days=int(g.text_active.sum())))
        if fold!='replay24_25': continue
        # Identical circular blocks for all models within each asset/horizon.
        # These are pointwise exploratory intervals, conditional on the fitted models.
        b=42
        n=len(g)
        starts=rng.integers(n,size=(4000,(n+b-1)//b,1))
        index=((starts+np.arange(b))%n).reshape(len(starts),-1)[:,:n]
        def boot(j): return np.sqrt(sq[:,j][index].mean(1))
        q=models.index('fusion')
        base=boot(q)
        for j,mod in enumerate(models):
            if j==q: continue
            low,high=np.percentile(100*(1-base/boot(j)),[2.5,97.5])
            item=dict(asset=name,h=h,reference=mod,gain_pct=100*(1-rmse[q]/rmse[j]),
                low=low,high=high,n=n,block=b,repetitions=len(starts))
            for year in [2024,2025]:
                idx=(g.date.dt.year==year).to_numpy()
                item['origin_'+str(year)]=100*(1-np.sqrt(sq[idx,q].mean()/sq[idx,j].mean()))
            paired.append(item)
    return pd.DataFrame(metrics),pd.DataFrame(paired)

def report(pred,dest):
    pred=old_model(pred)
    metrics,paired=compare(pred)
    pred.to_parquet(dest/'forecasts_and_attributions.parquet',index=False)
    metrics.to_csv(dest/'metrics.csv',index=False)
    paired.to_csv(dest/'paired_gains.csv',index=False)
    print('\n2024-25 retrospective replay | Fusion RMSE reduction (%) vs each reference')
    cols=['zero','price','numeric','counts','clip','e5','uniform','additive','delay90','previous_locked']
    print(paired.pivot(index=['asset','h'],columns='reference',values='gain_pct').reindex(
        columns=[r for r in cols if r in paired.reference.values]).round(3).to_string())
    print('\nText vs matched price + fundamentals + counts | 95% paired block intervals')
    print(paired.loc[paired.reference=='counts',['asset','h','gain_pct','low','high','n','origin_2024','origin_2025']].round(3).to_string(index=False))
    print('\nWTI 21-step example in basis points of log return (first active replay date)')
    row=pred.loc[(pred.asset=='WTI')&(pred.h==21)&(pred.fold=='replay24_25')&pred.text_active].iloc[0]
    print(str(row.date.date()),'to',str(row.target_date.date()))
    print((10000*row[list(PARTS)+['fusion','actual']].astype(float)).round(3).to_string())
    print('V5.4 COMPLETE',dest)

def main():
    start=time.monotonic()
    if not MEM.exists():
        from google.colab import drive
        drive.mount('/content/drive')
    assert (MEM/'daily_event_memory.parquet').is_file(), 'Mount the Drive account with GeoEnergy/fusion_v5/event_memory_v1.'
    WORK.mkdir(parents=True,exist_ok=True)
    days=load_days()
    px,f=market_files()
    files=[MEM/t for t in ['event_scores.parquet','daily_event_memory.parquet','title_ids.parquet','protocol.json']]
    files+=[CACHE/'headline_lookup.parquet',CACHE/'encoding_summary.json']
    hashes={str(t.relative_to(ROOT)):checksum(t) for t in files}
    fp=hashlib.sha256(('rank_pool_v1'+json.dumps(hashes,sort_keys=True)).encode()).hexdigest()
    for t in [ROOT/'data/raw/fred'/(s+'.csv') for s in ['DCOILWTICO','DCOILBRENTEU','DHHNGSP']]+[
        ROOT/'data/processed/fundamentals/daily_fundamental_features.parquet',ROOT/'results/baselines/final_test_predictions.csv']:
        if t.exists(): hashes[str(t.relative_to(ROOT))]=checksum(t)
    run=WORK/pd.Timestamp.now(tz='UTC').strftime('%Y%m%dT%H%M%S%fZ')
    run.mkdir()
    protocol=dict(version='5.4',folds=FOLDS,assets=NAMES,horizons=H,models=VARIANTS,inputs=hashes,
        main_contrast='fusion vs counts for each asset/horizon',
        qualification='2024 and 2025 already inspected. Exploratory comparisons, revised inputs, no multiplicity adjustment.',
        timing='Origin spot assumed observed. Use preceding UTC day for news and lagged fundamentals. Require training target strictly before fit cutoff.',
        windows='1 and 7 calendar days compared to preceding disjoint 28 days. Missing windows provide zero text contribution.',
        model='Price ridge + fundamental ridge + count ridge, annual cross-fit. Kernel ridge on residual, equal CLIP and E5 kernels times (1+state inner product)/2.',
        title_weights='exp(within-day novelty percentile + affinity percentile - 1). Unavailable percentiles set to 0.5. Unique titles by route and day.',
        regularization='40*sqrt(h) for all text kernels. Training residuals bounded at +/-4 scale units. Scored labels unmodified.',
        attribution='Sum of signed fitted terms in log return units. Interactions are joint model terms, not causal effects.',
        uncertainty='4000 circular block resamples, length 42 consecutive origins, paired by asset and horizon, 95% pointwise percentile intervals.')
    (run/'protocol.json').write_text(json.dumps(protocol,indent=2))
    if '__file__' in globals() and Path(__file__).is_file():
        (run/'GeoEnergy_V5_4_Fusion.py').write_bytes(Path(__file__).read_bytes())
    print('CPU | loading verified CLIP and E5 representations | output',run,flush=True)
    with threadpool_limits(limits=2):
        bank=banks(days,fp)
        frames=[]
        for name in NAMES:
            frame=forecast_asset(name,px,f,days,bank)
            frame.to_parquet(run/(name.replace(' ','_')+'.parquet'),index=False)
            frames.append(frame)
            print('Completed',name,'| 1, 5, 21 steps | all three periods',flush=True)
        report(pd.concat(frames,ignore_index=True),run)
    print('Elapsed minutes',round((time.monotonic()-start)/60,2))

if __name__=='__main__':
    main()
