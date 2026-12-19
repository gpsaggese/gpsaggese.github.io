from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.decomposition import PCA
from datetime import datetime, timezone
import shutil


from threadpoolctl import threadpool_limits
CAL=pd.date_range("2019-10-01","2025-12-31")
ASSETS=["WTI","Brent","HenryHub"]
def dates(x):
    return pd.DatetimeIndex(pd.to_datetime(x,utc=True)).tz_localize(None)

@threadpool_limits.wrap(limits=2)
def run(root, macro=None):
    root=Path(root); cal=CAL; assets=ASSETS
    out=root/'fusion_v6/annual_gated'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'); out.mkdir(parents=True)
    m=pd.read_parquet(root/'fusion_v6/numerical_backbones_v1/market_prices.parquet').sort_index().loc[:'2025-12-31',assets]
    m.index=pd.DatetimeIndex(m.index).tz_localize(None).normalize()
    lp=np.log(m.where(m>0)); r=lp.diff(); h=252
    P=pd.concat([r.rolling(k).sum() for k in [5,21,60,126,252]]+[r.rolling(k).std() for k in [21,60,252]],axis=1).to_numpy()
    Y=(lp.shift(-h)-lp).to_numpy(); ends=m.index.to_series().shift(-h).to_numpy(); o=m.index
    # Preserve the original annual target eligibility, including positive intermediate prices.
    finite=r.notna().all(axis=1).astype(int); eligible=(finite.rolling(60).sum()==60)&(finite.shift(-h).rolling(h).sum()==h)
    goodprice=np.isfinite(P).all(1)&np.isfinite(Y).all(1)&eligible.to_numpy()
    test=goodprice&(o>=pd.Timestamp('2024-01-01'))&(o<pd.Timestamp('2025-01-01'))&(ends<=np.datetime64('2025-12-31'))
    d=cal.get_indexer(o-pd.Timedelta(days=1)); safe=np.maximum(d,0)
    daily=pd.read_parquet(root/'fusion_v5/event_memory_v1/daily_event_memory.parquet')
    clip=root/'fusion_v5/fusion_v54/clip_dabf387d2de180278532.npz'
    if not clip.is_file(): raise FileNotFoundError(clip)
    M=None
    if macro is not None:
        macro=macro.sort_index(); M=macro.reindex(o,method='ffill').to_numpy(float)
    assert o.is_unique and o.is_monotonic_increasing and test.any()
    rows=[]
    def predict(X,fit,y,now):
        a=X[fit].mean(0); s=X[fit].std(0); s=np.where(s>1e-10,s,1)
        z=np.clip((X[fit]-a)/s,-6,6); zz=np.clip((X[now]-a)/s,-6,6)
        return Ridge(alpha=4*fit.sum(),fit_intercept=False).fit(z,y[fit]).predict(zz)
    for route, ids in [('oil',[0,1]),('gas',[2])]:
        t=daily[daily.route==route].sort_values('date'); assert dates(t.date).equals(cal)
        assert dates(t.available_from_utc).equals(cal+pd.Timedelta(days=1))
        valid=t.usable.to_numpy(bool)
        with np.load(clip,allow_pickle=False) as z: E=z[route][1].astype(float)
        assert E.ndim==2 and len(E)==len(cal)
        counts=np.log1p(t[['articles','unique_titles']].fillna(0).to_numpy(float))
        def pool(A,w):
            v=pd.DataFrame(np.where(valid[:,None],A,np.nan)).rolling(w,min_periods=max(1,int(w*.8))).mean().to_numpy()
            return v[safe]
        # Require complete calendar span and >=80% usable days for every window.
        windows=[7,30,90,180,365]
        C=np.column_stack([pool(counts,w) for w in windows]); Epool=[pool(E,w) for w in windows]
        available=(d>=364)&np.isfinite(C).all(1)&np.logical_and.reduce([np.isfinite(x).all(1) for x in Epool])
        # Replay all candidate origins to generate honest historical residuals.
        months=o.to_period('M')
        replay=goodprice & (available | test)
        residual=np.full_like(Y,np.nan)
        groups={'counts':C,'news':C}
        if M is not None:
            groups['macro']=M
        delta={k:np.full_like(Y,np.nan) for k in groups}
        for month in months[replay].unique():
            now=replay & (months==month)
            cutoff=o[now][0]
            full=goodprice & (ends<cutoff.to_datetime64())
            if full.sum()<100: continue
            assert ends[full].max()<cutoff.to_datetime64()
            fit=full & available
            if fit.sum()>=50:
                pcs=[PCA(4,random_state=610,svd_solver='randomized').fit(x[fit]).transform(np.nan_to_num(x)) for x in Epool]
                groups['news']=np.column_stack([C,*pcs])
            for j in ids:
                y=Y[:,j]
                base=predict(P,full,y,now)
                residual[now,j]=y[now]-base
                gates={}
                for k,X in groups.items():
                    ok=np.isfinite(X).all(1)
                    if k!='macro': ok &= available
                    train=full & ok & np.isfinite(residual[:,j])
                    if train.sum()>=50 and (now & ok).any():
                        delta[k][now & ok,j]=predict(X,train,residual[:,j],now & ok)
                if not test[now].any(): continue
                # Nonnegative, regularized weights. Each label must have matured.
                def gate(keys):
                    D=np.column_stack([delta[k][:,j] for k in keys])
                    past=full & np.isfinite(D).all(1) & np.isfinite(residual[:,j])
                    w=np.zeros(len(keys))
                    if past.sum()>=40:
                        A=D[past]
                        penalty=max(np.sum(A*A)/len(keys),1e-10)
                        w=Ridge(alpha=penalty,positive=True,fit_intercept=False).fit(A,residual[past,j]).coef_
                        w/=max(1.,w.sum())
                    gates['+'.join(keys)]=(w,int(past.sum()))
                    return base+np.nan_to_num(D[now])@w
                pred={'price_full':base,'zero':np.zeros_like(base),
                      'ungated_news':base+np.nan_to_num(delta['news'][now,j]),
                      'gated_counts':gate(['counts']),'gated_news':gate(['news'])}
                if M is not None:
                    pred['gated_macro']=gate(['macro'])
                    pred['gated_news_macro']=gate(['news','macro'])
                info=dict(asset=assets[j],origin=o[now],target_end=ends[now],actual=y[now],
                          full_train=int(full.sum()),news_available=available[now])
                for key,(w,n) in gates.items():
                    info['n_'+key]=n
                    for name,v in zip(key.split('+'),w): info['weight_'+key+'_'+name]=v
                for name,p in pred.items():
                    rows.append(pd.DataFrame(dict(**info,model=name,prediction=p)).loc[test[now]])
    f=pd.concat(rows,ignore_index=True)
    assert np.isfinite(f.prediction).all() and (f.groupby(['asset','model']).size()==test.sum()).all()
    f.to_csv(out/'forecasts.csv',index=False)
    f['sq']=(f.actual-f.prediction)**2
    f['ae']=abs(f.actual-f.prediction)
    f['quarter']=f.origin.dt.to_period('Q')
    for split in [[],['quarter']]:
        g=f.groupby(['asset',*split,'model']).agg(n=('sq','size'),rmse=('sq',lambda x:np.sqrt(x.mean())),mae=('ae','mean')).reset_index()
        g=g.merge(g.loc[g.model=='price_full',['asset',*split,'rmse']].rename(columns={'rmse':'baseline'}),on=['asset',*split])
        g['gain_pct']=100*(1-g.rmse/g.baseline)
        g.to_csv(out/('quarters.csv' if split else 'metrics.csv'),index=False)
        if not split: print(g.round(6).to_string(index=False))
    (out/'README.txt').write_text('252-session log returns. 2024 origins, overlapping outcomes through 2025. Retrospective only. Monthly expanding Ridge, prior-day CLIP + counts. Gate uses matured replay errors only, minimum 40 observations, zero otherwise. Weights nonnegative with sum <=1. Positive gain_pct means lower RMSE vs price_full. Macro supplied: '+str(M is not None))
    return Path(shutil.make_archive(str(out),'zip',out))

