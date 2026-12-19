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
def run(root, out, h, macro=None):
    root=Path(root); cal=CAL; assets=ASSETS
    out=out/str(h)
    out.mkdir(parents=True)
    m=pd.read_parquet(root/'fusion_v6/numerical_backbones_v1/market_prices.parquet').sort_index().loc[:'2025-12-31',assets]
    m.index=pd.DatetimeIndex(m.index).tz_localize(None).normalize()
    lp=np.log(m.where(m>0)); r=lp.diff()
    P=pd.concat([r.rolling(k).sum() for k in [5,21,60,126,252]]+[r.rolling(k).std() for k in [21,60,252]],axis=1).to_numpy()
    Y=(lp.shift(-h)-lp).to_numpy(); ends=m.index.to_series().shift(-h).to_numpy(); o=m.index
    # Preserve the original annual target eligibility, including positive intermediate prices.
    finite=r.notna().all(axis=1).astype(int); eligible=(finite.rolling(60).sum()==60)&(finite.shift(-h).rolling(h).sum()==h)
    goodprice=np.isfinite(P).all(1)&np.isfinite(Y).all(1)&eligible.to_numpy()
    common=(finite.shift(-252).rolling(252).sum()==252).to_numpy()
    test=goodprice&common&(o>=pd.Timestamp('2024-01-01'))&(o<pd.Timestamp('2025-01-01'))&(ends<=np.datetime64('2025-12-31'))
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
        groups={'counts':C,'news':C,'clip_only':C,'price_residual':P}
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
                groups['clip_only']=np.column_stack(pcs)
                groups['news']=np.column_stack([C,*pcs])
            for j in ids:
                y=Y[:,j]
                base=predict(P,full,y,now)
                residual[now,j]=y[now]-base
                gates={}
                for k,X in groups.items():
                    ok=np.isfinite(X).all(1)
                    if k!='macro': ok &= available
                    if k in ('clip_only','news') and fit.sum()<50: continue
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
                      'gated_price_residual':gate(['price_residual']),
                      'gated_clip_only':gate(['clip_only']),
                      'gated_counts':gate(['counts']),'gated_news':gate(['news'])}
                if M is not None:
                    pred['gated_counts_macro']=gate(['counts','macro'])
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
        if not split: metrics=g.copy()
    return metrics.assign(h=h),f.assign(h=h)

def experiment(root,macro=None,horizons=(252,1,5,21,63,126)):
    out=Path(root)/'fusion_v6/gated_ablation'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    metrics=[]
    results=[]
    ref=None
    for h in horizons:
        print('Running',h,'sessions',flush=True)
        g,f=run(root,out,h,macro)
        metrics.append(g)
        idx=f.loc[f.model=='price_full',['asset','origin']].sort_values(['asset','origin']).reset_index(drop=True)
        if ref is None: ref=idx
        pd.testing.assert_frame_equal(idx,ref)
        if h==252:
            old=Path(root)/'fusion_v6/annual_gated/20261219T012725934119Z.zip'
            if old.exists():
                import zipfile
                with zipfile.ZipFile(old) as z:
                    prev=pd.read_csv(z.open('forecasts.csv'),parse_dates=['origin','target_end'])
                keys=['asset','origin','target_end','model']
                def compare(x):
                    return x[x.model.isin(['price_full','gated_news'])].set_index(keys)[['actual','prediction']].sort_index()
                pd.testing.assert_frame_equal(compare(f),compare(prev),atol=1e-6,rtol=1e-5)
                print('Annual price and gated forecasts reproduced')
            else: print('Previous gated ZIP unavailable. Skipping reproduction check.')
        for asset,t in f.groupby('asset'):
            p=t.pivot(index='origin',columns='model',values='prediction')
            y=t.groupby('origin').actual.first()
            assert p.notna().all().all() and t.groupby('origin').actual.nunique().eq(1).all()
            e=p.sub(y,axis=0).abs()
            r=np.sqrt((e**2).mean())
            def gain(a,b): return 100*(1-r[a]/r[b]) if r[b]>0 else np.nan
            row=dict(asset=asset,h=h,n=len(p),price_rmse=r.price_full,news_rmse=r.gated_news,
                vs_price=gain('gated_news','price_full'),vs_price_residual=gain('gated_news','gated_price_residual'),
                vs_counts=gain('gated_news','gated_counts'),clip_only_vs_price=gain('gated_clip_only','price_full'),
                vs_ungated=gain('gated_news','ungated_news'),
                changed_pct=100*(abs(p.gated_news-p.price_full)>1e-10).mean(),
                closer_pct=100*(e.gated_news<e.price_full-1e-10).mean())
            if macro is not None:
                row.update(vs_macro=gain('gated_news_macro','gated_macro'),vs_macro_counts=gain('gated_news_macro','gated_counts_macro'))
            results.append(row)
        pd.DataFrame(results).to_csv(out/'ablation.csv',index=False)
        pd.concat(metrics).to_csv(out/'metrics.csv',index=False)
    (out/'README.txt').write_text("""Exploratory 2024 common origins eligible for annual scoring. Log returns. Monthly expanding fits use outcomes ending before cutoff. News through previous day. Each branch retrained. Gated news uses counts plus CLIP. Clip only excludes explicit counts. Price residual uses historical prices on news-eligible rows, with no news values. Price full uses all eligible completed history. vs columns are percent RMSE reduction over named comparator, positive is better. vs_macro and vs_macro_counts use gated news plus macro. changed and closer are percent of all dates versus price full. Outcomes overlap. No independent significance claims. Macro data must be indexed by first availability.""")
    if macro is not None: macro.to_csv(out/'macro_input.csv')
    return pd.DataFrame(results).sort_values(['asset','h']),Path(shutil.make_archive(str(out),'zip',out))

