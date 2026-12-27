from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.decomposition import PCA
from datetime import datetime, timezone
import shutil


def run(root, original, macro=None):
    root=Path(root); cal=original['CAL']; assets=list(original['ASSETS'])
    out=root/'fusion_v6/annual_adaptive'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'); out.mkdir(parents=True)
    m=pd.read_parquet(root/'fusion_v6/numerical_backbones_v1/market_prices.parquet').sort_index().loc[:'2025-12-31',assets]
    m.index=pd.DatetimeIndex(m.index).tz_localize(None).normalize()
    lp=np.log(m.where(m>0)); r=lp.diff(); h=252
    P=pd.concat([r.rolling(k).sum() for k in [5,21,60,126,252]]+[r.rolling(k).std() for k in [21,60,252]],axis=1).to_numpy()
    Y=(lp.shift(-h)-lp).to_numpy(); ends=m.index.to_series().shift(-h).to_numpy(); o=m.index
    # Preserve the original annual target eligibility, including positive intermediate prices.
    finite=r.notna().all(axis=1).astype(int); eligible=(finite.rolling(60).sum()==60)&(finite.shift(-h).rolling(h).sum()==h)
    goodprice=np.isfinite(P).all(1)&np.isfinite(Y).all(1)&eligible.to_numpy()
    test=goodprice&(o>=pd.Timestamp('2024-01-01'))&(ends<=np.datetime64('2025-12-31'))
    d=cal.get_indexer(o-pd.Timedelta(days=1)); safe=np.maximum(d,0)
    daily=pd.read_parquet(root/'fusion_v5/event_memory_v1/daily_event_memory.parquet')
    clip=original['optional_clip'](root); assert clip is not None
    M=None
    if macro is not None:
        macro=macro.sort_index(); M=macro.reindex(o,method='ffill').to_numpy(float)
    rows=[]
    def predict(X,fit,y,now):
        a=X[fit].mean(0); s=X[fit].std(0); s=np.where(s>1e-10,s,1)
        z=np.clip((X[fit]-a)/s,-6,6); zz=np.clip((X[now]-a)/s,-6,6)
        return Ridge(alpha=4*fit.sum(),fit_intercept=False).fit(z,y[fit]).predict(zz)
    for route, ids in [('oil',[0,1]),('gas',[2])]:
        t=daily[daily.route==route].sort_values('date'); assert original['dates'](t.date).equals(cal)
        valid=t.usable.to_numpy(bool)
        with np.load(clip,allow_pickle=False) as z: E=z[route][1].astype(float)
        assert len(E)==len(cal)
        counts=np.log1p(t[['articles','unique_titles']].fillna(0).to_numpy(float))
        def pool(A,w):
            v=pd.DataFrame(np.where(valid[:,None],A,np.nan)).rolling(w,min_periods=max(1,int(w*.8))).mean().to_numpy()
            return v[safe]
        # Require complete calendar span and >=80% usable days for every window.
        windows=[7,30,90,180,365]
        C=np.column_stack([pool(counts,w) for w in windows]); Epool=[pool(E,w) for w in windows]
        available=(d>=364)&np.isfinite(C).all(1)&np.logical_and.reduce([np.isfinite(x).all(1) for x in Epool])
        for month in o[test].to_period('M').unique():
            now=test&(o.to_period('M')==month); cutoff=o[now][0]
            full=goodprice&(ends<cutoff.to_datetime64()); fit=full&available
            for j in ids:
                y=Y[:,j]; base=predict(P,full,y,now); preds={'zero':np.zeros(now.sum()),'price_full':base}
                if fit.sum()>=50:
                    # Shared matched rows; PCA fitted only on historical training origins.
                    S=np.column_stack([PCA(n_components=4,random_state=610,svd_solver='randomized').fit(x[fit]).transform(np.nan_to_num(x)) for x in Epool])
                    C0=np.nan_to_num(C); matched=predict(P,fit,y,now)
                    preds['price_matched']=np.where(available[now],matched,base)
                    for name,X in [('counts',np.column_stack([P,C0])),('clip_multiscale',np.column_stack([P,C0,S]))]:
                        preds[name]=np.where(available[now],predict(X,fit,y,now),base)
                    if M is not None:
                        mf=fit&np.isfinite(M).all(1); ma=available&np.isfinite(M).all(1)
                        if mf.sum()>=50:
                            for name,X in [('macro_matched_price',P),('macro_counts',np.column_stack([P,C0,np.nan_to_num(M)])),('macro_clip',np.column_stack([P,C0,S,np.nan_to_num(M)])),('macro_matched_counts',np.column_stack([P,C0])),('macro_matched_clip',np.column_stack([P,C0,S]))]:
                                preds[name]=np.where(ma[now],predict(X,mf,y,now),base)
                else:
                    for name in ['price_matched','counts','clip_multiscale']: preds[name]=base.copy()
                for name,p in preds.items():
                    rows.append(pd.DataFrame(dict(asset=assets[j],origin=o[now],target_end=ends[now],model=name,actual=y[now],prediction=p,news_available=available[now],matched_train=fit.sum(),full_train=full.sum())))
    f=pd.concat(rows,ignore_index=True); f.to_csv(out/'forecasts.csv',index=False)
    f['sq']=(f.actual-f.prediction)**2; f['ae']=abs(f.actual-f.prediction)
    g=f.groupby(['asset','model']).agg(n=('sq','size'),rmse=('sq',lambda x:np.sqrt(x.mean())),mae=('ae','mean')).reset_index()
    base=g[g.model=='price_full'].set_index('asset').rmse; g['gain_vs_price_full']=100*(1-g.rmse/g.asset.map(base)); g.to_csv(out/'metrics.csv',index=False)
    print(g.to_string(index=False)); print('Matched training range:',f.matched_train.min(),f.matched_train.max())
    (out/'README.txt').write_text('Exploratory annual replay; 2024-25 target endpoints, expanding monthly fits, fixed Ridge, train-only PCA. 80% usable news days per window; fallback full price. Macro inputs optional, revised data not point-in-time. Overlapping annual targets; no independent validation or significance claim. No 5/10 year changes.')
    return Path(shutil.make_archive(str(out),'zip',out))
