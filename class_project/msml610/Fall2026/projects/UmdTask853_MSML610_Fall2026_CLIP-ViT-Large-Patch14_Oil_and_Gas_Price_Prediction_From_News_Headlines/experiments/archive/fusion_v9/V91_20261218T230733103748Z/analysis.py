"""V9.1: CPU-only exploratory replay, reusing V8 verified caches."""
from pathlib import Path
import runpy, json, zipfile, shutil
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from threadpoolctl import threadpool_limits


def run(v8_path, folder=None):
    v8=runpy.run_path(str(v8_path),run_name='v8_helpers')
    folder=Path(folder) if folder else v8['colab_folder']()
    o,e,d,tr,val,test,x,y,daily,clip,source=v8['context'](folder)
    cal=v8['CAL']; assets=v8['ASSETS']; P=v8['market'](x)
    out=folder.parents[1]/'fusion_v9'/datetime.now(timezone.utc).strftime('V91_%Y%m%dT%H%M%S%fZ')
    out.mkdir(parents=True)
    forecasts=[]; tuning=[]
    for route, js in [('oil',[0,1]),('gas',[2])]:
        t=daily[route]; valid=t.usable.to_numpy(bool)
        # 14-day history, same origins; earliest placebo is at least 28 days old.
        idx=d[:,None]-np.arange(14)
        offset=np.random.default_rng(610).integers(4,14,len(d))*7
        offset=np.minimum(offset,((idx.min(1)-cal.get_loc('2021-01-01'))//7)*7)
        # Earliest matched origins may lack 14+28 days: mark unavailable, never wrap.
        stale=idx-offset[:,None]; old=idx-28
        good=valid[idx].all(1)
        lag=(old.min(1)>=cal.get_loc('2021-01-01')) & valid[np.maximum(old,0)].all(1)
        rnd=(offset>=28)&(stale.min(1)>=0)&valid[np.maximum(stale,0)].all(1)
        common=good&lag&rnd
        with np.load(clip,allow_pickle=False) as z: raw=z[route][1].astype(float)
        raw[~valid]=0
        with zipfile.ZipFile(source) as z: info=pd.read_csv(z.open(route+'_daily.csv'),index_col=0)
        assert v8['dates'](info.index).equals(cal)
        counts=np.column_stack([np.log1p(t[['articles','unique_titles']].fillna(0)),info[['log_events','log_domains']]])
        sentiment=t[v8['SENTIMENT']].fillna(0).to_numpy(float)
        events=info.drop(columns=['log_events','log_domains']).to_numpy(float)
        def pool(a, ids):
            ids=np.maximum(ids,0); seq=a[ids]
            return np.column_stack([seq[:,0],seq[:,:3].mean(1),seq[:,:7].mean(1),seq.mean(1),seq[:,:3].mean(1)-seq[:,3:7].mean(1)])
        C=pool(counts,idx)
        # PCA frozen on initial training only, excluding missing days.
        fitdays=np.unique(idx[tr&common]); fitdays=fitdays[valid[fitdays]]
        pca=PCA(n_components=min(64,len(fitdays),raw.shape[1]),random_state=610,svd_solver='randomized').fit(raw[fitdays])
        pcs=pca.transform(raw)
        for j in js:
            for h in (1,5,21):
                r=y[:,:h,j].sum(1); variance=(y[:,:h,j]**2).sum(1)
                # Pre-2023 chronological tuning; all tuning labels end before 2023.
                tune=tr&(o>=pd.Timestamp('2022-07-01'))&common
                fit=tr&(e<o[tune].min())&common
                assert fit.sum()>50 and tune.sum()>30
                for task,target in [('return',r),('variance',variance)]:
                    def base_fit(mask, model):
                        eps=max(1e-12,variance[mask].mean()*1e-4)
                        yy=np.log(target+eps) if task=='variance' else target
                        scaler=StandardScaler().fit(P[mask]); A=np.clip(scaler.transform(P),-6,6)
                        est=Ridge(alpha=mask.sum()) if model=='ridge' else XGBRegressor(n_estimators=80,max_depth=2,learning_rate=.04,subsample=.85,colsample_bytree=.85,reg_lambda=10,n_jobs=2,random_state=610)
                        est.fit(A[mask],yy[mask]); pred=est.predict(A)
                        if task=='variance': pred+=np.log(np.exp(yy[mask]-pred[mask]).mean())
                        return pred,eps
                    def loss(pred,mask,eps):
                        if task=='variance':
                            v=np.maximum(np.exp(np.clip(pred[mask],-40,20))-eps,eps)
                            return np.mean(np.log(v)+target[mask]/v)
                        return np.mean((target[mask]-pred[mask])**2)
                    def features(dim,kind,ids):
                        a={'clip':pcs[:,:dim],'crudebert':sentiment,'events':events,'full':np.column_stack([pcs[:,:dim],sentiment,events])}[kind]
                        return pool(a,ids)
                    def correction(mask,base,eps,F,weight,alpha):
                        # Jointly fit count + semantic residual, with regime interactions.
                        yy=np.log(target+eps) if task=='variance' else target
                        N=np.column_stack([C,F]); S=StandardScaler().fit(N[mask]); N=np.clip(S.transform(N),-6,6)
                        N[:,C.shape[1]:]*=weight
                        vol=np.log(1e-7+np.mean(x[:,-21:,j]**2,axis=1))
                        med=np.median(vol[mask]); scale=max(np.std(vol[mask]),1e-8)
                        gate=1/(1+np.exp(-np.clip((vol-med)/scale,-10,10)))
                        Z=np.column_stack([N,N*gate[:,None]])
                        # Baseline residuals are in-sample; conservative shrinkage and held-out selection.
                        est=Ridge(alpha=alpha*mask.sum(),fit_intercept=False).fit(Z[mask],(yy-base)[mask])
                        return est.predict(Z)
                    candidates=[]
                    for model in ('ridge','xgb'):
                        b,eps=base_fit(fit,model)
                        candidates.append((loss(b,tune,eps),model))
                    _,model=min(candidates); b,eps=base_fit(fit,model)
                    grid=[]
                    for dim in (8,16,32,64):
                        if dim>pcs.shape[1]: continue
                        F=features(dim,'full',idx)
                        for w in (.5,1.,2.):
                            for a in (1.,4.):
                                delta=correction(fit,b,eps,F,w,a)
                                for g in (0.,.5,1.):
                                    grid.append((loss(b+g*delta,tune,eps),dim,w,a,g))
                    score,dim,w,a,g=min(grid)
                    tuning.append(dict(asset=assets[j],h=h,task=task,backbone=model,dim=dim,weight=w,alpha=a,gate=g,validation_loss=score,price_loss=loss(b,tune,eps)))
                    print(tuning[-1],flush=True)
                    names=['price','counts','clip','crudebert','events','full','delayed','past_random']
                    for month in o[o.year>=2023].to_period('M').unique():
                        now=np.flatnonzero(o.to_period('M')==month); train=(e<o[now[0]])&common
                        b,eps=base_fit(train,model)
                        for name in names:
                            pred=b.copy()
                            if name!='price':
                                ids=old if name=='delayed' else stale if name=='past_random' else idx
                                kind='full' if name in ('delayed','past_random') else name
                                F=np.empty((len(o),0)) if name=='counts' else features(dim,kind,ids)
                                delta=correction(train,b,eps,F,w,a)
                                pred[common]+=g*delta[common]
                            values=pred[now]
                            if task=='variance': values=np.maximum(np.exp(np.clip(values,-40,20))-eps,eps)
                            forecasts.extend(dict(asset=assets[j],h=h,task=task,origin=o[i],model=name,actual=target[i],prediction=p,active=bool(common[i])) for i,p in zip(now,values))
    f=pd.DataFrame(forecasts); f['split']=np.where(f.origin.dt.year==2023,'validation','retrospective_test')
    f['loss']=np.where(f.task=='return',(f.actual-f.prediction)**2,np.log(f.prediction.clip(lower=1e-30))+f.actual/f.prediction.clip(lower=1e-30))
    rows=[]
    for keys,z in f.groupby(['asset','h','task','split']):
        pivot=z.pivot(index='origin',columns='model',values='loss'); W=v8['bootstrap_weights'](len(pivot))
        for name in pivot:
            u=pivot[name].to_numpy(); b=pivot.price.to_numpy(); draws=W@(b-u)
            rows.append(dict(zip(['asset','h','task','split'],keys),model=name,loss=u.mean(),rmse=np.sqrt(u.mean()) if keys[2]=='return' else np.nan,gain_vs_price=(b-u).mean(),ci_lo=np.percentile(draws,2.5),ci_hi=np.percentile(draws,97.5)))
    f.to_csv(out/'forecasts.csv',index=False); pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False); pd.DataFrame(tuning).to_csv(out/'tuning.csv',index=False)
    shutil.copy2(__file__,out/'analysis.py'); shutil.copy2(v8_path,out/'v8_helpers.py')
    (out/'README.txt').write_text('Exploratory V9.1 replay. Frozen pre-2023 tuning; monthly refits. Gain is loss difference (MSE or QLIKE), not percent. Pointwise block bootstrap. Common coverage fallback. No new untouched test. Residuals fitted in-sample; no learned attention or prototype encoding in this version. Gate is fixed volatility-conditioned interaction plus validation-selected global shrinkage.')
    return Path(shutil.make_archive(str(out),'zip',out))
