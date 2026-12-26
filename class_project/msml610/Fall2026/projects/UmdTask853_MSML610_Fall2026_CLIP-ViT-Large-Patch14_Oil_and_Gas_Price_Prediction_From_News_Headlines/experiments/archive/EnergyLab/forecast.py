"""Forecast next observed spot log returns. Dates in outputs are target dates."""
from pathlib import Path
import os
for name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[name]="1"
import argparse, hashlib, json
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
GRID=(1,10,100,1000,10000,100000)
EVENTS={
 "disruption":r"\b(?:sanctions?|strikes?|disruption\w*|outages?|shut\w*|war|conflict|blockade|hurricane\w*|explosion|curb\w*|cuts?)\b",
 "recovery":r"\b(?:reopen\w*|resum\w*|restor\w*|ceasefire|restart\w*|peace|truce)\b",
 "fundamentals":r"\b(?:gdp|economic|growth|recession|demand|manufacturing|inflation|china|pmi)\b",
 "balance":r"\b(?:inventor\w*|storage|stockpiles?|draws?|builds?|production|output|exports?|imports?|opec|supply|eia)\b"}
PRICE=['lag1','lag2','lag3','lag4','lag5','momentum','volatility']

def assemble(folder, asset, series, flag, news, vec):
    d=pd.read_csv(folder/(series+'.csv'),index_col=0,parse_dates=True)[series].dropna().sort_index()
    assert d.index.is_unique
    # Keep nonpositive rows until AFTER differencing, so returns never bridge them.
    r=np.log(d.where(d>0)).diff()
    x=pd.DataFrame({f'lag{i}':r.shift(i) for i in range(1,6)})
    x['momentum']=r.shift().rolling(5).sum()
    x['volatility']=r.shift().rolling(20).std()
    x['y']=r
    x['previous_date']=d.index.to_series().shift()
    m=news[news[flag]].copy()
    pos=d.index.searchsorted(m.published_date,side='right')
    ok=pos<len(d)
    m=m.loc[ok].copy()
    m['date']=d.index[pos[ok]]
    assert (m.published_date<m.date).all()
    by=m.groupby('date')
    x['count']=by.size().reindex(x.index,fill_value=0)
    x['example']=by.headline_text.first()
    x['last_news']=by.published_date.max()
    for name,pat in EVENTS.items():
        hit=m.headline_text.str.contains(pat,case=False,na=False)
        x[name]=hit.groupby(m.date).sum().reindex(x.index,fill_value=0)
    x=x.loc[news.published_date.min():news.published_date.max()].copy()
    e=np.log1p(x[list(EVENTS)+['count']])
    slow=e.shift(1).ewm(halflife=10,adjust=False).mean().fillna(0)
    shock=e-slow
    scale=x.volatility.rolling(60,min_periods=20).median()
    stress=(x.volatility/scale.replace(0,np.nan)).clip(0,4).fillna(1)
    context=pd.concat([e,slow,shock.mul(stress,axis=0)],axis=1)
    pooled=pd.DataFrame(vec[m.index]).groupby(m.date.to_numpy()).mean()
    x=x.dropna(subset=PRICE+['y'])
    x.index.name='target_date'
    return x,pooled.reindex(x.index,fill_value=0).to_numpy(),context.loc[x.index].to_numpy(),m

def features(x,z,c,tr,pr):
    price=x[PRICE].to_numpy()
    active=x['count'].to_numpy()>0
    pca=PCA(20,svd_solver='randomized',random_state=42).fit(z[tr[active[tr]]])
    pc=pca.transform(z)
    pc[~active]=0
    count=np.log1p(x[['count']].to_numpy())
    shuffled=pc.copy()
    # Only permute active training rows. Preserve timing/absence and held-out inputs.
    nz=tr[active[tr]]
    shuffled[nz]=pc[np.random.default_rng(610).permutation(nz)]
    blocks={'price':price,'count_model':np.c_[price,count],'clip':np.c_[price,pc],
            'shuffled':np.c_[price,shuffled],'events':np.c_[price,c],
            'clip_events':np.c_[price,pc,c]}
    if pr is not None:
        blocks['prompts']=np.c_[price,z@pr.T]
    return blocks

def fit_predict(a,y,tr,te,alpha):
    scaler=StandardScaler().fit(a[tr])
    reg=Ridge(alpha=alpha).fit(scaler.transform(a[tr]),y[tr])
    return reg.predict(scaler.transform(a[te]))

def score(pred,y,base,mean,draws):
    err=(pred-y)**2
    ref=(base-y)**2
    gain=np.sqrt(ref[draws].mean(1))-np.sqrt(err[draws].mean(1))
    lo,hi=np.quantile(gain,[.025,.975])
    return dict(rmse=np.sqrt(err.mean()),mae=np.abs(pred-y).mean(),
        r2_oos=1-err.sum()/((mean-y)**2).sum(),
        direction=(np.sign(pred)==np.sign(y)).mean() if np.any(pred) else np.nan,
        gain=np.sqrt(ref.mean())-np.sqrt(err.mean()),low=lo,high=hi)

def run(asset,x,z,c,m,pr,out):
    y=x.y.to_numpy()
    ids=np.arange(len(x))
    def span(start,end):
        return ids[(x.index.year>=start)&(x.index.year<end)]
    train=span(2010,2019)[:-5]
    val=span(2019,2022)[:-5]
    test=span(2022,2024)
    folds=[]
    for year in (2015,2016,2017,2018):
        tr=train[x.index.year[train]<year][:-5]
        va=train[x.index.year[train]==year]
        for name,a in features(x,z,c,tr,pr).items():
            for alpha in GRID:
                p=fit_predict(a,y,tr,va,alpha)
                folds.append([year,name,alpha,np.mean((p-y[va])**2)])
    cv=pd.DataFrame(folds,columns=['year','model','alpha','mse'])
    cv.to_csv(out/f'{asset}_folds.csv',index=False)
    choices=cv.groupby(['model','alpha']).mse.mean().unstack().idxmin(axis=1)
    scores=[]
    x[['previous_date','last_news','count','y']].to_csv(out/f'{asset}_alignment.csv')
    for split,tr,te in [('validation',train,val),('test',np.r_[train,val],test)]:
        assert tr.max()+5<te.min()
        preds={'zero':np.zeros(len(te)),'mean':np.full(len(te),y[tr].mean())}
        for name,a in features(x,z,c,tr,pr).items():
            preds[name]=fit_predict(a,y,tr,te,choices[name])
        frame=x.iloc[te][['previous_date','last_news','count','y']].copy()
        rng=np.random.default_rng(610)
        starts=rng.integers(0,len(te),size=(3000,(len(te)+9)//10))
        draws=((starts[:,:,None]+np.arange(10))%len(te)).reshape(3000,-1)[:,:len(te)]
        for name,p in preds.items():
            frame[name]=p
            scores.append(dict(asset=asset,split=split,model=name,alpha=choices.get(name,np.nan),
                n=len(te),train_n=len(tr),news_days=int((frame['count']>0).sum()),
                **score(p,y[te],preds['price'],preds['mean'],draws)))
        frame.to_csv(out/f'{asset}_{split}.csv')
        if split=='test':
            delta=frame.clip_events-frame.price
            top=delta[frame['count']>0].abs().nlargest(10).index
            details=frame.loc[top].assign(forecast_difference=delta.loc[top])
            details.join(m.set_index('date')[['headline_id','headline_text','published_date']]).to_csv(
                out/f'{asset}_largest_revisions.csv')
            fig,ax=plt.subplots(2,1,figsize=(11,7),sharex=True,layout='constrained')
            for name,p in preds.items():
                loss=np.cumsum((y[te]-p)**2)
                ax[0].plot(frame.index,loss,label=name)
                if name!='price':
                    ax[1].plot(frame.index,np.cumsum((y[te]-preds['price'])**2)-loss,label=name)
            ax[0].set_title(asset+'  |  Next-observation log return • cumulative squared error')
            ax[0].legend(ncol=4,fontsize=8)
            ax[1].axhline(0,color='black',lw=.7)
            ax[1].set_title('Squared error saved vs price Ridge • above zero favors the challenger')
            fig.savefig(out/f'{asset}.png',dpi=145)
            plt.close(fig)
    return scores

def main(folder,out,cache='clip.npz'):
    out.mkdir(parents=True,exist_ok=True)
    news=pd.read_csv(folder/'news_manifest.csv',parse_dates=['published_date'])
    z=np.load(folder/cache,allow_pickle=False)
    ids=pd.Index(z['ids'])
    assert ids.is_unique and news.headline_id.is_unique and set(ids)==set(news.headline_id)
    vec=z['vectors'][ids.get_indexer(news.headline_id)]
    assert np.isfinite(vec).all() and np.allclose(np.linalg.norm(vec,axis=1),1,atol=.001)
    scores=[]
    for asset,series,flag in [('WTI','DCOILWTICO','oil_candidate'),('HenryHub','DHHNGSP','gas_candidate')]:
        assert news[flag].dtype==bool
        data=assemble(folder,asset,series,flag,news,vec)
        scores.extend(run(asset,*data,z[asset] if asset in z.files else None,out))
    summary=pd.DataFrame(scores)
    summary.to_csv(out/'scores.csv',index=False)
    files=['news_manifest.csv','DCOILWTICO.csv','DHHNGSP.csv',cache]
    hashes={f:hashlib.sha256((folder/f).read_bytes()).hexdigest() for f in files}
    (out/'inputs.json').write_text(json.dumps(hashes,indent=2))
    print(summary.query("split=='test'").round(7).to_string(index=False))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--inputs',type=Path,default=ROOT/'inputs')
    ap.add_argument('--out',type=Path,default=ROOT/'rerun')
    ap.add_argument('--cache',default='clip.npz')
    args=ap.parse_args()
    main(args.inputs,args.out,args.cache)
