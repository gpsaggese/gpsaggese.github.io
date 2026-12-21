
"""Step 23 model definitions. Feed complete feature rows in WTI observation order."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

PRICE=['r_lag0','momentum_5','volatility_20','weekday_gap']
MARKET=PRICE+['stocks_4w','production_4w','products_4w','dollar_4w']
COUNT=MARKET+['log_articles_per_day']
RULES=COUNT+['tighter','easier']
WORDS=RULES+['surprise','no_history','word_novelty']
FIELDS=WORDS+['inventory_gap','clip_novelty']
MODELS=['zero','price','market','count','rules','words','clip','state_words','fixed_clip','adaptive_clip']

def samples(panel,h,year):
    """Eligibility comes after shifting on the full WTI quote calendar."""
    assert h in (1,5,21) and panel.index.is_monotonic_increasing and panel.index.is_unique
    lp=np.log(panel.price.where(panel.price.gt(0)))
    end=panel.index.to_series().shift(-h)
    y=lp.shift(-h)-lp
    use=panel.eligible.eq(True) & y.notna()
    tr=use & end.lt(pd.Timestamp(year,1,1))
    te=use & (panel.index.year==year)
    return end,y,tr,te

def designs(frame,params,learn=False):
    assert np.isfinite(frame[FIELDS].to_numpy(float)).all()
    def rank(name):
        a=frame[name].to_numpy(float)
        if learn:
            params[name+'_ref']=np.sort(a).tolist()
        v=np.array(params[name+'_ref'])
        return (np.searchsorted(v,a,'left')+np.searchsorted(v,a,'right'))/(2*len(v))
    def unique(name,x,z):
        d=np.column_stack([np.ones(len(x)),x])
        if learn:
            params[name]=np.linalg.lstsq(d,z,rcond=None)[0].tolist()
        diff=z-d@np.array(params[name])
        if learn:
            params[name+'_drop']=bool(diff.std()<1e-10)
        return np.zeros_like(diff) if params[name+'_drop'] else diff
    vol=rank('volatility_20')
    gap=rank('inventory_gap')
    state=(vol+gap)/2
    net=(frame.tighter-frame.easier).to_numpy(float)
    lex=frame.word_novelty.to_numpy(float)
    if learn:
        params['center']=[float(a.mean()) for a in (state,net,lex)]
        params['cutoff']=float(np.quantile(state,.75))
    s0,b0,l0=params['center']
    sc=state-s0
    x={k:frame[names].to_numpy(float) for k,names in
       zip(['price','market','count','rules','words'],[PRICE,MARKET,COUNT,RULES,WORDS])}
    z=frame.clip_novelty.to_numpy(float)
    w=x['words']
    x['clip']=np.column_stack([w,unique('ols_legacy',w,z)])
    ctl=x['state_words']=np.column_stack([w,sc,sc*(net-b0),sc*(lex-l0)])
    u=unique('ols_main',ctl,z)
    fixed=x['fixed_clip']=np.column_stack([ctl,u])
    x['adaptive_clip']=np.column_stack([fixed,unique('ols_interaction',fixed,u*sc)])
    return x,state

def fit(frame,y):
    assert len(frame)==len(y) and frame.index.equals(y.index) and len(y)>250
    assert np.isfinite(y).all()
    p={'n_train':len(y),'last_origin':str(frame.index.max().date()),'ridge':{}}
    x,_=designs(frame,p,True)
    for model,a in x.items():
        scaler=StandardScaler()
        xx=scaler.fit_transform(a)
        coef=Ridge(alpha=float(len(y)),fit_intercept=False).fit(xx,y.to_numpy()).coef_
        p['ridge'][model]=dict(center=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),coef=coef.tolist())
    return p

def predict(frame,p):
    x,state=designs(frame,p,False)
    out=pd.DataFrame(index=frame.index)
    out['zero']=0.0
    for k,a in x.items():
        r=p['ridge'][k]
        out[k]=((a-r['center'])/r['scale'])@np.array(r['coef'])
    out['state']=state
    out['high']=state>=p['cutoff']
    return out

def paired(t,h,baselines=('state_words','fixed_clip','zero','price','market','rules','clip')):
    """Jointly resample ordered forecasts with all columns paired on each date."""
    assert t.origin.is_monotonic_increasing and t.origin.is_unique and t.h.eq(h).all()
    n=len(t)
    B,L=2000,max(10,2*h)
    assert n>=L
    starts=np.random.default_rng(853+h).integers(0,n,size=(B,(n+L-1)//L))
    ids=((starts[:,:,None]+np.arange(L))%n).reshape(B,-1)[:,:n]
    loss=(t[MODELS].to_numpy()-t.actual.to_numpy()[:,None])**2
    assert np.isfinite(loss).all()
    rms=np.sqrt(loss.mean(0))
    # One column at a time keeps peak memory low on Colab CPU.
    boot=np.column_stack([np.sqrt(a[ids].mean(1)) for a in loss.T])
    i=MODELS.index('adaptive_clip')
    rows=[]
    for base in baselines:
        j=MODELS.index(base)
        assert rms[j]>0 and (boot[:,j]>0).all()
        lo,hi=np.quantile(100*(1-boot[:,i]/boot[:,j]),[.025,.975])
        rows.append(dict(h=h,n=n,baseline=base,model='adaptive_clip',baseline_rmse=rms[j],
                         model_rmse=rms[i],gain_pct=100*(1-rms[i]/rms[j]),lo95=lo,hi95=hi,block=L))
    return pd.DataFrame(rows)
