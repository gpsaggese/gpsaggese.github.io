"""GeoEnergy V9 phase 1: calendar-safe rolling numerical expert.
No news inputs. Outputs honest numerical residuals for the V6-style text correction.
Default evaluates through 2025 only. Historical quote-date availability is assumed;
fundamental features reuse the prior project's release-lagged table with an extra day lag.
These are retrospective data, not independently verified real-time vintages.
"""
import argparse
import hashlib
import json
import warnings
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

ASSETS = {"WTI": "DCOILWTICO", "Brent": "DCOILBRENTEU", "HenryHub": "DHHNGSP"}
H = (1, 5, 21, 63, 126, 252)
D = (5, 21, 63, 126, 252)
SEQ = 32
SEED = 610
FUND_BASE = ["macro_DGS10_change_21", "macro_DTWEXBGS_change_21", "macro_VIXCLS_level"]
FUND = {
    "WTI": FUND_BASE + [f"oil_commercial_stocks_change_{k}w" for k in (1,4,52)]
    + ["oil_production_change_4w", "oil_refinery_utilization_change_4w", "oil_petroleum_demand_change_4w"],
    "HenryHub": FUND_BASE + [f"gas_storage_total_lower_48_change_{k}w" for k in (1,4,52)]
    + ["gas_net_change_east_region", "gas_net_change_midwest_region", "gas_net_change_south_central_region"],
}
FUND["Brent"] = FUND["WTI"].copy()


def day_index(x):
    return pd.DatetimeIndex(pd.to_datetime(x, utc=True)).tz_localize(None).normalize()


def hash_file(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(root, end):
    raw = root / "data/raw/fred"
    files = [raw / f"{s}.csv" for s in ASSETS.values()]
    if all(p.is_file() for p in files):
        series = []
        for (a,s), p in zip(ASSETS.items(), files):
            df = pd.read_csv(p)
            date = next((c for c in ("observation_date","DATE","date") if c in df), None)
            if date is None or s not in df:
                raise ValueError(f"Missing date or {s} column in {p}")
            x = pd.Series(pd.to_numeric(df[s], errors="coerce").to_numpy(), index=day_index(df[date]), name=a)
            if not x.index.is_unique:
                raise ValueError(f"Duplicate quote dates: {p}")
            series.append(x.loc[x.index<=end])
        prices = pd.concat(series, axis=1).sort_index().dropna()
        source = files
    else:
        f = root / "fusion_v6/numerical_backbones_v1/market_prices.parquet"
        if not f.is_file():
            raise FileNotFoundError(f"Neither all three FRED files in {raw} nor {f} exist.")
        prices = pd.read_parquet(f)[list(ASSETS)].copy()
        prices.index = day_index(prices.index)
        prices = prices.sort_index().loc[:end].dropna()
        source = [f]
    assert prices.index.is_unique and prices.index.is_monotonic_increasing
    assert len(prices) > 1000
    print(f"Common observed quote sessions: {len(prices):,} | {prices.index.min().date()} to {prices.index.max().date()}")
    print("Nonpositive price counts:", (prices<=0).sum().to_dict())
    # Only dated observations shared by all three series; do not interpolate.
    return prices, {str(p): hash_file(p) for p in source}


def numeric_features(P):
    L = np.log(P.where(P>0))
    R = L.diff()
    X = {}
    for a in ASSETS:
        X[f"{a}_ret_1"] = R[a]
        for w in D:
            X[f"{a}_ret_{w}"] = L[a] - L[a].shift(w)
            X[f"{a}_vol_{w}"] = R[a].rolling(w, min_periods=w).std()
            X[f"{a}_ma_gap_{w}"] = L[a] - L[a].rolling(w,min_periods=w).mean()
        X[f"{a}_ewma"] = R[a].ewm(span=21, min_periods=21,adjust=False).std()
    spread = L["Brent"] - L["WTI"]
    X["spread"] = spread
    X["spread_change_21"] = spread - spread.shift(21)
    X["spread_z_63"] = (spread-spread.rolling(63).mean()) / spread.rolling(63).std().clip(lower=1e-6)
    md = (P.index.month.to_numpy() - 1) * (2*np.pi/12)
    X["month_sin"], X["month_cos"] = np.sin(md), np.cos(md)
    X = pd.DataFrame(X,index=P.index).replace([np.inf,-np.inf], np.nan)
    sig = R.ewm(span=21,min_periods=21,adjust=False).std().clip(lower=1e-4)
    return X, L, sig


def fundamental_features(root, dates, enabled):
    """Prior V5.4 allowlist only. No full-sample normalization.
    Daily table previously used as release-lagged; take previous calendar day as extra guard.
    Never substitute FRED's revised GDP/CPI/INDPRO series for publication-time data.
    """
    p = root / "data/processed/fundamentals/daily_fundamental_features.parquet"
    protocol = p.parent / "protocol.json"
    if not enabled or not p.is_file() or not protocol.is_file():
        print("Fundamentals not available/enabled; using market-only candidates.")
        return {}, {}
    f = pd.read_parquet(p)
    if "date" in f:
        f = f.set_index("date")
    f.index = day_index(f.index)
    f = f.sort_index().loc[:dates[-1]]
    if not f.index.is_unique:
        raise ValueError("Fundamental table has duplicate dates.")
    f = f.reindex(pd.date_range(f.index.min(), dates[-1],freq="D"))
    result = {}
    for a, cols in FUND.items():
        missing = set(cols) - set(f)
        if missing:
            print(f"{a}: fundamental candidate disabled, missing {sorted(missing)}")
            continue
        v = f[cols].apply(pd.to_numeric, errors="coerce")
        past = v.shift(1).rolling(180,min_periods=28)
        surprise = ((v - past.mean()) / past.std().clip(lower=1e-6)).clip(-6,6)
        F = pd.concat([v.add_prefix("fund_"),surprise.add_prefix("surprise_")],axis=1)
        F = F.reindex(dates - pd.Timedelta(days=1))
        F.index = dates
        result[a] = F.replace([np.inf,-np.inf], np.nan)
        print(f"{a}: {len(cols)} release-lagged source features; {F.notna().all(axis=1).sum():,} complete origins.")
    return result, {str(p):hash_file(p), str(protocol):hash_file(protocol)}


class Scale:
    def fit(self, X):
        X = np.asarray(X,float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            self.mu = np.nanmean(X,axis=0)
            self.sd = np.nanstd(X,axis=0)
        self.mu = np.where(np.isfinite(self.mu),self.mu,0)
        self.sd = np.where(np.isfinite(self.sd)&(self.sd>1e-9),self.sd,1)
        return self
    def transform(self,X):
        X=np.asarray(X,float)
        Z=np.clip((X-self.mu)/self.sd,-6,6)
        return np.concatenate([np.nan_to_num(Z),~np.isfinite(X)],axis=-1).astype(np.float32)


def ridge_predict(X,y,train,test,penalties):
    sc=Scale().fit(X[train]); a=sc.transform(X[train]); b=sc.transform(X[test])
    return np.column_stack([Ridge(alpha=float(k*len(a)),fit_intercept=False)
        .fit(a,y[train]).predict(b) for k in penalties])


def train_lstm(X,z,mask,seed,epochs,device):
    """Separate compact multi-horizon LSTM per commodity.
    Every horizon has its own maturity mask. Fit scaler on rows known at this cutoff.
    Fixed training budget; no evaluation-period early stopping.
    """
    import torch
    from torch import nn
    from torch.utils.data import TensorDataset, DataLoader
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    rows=np.flatnonzero(mask.any(1) & (np.arange(len(X))>=SEQ-1))
    if len(rows)<500:
        return None
    # Scaler sees no feature row later than the last selected training origin.
    sc=Scale().fit(X[:rows[-1]+1])
    V=sc.transform(X)
    ind=rows[:,None]-np.arange(SEQ-1,-1,-1)[None,:]
    ys=np.where(mask[rows],z[rows],0).astype(np.float32)
    loader=DataLoader(TensorDataset(torch.from_numpy(V[ind]),torch.from_numpy(ys),
        torch.from_numpy(mask[rows])),batch_size=256,shuffle=True,
        generator=torch.Generator().manual_seed(seed),pin_memory=device=="cuda")
    class Net(nn.Module):
        def __init__(self,d):
            super().__init__()
            self.rnn=nn.LSTM(d,32,batch_first=True)
            self.out=nn.Sequential(nn.LayerNorm(32),nn.Dropout(.1),nn.Linear(32,len(H)))
        def forward(self,x):
            _,(hidden,_)=self.rnn(x)
            return self.out(hidden[-1])
    net=Net(V.shape[1]).to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=0.001,weight_decay=0.01)
    for _ in range(epochs):
        net.train()
        for xx,yy,mm in loader:
            xx,yy,mm=xx.to(device),yy.to(device),mm.to(device)
            opt.zero_grad(set_to_none=True)
            raw=net(xx)
            loss=(nn.functional.smooth_l1_loss(raw,yy,reduction="none")*mm.float()).sum()/mm.sum().clamp(min=1)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
    net.eval()
    # Compute only the year/quarter requested by the caller, not all future dates.
    def predict(rows):
        idx=rows[:,None]-np.arange(SEQ-1,-1,-1)[None,:]
        ans=[]
        with torch.inference_mode():
            for batch in np.array_split(idx,max(1,(len(idx)+511)//512)):
                ans.append(net(torch.from_numpy(V[batch]).to(device)).cpu().numpy())
        return np.vstack(ans)
    return predict,net,sc


def gate_weights(A,e,h):
    """Nonnegative shrunk combination, with residual mass assigned to no-change.
    A and e are genuinely OOS standardized forecasts and realized standardized returns.
    """
    if len(e)<max(100,2*h):
        return np.zeros(A.shape[1])
    k=A.shape[1]
    penalty=max(.5*np.sum(A*A)/k,1e-8)
    w=Ridge(alpha=penalty,positive=True,fit_intercept=False).fit(A,e).coef_
    return w/max(1.,w.sum())


def run_asset(asset,P,X,L,S,F,args,out):
    dates=P.index
    n=len(P); ix=np.arange(n); lp=L[asset].to_numpy(); sig=S[asset].to_numpy()
    price=P[asset].to_numpy()
    ends=np.full((n,len(H)),np.datetime64("NaT"),dtype="datetime64[ns]")
    y=np.full((n,len(H)),np.nan); future=np.full_like(y,np.nan)
    for j,h in enumerate(H):
        ends[:-h,j]=dates[h:].to_numpy()
        # A nonpositive quote invalidates a log-return path for that asset only.
        path_ok=(P[asset].gt(0).rolling(h+1,min_periods=h+1).sum().shift(-h)==h+1).to_numpy()
        good=path_ok[:-h]
        y[:-h,j]=np.where(good,lp[h:]-lp[:-h],np.nan)
        future[:-h,j]=np.where(good,price[h:],np.nan)
    scale=sig[:,None]*np.sqrt(np.asarray(H))[None,:]
    z=y/scale
    usable=np.isfinite(lp)&np.isfinite(sig)&(ix>=252)
    X=X.to_numpy(float)
    FM=None if F is None else np.column_stack([X,F.to_numpy(float)])
    macro_ok=np.zeros(n,bool) if F is None else F.notna().all(axis=1).to_numpy()
    names=["ridge_weak","ridge_mid","ridge_strong"]
    if FM is not None: names+=["fundamental_ridge"]
    if args.lstm: names+=["lstm"]
    C=np.full((n,len(H),len(names)),np.nan)
    M=np.full((n,len(H)),np.nan); W=np.zeros_like(C)
    macro_used=np.zeros((n,len(H)),bool)
    nfit=np.zeros((n,len(H)),int); ngate=np.zeros_like(nfit)
    fitdate=np.full(n,np.datetime64("NaT"),dtype="datetime64[ns]")
    nnfitdate=fitdate.copy()
    periods=dates.to_period("Q")
    active=(dates>=pd.Timestamp(args.replay_start)) & usable
    nn_state=None; nn_year=None
    for q in periods[active].unique():
        test=np.flatnonzero(active&(periods==q))
        if not len(test): continue
        cutoff=q.start_time
        cut=cutoff.to_datetime64()
        mature=(ends<cut) & np.isfinite(z) & usable[:,None]
        assert not mature.any(1)[dates>=cutoff].any()
        # LSTM is refit once each year; the small ridge and mix are updated quarterly.
        if args.lstm and nn_year!=q.year:
            nn_state=train_lstm(X,z,mature,SEED, args.epochs,args.device)
            nn_year=q.year; nn_cut=cut
            if nn_state is not None:
                import torch
                ckpt=out/"lstm_checkpoints"; ckpt.mkdir(exist_ok=True)
                torch.save({"state_dict":nn_state[1].state_dict(),
                    "mean":torch.tensor(nn_state[2].mu), "std":torch.tensor(nn_state[2].sd),
                    "asset":asset,"cutoff":str(cutoff.date()),"horizons":list(H),
                    "sequence_length":SEQ,"hidden_size":32,"seed":SEED,"epochs":args.epochs},
                    ckpt/f"{asset}_{q.year}.pt")
        if nn_state is not None:
            C[test,:,-1]=nn_state[0](test)
            nnfitdate[test]=nn_cut
        for j,h in enumerate(H):
            tr=np.flatnonzero(mature[:,j])
            if len(tr)<500:
                continue
            nfit[test,j]=len(tr)
            C[test,j,:3]=ridge_predict(X,z[:,j],tr,test,(.1,1.,4.))
            if FM is not None:
                mtr=np.flatnonzero(mature[:,j]&macro_ok)
                C[test,j,3]=C[test,j,1]    # Explicit fallback when fundamentals lack coverage.
                mt=test[macro_ok[test]]
                if len(mtr)>=250 and len(mt):
                    C[mt,j,3]=ridge_predict(FM,z[:,j],mtr,mt,(1.,))[:,0]
                    macro_used[mt,j]=True
            if args.lstm and not np.isfinite(C[test,j,-1]).all():
                C[test,j,-1]=C[test,j,1]
            hist=mature[:,j]&np.isfinite(C[:,j,:]).all(axis=1)
            # All historic candidates were generated in earlier quarters.
            assert (dates[hist]<cutoff).all()
            assert (ends[hist,j]<cut).all()
            w=gate_weights(C[hist,j,:],z[hist,j],h)
            W[test,j,:]=w
            ngate[test,j]=hist.sum()
            M[test,j]=C[test,j,:]@w
        fitdate[test]=cut
        if q.quarter==4 or q==periods[active].unique()[-1]:
            print(f"{asset} through {q}: {np.isfinite(M).sum():,} horizon predictions",flush=True)
    rows=[]
    for j,h in enumerate(H):
        keep=np.flatnonzero(active & np.isfinite(M[:,j]) & (dates>=pd.Timestamp("2021-01-01")))
        base=M[keep,j]*scale[keep,j]
        fr=pd.DataFrame({"asset":asset,"origin":dates[keep],"h":h,
            "target_end":ends[keep,j],"origin_price":price[keep],"actual_price":future[keep,j],
            "actual":y[keep,j],"sigma":sig[keep],"target_scale":scale[keep,j],
            "numerical":base,"numerical_z":M[keep,j],
            "numerical_price":price[keep]*np.exp(base),"residual":y[keep,j]-base,
            "residual_z":z[keep,j]-M[keep,j],"ridge_matured":nfit[keep,j],
            "mix_matured":ngate[keep,j],"ridge_fit_cutoff":fitdate[keep],
            "lstm_fit_cutoff":nnfitdate[keep],"fundamentals_used":macro_used[keep,j],
            "weight_no_change":1-W[keep,j,:].sum(1),"zero":0.})
        for k,name in enumerate(names):
            fr[name]=C[keep,j,k]*scale[keep,j]
            fr["weight_"+name]=W[keep,j,k]
        fr["backbone_disagreement"]=np.std(np.column_stack([np.zeros(len(keep)),C[keep,j,:]]),axis=1)*scale[keep,j]
        rows.append(fr)
    data=pd.concat(rows,ignore_index=True)
    assert len(data)>0 and not data.duplicated(["asset","origin","h"]).any()
    assert (data.ridge_fit_cutoff<=data.origin).all()
    assert np.isfinite(data.numerical).all()
    assert (data.weight_no_change>=-1e-8).all()
    assert np.allclose(data.residual[data.actual.notna()],(data.actual-data.numerical)[data.actual.notna()])
    data.to_csv(out/f"{asset}_oos.csv.gz",index=False,compression="gzip")
    return data


def save_metrics(f,out):
    # Do not use 2024-25 forecasts to re-tune. Compare the same rows for each asset/horizon.
    rows=[]
    for (asset,h),g in f.groupby(["asset","h"]):
        for label,start,end in [("train_replay","2021-01-01","2022-12-31"),
                                ("validation","2023-01-01","2023-12-31"),
                                ("exploratory_test","2024-01-01","2025-12-31")]:
            t=g.loc[g.origin.between(start,end)&(g.target_end<=pd.Timestamp(end))&g.actual.notna()]
            for model in ["zero","ridge_weak","ridge_mid","ridge_strong","fundamental_ridge","lstm","numerical"]:
                if not len(t) or model not in t or not t[model].notna().all(): continue
                y=t.actual.to_numpy(); v=t[model].to_numpy()
                price=t.origin_price.to_numpy()*np.exp(v); actual=t.actual_price.to_numpy()
                rmse=np.sqrt(np.mean((v-y)**2)); zero=np.sqrt(np.mean(y*y))
                rows.append(dict(asset=asset,h=h,period=label,model=model,n=len(t),
                    rmse_return=rmse,mae_return=np.mean(abs(v-y)),
                    gain_vs_zero_pct=100*(1-rmse/zero) if zero>0 else np.nan,
                    rmse_price=np.sqrt(np.mean((price-actual)**2)),mae_price=np.mean(abs(price-actual)),
                    mape=100*np.mean(abs(price-actual)/actual),
                    smape=200*np.mean(abs(price-actual)/(abs(actual)+abs(price))),
                    direction_accuracy_pct=100*np.mean(np.sign(v)==np.sign(y))))
    metrics=pd.DataFrame(rows)
    metrics.to_csv(out/"metrics.csv",index=False)
    if not len(metrics): raise ValueError("No scored observations.")
    print("\nValidation / exploratory test (numerical ensemble, return RMSE and price MAPE):")
    print(metrics.loc[metrics.model.eq("numerical")&metrics.period.ne("train_replay"),
        ["asset","h","period","n","rmse_return","gain_vs_zero_pct","mape"]].round(5).to_string(index=False))
    return metrics


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",default="/content/drive/MyDrive/GeoEnergy")
    ap.add_argument("--lstm",action="store_true",help="Train compact LSTM on annual expanding folds; default Ridge only.")
    ap.add_argument("--epochs",type=int,default=12)
    ap.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    ap.add_argument("--replay-start",default="2016-01-01")
    ap.add_argument("--end",default="2025-12-31")
    ap.add_argument("--no-fundamentals",action="store_true")
    args=ap.parse_args()
    if pd.Timestamp(args.end)>pd.Timestamp("2025-12-31"):
        raise ValueError("2026 reserved; this phase deliberately stops at 2025-12-31.")
    if args.lstm:
        import torch
        if args.device=="cuda" and not torch.cuda.is_available():
            raise RuntimeError("GPU unavailable; select a GPU runtime or run without --lstm.")
        if args.device=="cpu": torch.set_num_threads(2)
        print("LSTM device:",args.device,torch.cuda.get_device_name(0) if args.device=="cuda" else "CPU")
    root=Path(args.root)
    out=root/"fusion_v9_event"/"phase1_numerical"/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True,exist_ok=False)
    P,hashes=load(root,pd.Timestamp(args.end))
    X,L,S=numeric_features(P)
    F,fh=fundamental_features(root,P.index,not args.no_fundamentals)
    manifest={"config":vars(args),"source_sha256":{**hashes,**fh},"horizons":H,"seed":SEED,
        "training":"Ridge quarterly + optional LSTM annual; labels end strictly before each refit; OOS mixture uses only matured prior predictions",
        "price_availability":"Retrospective common quote dates; daily physical publication latency/vintages not independently verified",
        "fundamentals":"Previously release-lagged table, exactly prior UTC calendar date; vintage claims require independent audit",
        "status":"running","feature_names":list(X.columns)}
    (out/"protocol.json").write_text(json.dumps(manifest,indent=2))
    files=[]
    with threadpool_limits(limits=2):
        for a in ASSETS:
            print("\nTraining",a,flush=True)
            files.append(run_asset(a,P,X,L,S,F.get(a),args,out))
    # All origins including not-yet-matured horizons retained. News training must require finite residual and target_end<cutoff.
    f=pd.concat(files,ignore_index=True)
    f.to_csv(out/"numerical_oos_residuals.csv.gz",index=False,compression="gzip")
    save_metrics(f,out)
    manifest["status"]="complete"; manifest["rows"]=len(f)
    (out/"protocol.json").write_text(json.dumps(manifest,indent=2))
    if F:
        p=root/"data/processed/fundamentals/protocol.json"
        (out/"fundamental_source_protocol.json").write_bytes(p.read_bytes())
        print("Saved existing fundamentals protocol for release/vintage audit.")
    print("\nV9 PHASE 1 COMPLETE:",out,flush=True)

if __name__=="__main__":
    main()
