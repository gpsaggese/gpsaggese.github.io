"""Price-response labels vs. human-label sentiment: one protocol, all models.

Row = (stock, session) with news published from the previous 16:00 to 09:25 ET.
Labels: gap = open/prev_close-1 (reaction); oH = close[t+H-1]/open[t]-1 (after the reaction), H=1,3,5,10.
Each label is used raw and net of SPY. Models are refit monthly; training rows must have labels that
matured at least one full session before the test month. Score: daily cross-sectional rank IC; t-values use
Newey-West with H-1 lags because the labels overlap.
"""

import json, re, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge

D = Path.home() / "QuantLocal/news_alpha_data"
O = Path(__file__).parent
TEST = "2026-07-01"
H = (1, 3, 5, 10)


def nw_t(x, lag):
    x = np.asarray(x, float)
    n = len(x)
    e = x - x.mean()
    v = e @ e / n
    for k in range(1, lag + 1):
        v += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
    return x.mean() / np.sqrt(v / n)


def daily(df, a, b):
    d = df[["session", a, b]].dropna()
    d = d[d.groupby("session")[a].transform("size") >= 30]
    r = d.groupby("session")[[a, b]].rank()
    r["s"] = d.session
    z = r.groupby("s")[[a, b]].transform(
        lambda x: (x - x.mean()) / x.std(ddof=0)
    )
    return (z[a] * z[b]).groupby(r.s).mean().dropna()


def ic(df, a, b, lag):
    s = daily(df, a, b)
    return dict(
        ic=round(float(s.mean()), 4),
        t=round(float(nw_t(s, lag)), 2),
        days=int(len(s)),
        pos=round(float((s > 0).mean()), 3),
    )


def walk(df, X, y, purge, mask=None, firm=False):
    S = sorted(df.session.unique())
    out = np.full(len(df), np.nan)
    for m in sorted({s[:7] for s in S if s >= TEST}):
        te_s = [s for s in S if s[:7] == m]
        tr_s = [s for s in S if s < te_s[0]][:-(purge)]
        if len(tr_s) < 30:
            continue
        tr = df.session.isin(tr_s).values & df[y].notna().values
        te = df.session.isin(te_s).values
        Y = df.loc[tr, y].values
        Y = np.clip(Y, *np.quantile(Y, [0.01, 0.99]))
        if firm:
            g = pd.Series(Y).groupby(df.symbol.values[tr]).agg(["sum", "size"])
            sh = (g["sum"] + 10 * Y.mean()) / (g["size"] + 10)
            out[te] = df.symbol[te].map(sh).fillna(Y.mean()).values
        elif (
            mask is not None
        ):  # firm-disjoint: predict fold k with a model that never saw its firms
            for k in range(5):
                a = tr & (mask != k)
                b = te & (mask == k)
                Ya = np.clip(df.loc[a, y].values, *np.quantile(Y, [0.01, 0.99]))
                out[b] = Ridge(alpha=30.0).fit(X[a], Ya).predict(X[b])
        else:
            out[te] = Ridge(alpha=30.0).fit(X[tr], Y).predict(X[te])
    return out


def load():
    df = pd.read_parquet(D / "events.parquet")
    df["session"] = df.session.astype(str)
    b = pd.read_parquet(
        D / "bars.parquet", columns=["symbol", "date", "open", "close"]
    ).sort_values(["symbol", "date"])
    b["date"] = b.date.astype(str)
    g = b.groupby("symbol").close
    b["gap_raw"] = b.open / g.shift(1) - 1
    for h in H:
        b[f"o{h}_raw"] = g.shift(-(h - 1)) / b.open - 1
    L = ["gap"] + [f"o{h}" for h in H]
    spy = b[b.symbol == "SPY"].set_index("date")
    for l in L:
        b[l + "_ex"] = b[l + "_raw"] - b.date.map(spy[l + "_raw"])
    df = df.merge(
        b[
            ["symbol", "date"] + [l + k for l in L for k in ("_raw", "_ex")]
        ].rename(columns={"date": "session"}),
        on=["symbol", "session"],
        how="left",
        validate="one_to_one",
    )
    return df, L


def main():
    df, L = load()
    emb = np.load(D / "emb.npy")
    assert len(df) == len(emb)
    for n in ("headline",):
        f = np.load(O / f"finbert_{n}.npy")
        df["finbert_" + n] = f[:, 0] - f[:, 1]
    if (O / "lm.npy").exists():
        df["lm"] = np.load(O / "lm.npy")
    fold = pd.util.hash_array(df.symbol.values.astype(object)) % 5
    res = {"table": {}, "n": {}}
    for l in L:
        h = 1 if l == "gap" else int(l[1:])
        for k in ("_raw", "_ex"):
            y = l + k
            df["ridge_" + y] = walk(df, emb, y, h)
    df["ridge_unseen_gap_ex"] = walk(df, emb, "gap_ex", 1, mask=fold)
    df["firm_gap_ex"] = walk(df, None, "gap_ex", 1, firm=True)
    # FinBERT probabilities calibrated on the same price label: same supervision, human-label features only
    F = np.load(O / "finbert_headline.npy")
    F = (F - F.mean(0)) / F.std(0)
    df["finbert_cal_gap_ex"] = walk(df, F, "gap_ex", 1)
    t = df[(df.session >= TEST) & df.ridge_gap_ex.notna()].copy()
    res["n"] = dict(
        events=len(t),
        sessions=int(t.session.nunique()),
        symbols=int(t.symbol.nunique()),
        first=t.session.min(),
        last=t.session.max(),
        all_events=len(df),
    )
    base = (
        ["finbert_headline"] + (["lm"] if "lm" in t else []) + ["ret1", "ret5"]
    )
    for l in L:
        lag = 0 if l in ("gap", "o1") else int(l[1:]) - 1
        for k in ("_raw", "_ex"):
            y = l + k
            r = {
                "ridge_same_label": ic(t, "ridge_" + y, y, lag),
                "ridge_gap_label": ic(t, "ridge_gap_ex", y, lag),
            }
            r.update({c: ic(t, c, y, lag) for c in base})
            res["table"][y] = r
    g = {
        c: ic(t, c, "gap_ex", 0)
        for c in ("ridge_unseen_gap_ex", "firm_gap_ex", "finbert_cal_gap_ex")
    }
    for c in base + ["firm_gap_ex", "finbert_cal_gap_ex"]:
        a = daily(t, "ridge_gap_ex", "gap_ex")
        b = daily(t, c, "gap_ex")
        d = (a - b).dropna()
        g["diff_vs_" + c] = dict(
            mean=round(float(d.mean()), 4),
            t=round(float(nw_t(d, 0)), 2),
            pos=round(float((d > 0).mean()), 3),
        )
    res["gap_checks"] = g
    res["by_month"] = {
        m: {c: ic(x, c, "gap_ex", 0)["ic"] for c in ["ridge_gap_ex"] + base}
        for m, x in t.groupby(t.session.str[:7])
    }
    daily_ic = pd.DataFrame(
        {c: daily(t, c, "gap_ex") for c in ["ridge_gap_ex"] + base}
    )
    daily_ic.to_csv(O / "daily_ic_gap.csv")
    t[
        [
            "symbol",
            "session",
            "gap_ex",
            "o1_ex",
            "ridge_gap_ex",
            "ridge_o1_ex",
            "ridge_unseen_gap_ex",
            "firm_gap_ex",
        ]
        + base
    ].to_parquet(O / "test_predictions.parquet", index=False)
    (O / "study_results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=0)[:9000])


if __name__ == "__main__":
    main()
