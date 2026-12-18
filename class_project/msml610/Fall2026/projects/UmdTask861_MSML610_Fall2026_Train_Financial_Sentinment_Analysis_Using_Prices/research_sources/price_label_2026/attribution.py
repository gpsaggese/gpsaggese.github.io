"""Move attribution with an explicit 'unexplained' class.

Universe: stock-days with price >= $5 and 20-day dollar volume >= $20M. Large move: |close-to-close return - SPY|
>= 3 trailing 20-day standard deviations; calm day: < 1. Candidate news: previous 16:00 to 09:25 ET.
Attributor: logistic model on the news embedding, P(large move | text), refit monthly on earlier sessions.
Threshold: the 90th percentile of training calm-day scores, so about 10% of calm days are flagged by design.
A move is 'explained' only if its news is flagged; no news or a low score means 'unexplained'.
"""

import json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

D = Path.home() / "QuantLocal/news_alpha_data"
O = Path(__file__).parent
TEST = "2026-07-01"


def panel():
    b = pd.read_parquet(D / "bars.parquet").sort_values(["symbol", "date"])
    b["date"] = b.date.astype(str)
    g = b.groupby("symbol")
    b["prev_close"] = g.close.shift(1)
    b["r"] = b.close / b.prev_close - 1
    b["dv"] = b.close * b.volume
    g = b.groupby("symbol")
    b["vol20"] = g.r.transform(
        lambda x: x.shift(1).rolling(20, min_periods=15).std()
    )
    b["adv20"] = g.dv.transform(lambda x: x.shift(1).rolling(20).mean())
    b["abn"] = b.r - b.date.map(b[b.symbol == "SPY"].set_index("date").r)
    u = b[
        (b.date >= "2026-05-01")
        & (b.prev_close >= 5)
        & (b.adv20 >= 20e6)
        & b.vol20.notna()
        & (b.symbol != "SPY")
    ].copy()
    u["z"] = u.abn / u.vol20
    e = pd.read_parquet(
        D / "events.parquet", columns=["symbol", "session", "text", "n_items"]
    )
    e["row"] = np.arange(len(e))
    e["session"] = e.session.astype(str)
    return u.merge(
        e.rename(columns={"session": "date"}), on=["symbol", "date"], how="left"
    )[["symbol", "date", "abn", "z", "r", "text", "n_items", "row"]]


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / 2 / n) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n)
    return [round(c - h, 3), round(c + h, 3)]


def main():
    u = panel()
    E = np.load(D / "emb.npy")
    ev = u[u.row.notna()].copy()
    ev["row"] = ev.row.astype(int)
    ev["score"] = np.nan
    ev["thr"] = np.nan
    S = sorted(u.date.unique())
    for m in sorted({s[:7] for s in S if s >= TEST}):
        first = min(s for s in S if s[:7] == m)
        tr = ev[ev.date < [s for s in S if s < first][-1]]
        tr = tr[(tr.z.abs() >= 3) | (tr.z.abs() < 1)]
        te = ev.date.str[:7] == m
        c = LogisticRegression(
            C=0.1, max_iter=500, class_weight="balanced"
        ).fit(E[tr.row], tr.z.abs() >= 3)
        # threshold from out-of-fold training scores: in-sample calm scores are biased low
        days = np.array(sorted(tr.date.unique()))
        h = days[len(days) * 2 // 3]
        a, b = tr[tr.date < h], tr[(tr.date >= h) & (tr.z.abs() < 1)]
        c0 = LogisticRegression(
            C=0.1, max_iter=500, class_weight="balanced"
        ).fit(E[a.row], a.z.abs() >= 3)
        ev.loc[te, "thr"] = np.quantile(c0.predict_proba(E[b.row])[:, 1], 0.9)
        ev.loc[te, "score"] = c.predict_proba(E[ev.row[te]])[:, 1]
    u = u.merge(
        ev[["symbol", "date", "score", "thr"]],
        on=["symbol", "date"],
        how="left",
    )
    u["news"] = u.row.notna()
    u["flag"] = u.score >= u.thr
    t = u[u.date >= TEST]
    big = t[t.z.abs() >= 3]
    calm = t[t.z.abs() < 1]
    bn, cn = big[big.news], calm[calm.news]
    allbig, allcalm = u[u.z.abs() >= 3], u[u.z.abs() < 1]
    sc = pd.concat([bn, cn])
    r = dict(
        full_sample=dict(
            stock_days=len(u),
            big=len(allbig),
            big_with_news=round(allbig.news.mean(), 3),
            calm_with_news=round(allcalm.news.mean(), 3),
        ),
        test=dict(
            first=t.date.min(),
            last=t.date.max(),
            stock_days=len(t),
            big=len(big),
            calm=len(calm),
            big_with_news=round(big.news.mean(), 3),
            calm_with_news=round(calm.news.mean(), 3),
            explained=round(big.flag.mean(), 3),
            explained_ci=wilson(big.flag.sum(), len(big)),
            unexplained=round(1 - big.flag.mean(), 3),
            calm_flagged=round(calm.flag.mean(), 3),
            big_news_flagged=round(bn.flag.mean(), 3),
            calm_news_flagged=round(cn.flag.mean(), 3),
            auc_big_vs_calm_given_news=round(
                roc_auc_score(sc.z.abs() >= 3, sc.score), 3
            ),
        ),
        by_month={
            m: dict(
                big=len(x),
                news=round(x.news.mean(), 3),
                explained=round(x.flag.mean(), 3),
            )
            for m, x in big.groupby(big.date.str[:7])
        },
        by_threshold={
            str(k): dict(
                big=int((t.z.abs() >= k).sum()),
                news=round(t[t.z.abs() >= k].news.mean(), 3),
                explained=round(t[t.z.abs() >= k].flag.mean(), 3),
            )
            for k in (2, 3, 4, 5)
        },
    )
    (O / "attribution_results.json").write_text(json.dumps(r, indent=1))
    u.drop(columns="text").to_parquet(
        O / "attribution_panel.parquet", index=False
    )
    print(json.dumps(r, indent=1))
    # blind human-review sheet: 30 real large moves with news, plus 10 decoys (same firm's news from another calm day)
    g = np.random.default_rng(610)
    real = pd.concat(
        [
            bn[bn.flag].sample(15, random_state=1),
            bn[~bn.flag].sample(15, random_state=2),
        ]
    ).assign(kind="real")
    rest = bn.drop(real.index)
    dec = []
    for i in g.permutation(len(rest)):
        x = rest.iloc[i]
        alt = cn[
            (cn.symbol == x.symbol)
            & (
                abs(pd.to_datetime(cn.date) - pd.Timestamp(x.date)).dt.days
                >= 10
            )
        ]
        if len(alt):
            y = alt.sample(1, random_state=int(i)).iloc[0]
            z = x.copy()
            z["text"], z["score"], z["flag"], z["kind"] = (
                y.text,
                y.score,
                y.flag,
                "decoy",
            )
            dec.append(z)
        if len(dec) == 10:
            break
    q = (
        pd.concat([real, pd.DataFrame(dec)])
        .sample(frac=1, random_state=610)
        .reset_index(drop=True)
    )
    q.insert(0, "id", q.index + 1)
    q[["id", "symbol", "date", "r", "abn", "z", "text"]].to_json(
        O / "review_items.json", orient="records", indent=1
    )
    q[["id", "symbol", "date", "kind", "score", "flag"]].to_csv(
        O / "review_key.csv", index=False
    )
    print(q.kind.value_counts().to_dict())


main()
