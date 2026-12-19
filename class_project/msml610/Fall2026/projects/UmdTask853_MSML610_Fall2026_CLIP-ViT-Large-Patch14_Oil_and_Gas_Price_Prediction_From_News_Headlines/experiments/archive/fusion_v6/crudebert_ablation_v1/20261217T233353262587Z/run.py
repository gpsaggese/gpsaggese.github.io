"""Run this file in the existing GeoEnergy Colab with Drive mounted.

Fixed comparison on the V6 forecast origins. No downloads or GPU required.
Primary contrast: price + news counts + CrudeBERT vs price + news counts.
The 2024-25 evaluation is retrospective. All inputs are read-only.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import time
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

ROOT = Path("/content/drive/MyDrive/GeoEnergy")
CAL = pd.date_range("2019-10-01", "2025-12-31")
ASSETS = ("WTI", "Brent", "HenryHub")
H = (1, 5, 21)
GRID = (0.25, 1.0, 4.0, 16.0)
SEED, DRAWS, BLOCK = 610, 2000, 42
SENTIMENT = ["sentiment_mean", "sentiment_std", "sentiment_p10", "sentiment_p90",
             "sentiment_absolute_mean", "neutral_mean"]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def dates(x):
    return pd.DatetimeIndex(pd.to_datetime(x, utc=True)).tz_localize(None)


def file_digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def locate(folder, name, pattern):
    path = folder / name
    if path.is_file():
        return path
    found = sorted(folder.glob(pattern))
    if len(found) == 1:
        return found[0]
    raise FileNotFoundError(f"Expected {path}. Matching candidates {found}")


def load_windows(path):
    with np.load(path, allow_pickle=False) as z:
        o, e = dates(z["origins"]), dates(z["target_ends"])
        mu, sd = z["scaler_mean"].reshape(3), z["scaler_scale"].reshape(3)
        x, y = z["X"], z["Y"]
        masks = [z[k].astype(bool) for k in ("train_mask", "val_mask", "test_mask")]
    check(o.is_unique and o.is_monotonic_increasing and o.equals(o.normalize())
          and (e > o).all(), "Invalid forecast dates")
    check(x.shape == (len(o), 60, 3) and y.shape == (len(o), 21, 3),
          "Expected the saved 60 by 3 inputs and 21 by 3 targets")
    check((sd > 0).all() and all(np.isfinite(v).all() for v in (mu, sd, x, y)),
          "Nonfinite market input or invalid scaler")
    expected = (e <= "2022-12-31", (o > "2022-12-31") & (e <= "2023-12-31"),
                (o >= "2024-01-01") & (e <= "2025-12-31"))
    for a, b in zip(masks, expected):
        check(np.array_equal(a, b), "Split differs from the saved V6 chronology")
    sizes = tuple(int(m.sum()) for m in masks)
    check(sizes == (4213, 222, 468), f"Wrong V6 split {sizes}. Check the windows file.")
    # Keep the V6 evaluation calendar intact. Historical rows before coverage
    # are outside the matched training comparison. Seven prior news days required.
    use = np.logical_or.reduce(masks) & (o >= CAL[0] + pd.Timedelta(days=7))
    check(use[masks[1] | masks[2]].all(), "Evaluation dates lost before fitting")
    o, e = o[use], e[use]
    train, val, test = (m[use] for m in masks)
    check(e[train].max() < o[val].min() and e[val].max() < o[test].min(),
          "Training or validation labels cross the split")
    d = CAL.get_indexer(o - pd.Timedelta(days=1))
    check((d >= 6).all(), "An origin lies outside news coverage")
    print(f"V6 training origins with prior news coverage {train.sum()} of {sizes[0]}")
    print(f"Validation {val.sum()} | Retrospective test {test.sum()}", flush=True)
    return o, e, d, train, val, test, x[use]*sd+mu, y[use]*sd+mu, mu, sd


def load_dlinear(path, o, val, test, y, mu, sd):
    if not path.is_file():
        print("DLinear predictions absent. Skipping this separate reference.")
        return None
    result = np.full(y.shape, np.nan)
    with np.load(path, allow_pickle=False) as z:
        for split, mask in (("validation", val), ("test", test)):
            check(dates(z[split+"_dates"]).equals(o[mask]), "DLinear date mismatch")
            np.testing.assert_allclose(z[split+"_actuals"]*sd+mu, y[mask],
                                       atol=1e-7, rtol=1e-6, err_msg="DLinear target mismatch")
            p = z[split+"_predictions"]*sd+mu
            check(p.shape == y[mask].shape and np.isfinite(p).all(), "DLinear forecast mismatch")
            result[mask] = p
    print("Saved DLinear reference matched all validation and test dates and targets.")
    return result


def optional_clip(root):
    # Match the exact input fingerprint of the V5.4 daily vector cache.
    v5 = root / "fusion_v5"
    mem, cache = v5 / "event_memory_v1", v5 / "embeddings_v1"
    sources = [mem / s for s in ("event_scores.parquet", "daily_event_memory.parquet",
                                 "title_ids.parquet", "protocol.json")]
    sources += [cache / s for s in ("headline_lookup.parquet", "encoding_summary.json")]
    if not all(p.is_file() for p in sources):
        return None
    dig = {p.relative_to(root).as_posix(): file_digest(p) for p in sources}
    tag = hashlib.sha256(("rank_pool_v1" + json.dumps(dig, sort_keys=True)).encode()).hexdigest()[:20]
    p = v5 / "fusion_v54" / ("clip_" + tag + ".npz")
    return p if p.is_file() else None


def read_news(memfile, metafile, vectorfile):
    dm = pd.read_parquet(memfile).copy()
    meta = pd.read_parquet(metafile).copy()
    vec = np.load(vectorfile, allow_pickle=False)
    check(vec.shape == (len(meta), 768) and np.isfinite(vec).all(),
          "CrudeBERT vectors are incomplete or have the wrong dimensions")
    check(len(meta) == 4534 and len(dm) == 2*len(CAL), "Unexpected event-memory version")
    for col in ("day_id", "embedding_row", "unique_headlines"):
        check(meta[col].notna().all() and (meta[col] == meta[col].astype(int)).all(),
              f"Noninteger {col}")
        meta[col] = meta[col].astype(int)
    check(np.array_equal(np.sort(meta.embedding_row), np.arange(len(meta))),
          "embedding_row must be a permutation of the saved vector rows")
    check(set(meta.route) == set(dm.route) == {"oil", "gas"}, "Unknown or missing route")
    check(meta.day_id.between(0, len(CAL)-1).all(), "Invalid day_id")
    proba = meta[["positive_mean", "negative_mean", "neutral_mean"]].to_numpy(float)
    check(np.isfinite(meta[SENTIMENT]).all().all() and np.isfinite(proba).all() and
          (proba >= -1e-5).all() and (proba <= 1.00001).all() and
          np.allclose(proba.sum(1), 1, atol=1e-3) and
          np.allclose(proba[:, 0]-proba[:, 1], meta.sentiment_mean, atol=1e-3),
          "Check CrudeBERT probabilities and sentiment = positive minus negative")
    dm["date"] = dates(dm.date)
    dm["available_from_utc"] = dates(dm.available_from_utc)
    dm["day_id"] = CAL.get_indexer(dm.date)
    check(dm.day_id.ge(0).all() and
          (dm.available_from_utc == dm.date + pd.Timedelta(days=1)).all(),
          "V5 news date or next-day availability changed")
    # Join on the full calendar before masking. Row order differs across the two files.
    joined = dm.merge(meta, on=["route", "day_id"], how="left", validate="one_to_one")
    check(joined.embedding_row.notna().sum() == len(meta), "Unmatched pooled rows")
    daily = {}
    for route in ("oil", "gas"):
        t = joined.loc[joined.route == route].sort_values("day_id").reset_index(drop=True)
        check(dates(t.date).equals(CAL), f"Incomplete {route} day index")
        for flag in ("raw_gap", "boundary", "usable"):
            check(t[flag].notna().all() and t[flag].isin([True,False]).all(), "Invalid quality flag")
        good = t.usable.to_numpy(bool)
        check(np.array_equal(good, ~(t.raw_gap.to_numpy(bool) | t.boundary.to_numpy(bool))),
              "Usability mask disagrees with gap and boundary flags")
        check(np.array_equal(t.raw_gap.to_numpy(bool),
                             CAL.isin(pd.date_range("2025-06-15", "2025-07-01"))) and
              np.array_equal(t.boundary.to_numpy(bool),
                             CAL.isin(pd.to_datetime(["2025-06-14", "2025-07-02"]))),
              f"Changed outage dates for {route}")
        check(good.sum() == 2265 and t.embedding_row.notna().sum() == 2267 and
              t.loc[t.raw_gap.astype(bool), "embedding_row"].isna().all(),
              f"Unexpected pooled coverage for {route}")
        check(np.array_equal(t.unique_titles[good], t.unique_headlines[good]) and
              t.unique_titles[good].gt(0).all() and t.articles[good].ge(t.unique_titles[good]).all(),
              f"{route} daily headline counts disagree. Check day_id and pooling.")
        daily[route] = t
        print(f"{route} | pooled {t.embedding_row.notna().sum()} | usable {good.sum()} | "
              f"raw gaps {int(t.raw_gap.sum())} | partial days {int(t.boundary.sum())}")
    return daily, vec


def market_features(x):
    # All three assets, with no future returns. Include today's move.
    return np.column_stack([x[:, -k:, :].sum(1) for k in (1, 5, 21, 60)] +
                           [x[:, -k:, :].std(1) for k in (5, 21, 60)])


def news_features(t, vec, clip_path, route, o, d, train):
    valid = t.usable.to_numpy(bool)
    idx = d[:, None] + np.arange(-6, 1)
    active = valid[idx].all(axis=1)
    available = dates(t.available_from_utc)
    check((available[d] <= o).all() and (dates(t.date)[d] < o).all(),
          "News arrived too late for at least one forecast")
    check(active[train].all(), "Unexpected unavailable training window")
    fit_days = np.unique(idx[train].ravel())
    check(available[fit_days].max() <= o[train].max(), "PCA crossed the fitting cutoff")

    def recent(values):
        # One calendar day plus the last seven, including weekends.
        # Invalid windows fall back to price-only in fit_task.
        values = np.asarray(values, dtype=np.float64).copy()
        values[~valid] = 0
        out = np.column_stack((values[d], values[idx].mean(1)))
        out[~active] = 0
        return out

    def semantic(values):
        check(values.shape == (len(CAL), 768) and np.isfinite(values[valid]).all(),
              f"Invalid {route} text matrix")
        pca = PCA(n_components=8, svd_solver="randomized", random_state=SEED)
        pca.fit(values[fit_days].astype(np.float64))
        return recent(pca.transform(values))

    emb = np.zeros((len(CAL), 768), dtype=np.float32)
    emb[valid] = vec[t.loc[valid, "embedding_row"].to_numpy(int)]
    counts = recent(np.log1p(t[["articles", "unique_titles"]].to_numpy(float)))
    sent = recent(t[SENTIMENT].to_numpy(float))
    crb = semantic(emb)
    branches = {"sentiment": sent, "embedding": crb, "crudebert": np.column_stack((sent, crb))}
    if clip_path is not None:
        with np.load(clip_path, allow_pickle=False) as z:
            a = z[route]
        check(a.shape == (2, len(CAL), 768) and np.isfinite(a).all(), "Invalid V5.4 CLIP cache")
        clip = semantic(a[1])  # V5.4 index 1 gives each unique headline one vote.
        branches["clip"] = clip
        branches["clip_crudebert"] = np.column_stack((clip, branches["crudebert"]))
    audit = pd.DataFrame(dict(origin=o, route=route, first_news_date=CAL[d-6],
                              last_news_date=CAL[d], available_from_utc=available[d],
                              usable_days=valid[idx].sum(1), news_active=active))
    return counts, branches, active, audit


def standardize(x, fit):
    avg, scale = x[fit].mean(0), x[fit].std(0)
    return np.clip((x-avg) / np.where(scale > 1e-10, scale, 1.), -6., 6.)


def choose_penalty(base, y, o, e, train):
    # Select one shared penalty on the counts control only. Use training data
    # exclusively. Entire 21-session labels must end before each cutoff.
    errors = np.zeros(len(GRID))
    for yr in (2021, 2022):
        a, b = pd.Timestamp(yr, 1, 1), pd.Timestamp(yr+1, 1, 1)
        fit = train & (e < a)
        score = train & (o >= a) & (e < b)
        check(fit.sum() >= 100 and score.sum() >= 100, f"Insufficient origins for {yr}")
        z = standardize(base, fit)
        for i, lam in enumerate(GRID):
            m = Ridge(alpha=lam * fit.sum(), fit_intercept=False).fit(z[fit], y[fit])
            errors[i] += np.sum((m.predict(z[score])-y[score])**2)
    return GRID[int(errors.argmin())]


def fit_task(price, counts, branches, active, y, o, e, train, evaluate):
    base = np.column_stack((price, counts))
    lam = choose_penalty(base, y, o, e, train)

    def forecast(x):
        z = standardize(x, train)
        reg = Ridge(alpha=lam*train.sum(), fit_intercept=False)
        reg.fit(z[train], y[train])
        return reg.predict(z[evaluate])

    preds = {"zero": np.zeros(evaluate.sum()), "price": forecast(price),
             "counts": forecast(base)}
    for key, text in branches.items():
        preds[key] = forecast(np.column_stack((base, text)))
    # Same fallback for every news arm. No partial days or forward-filled news.
    missing = ~active[evaluate]
    for key in ("counts", *branches):
        preds[key][missing] = preds["price"][missing]
    return preds, lam


def bootstrap_weights(n):
    rng = np.random.default_rng(SEED)
    starts = rng.integers(n, size=(DRAWS, (n+BLOCK-1)//BLOCK, 1))
    pos = ((starts + np.arange(BLOCK)) % n).reshape(DRAWS, -1)[:, :n]
    weights = np.zeros((DRAWS, n), dtype=float)
    np.add.at(weights, (np.arange(DRAWS)[:, None], pos), 1./n)
    return weights


def summarize(predictions):
    metrics, gains = [], []
    keys = {"origin", "split", "asset", "horizon", "news_active", "penalty", "actual"}
    arms = [c for c in predictions if c not in keys]
    pairs = [("crudebert", "counts"), ("crudebert", "price"), ("crudebert", "zero"),
             ("sentiment", "counts"), ("embedding", "counts"),
             ("crudebert", "sentiment"), ("counts", "price")]
    if "clip" in arms:
        pairs.extend([("clip", "counts"), ("clip_crudebert", "counts"), ("clip_crudebert", "clip"),
                      ("clip_crudebert", "crudebert")])
    if "dlinear" in arms:
        pairs.append(("crudebert", "dlinear"))
    weights = {}
    for (split, asset, h), g in predictions.groupby(["split", "asset", "horizon"], sort=False):
        g = g.sort_values("origin")
        check(g.origin.is_unique, "Duplicate forecast origin")
        y, p = g.actual.to_numpy(), g[arms].to_numpy()
        check(np.isfinite(p).all() and np.isfinite(y).all(), "Missing predictions or labels")
        sq = (p-y[:, None])**2
        rmse = np.sqrt(sq.mean(0))
        mae = np.abs(p-y[:, None]).mean(0)
        nonflat = np.abs(y) > 1e-8  # guard float32 round-trip noise
        direction = 100*(np.sign(p[nonflat]) == np.sign(y[nonflat,None])).mean(0)
        direction[arms.index("zero")] = np.nan
        info = dict(split=split, asset=asset, horizon=h, n=len(g), news_n=int(g.news_active.sum()))
        if len(g) not in weights:
            weights[len(g)] = bootstrap_weights(len(g))
        draws = np.sqrt(weights[len(g)] @ sq)
        for j, name in enumerate(arms):
            metrics.append(dict(**info, model=name, rmse=rmse[j], mae=mae[j],
                               direction_pct=direction[j], nonflat_n=int(nonflat.sum()),
                               gain_vs_zero_pct=100*(1-rmse[j]/rmse[arms.index("zero")])))
        for model, control in pairs:
            j, k = arms.index(model), arms.index(control)
            gain = 100*(1 - rmse[j]/rmse[k])
            ratio = draws[:, j] / np.maximum(draws[:, k], 1e-15)
            lo, hi = np.quantile(100*(1-ratio), [.025, .975])
            gains.append(dict(**info, model=model, control=control, rmse=rmse[j],
                             ref_rmse=rmse[k], gain_pct=gain, low95=lo, high95=hi,
                             direction_gain_pp=direction[j]-direction[k],
                             mae_gain=mae[k]-mae[j], mean_abs_change=np.abs(p[:,j]-p[:,k]).mean(),
                             vs_zero_pct=100*(1-rmse[j]/rmse[arms.index("zero")])))
    return pd.DataFrame(metrics), pd.DataFrame(gains)


def main(root=ROOT):
    start = time.monotonic()
    root = Path(root)
    base = root/"fusion_v6/numerical_backbones_v1"
    news = root/"fusion_v6/news_features_v1"
    mem = root/"fusion_v5/event_memory_v1/daily_event_memory.parquet"
    windows = base/"numerical_windows.npz"
    if not windows.is_file():
        windows = locate(root/"fusion_v6", "numerical_windows.npz", "**/numerical_windows.npz")
        base = windows.parent
    meta = locate(news, "crudebert_daily_metadata.parquet", "*crude*meta*.parquet")
    vectors = locate(news, "crudebert_daily_embeddings.npy", "*crude*embed*.npy")
    dp = base/"DLinear/predictions.npz"
    o, e, d, train, val, test, x, y, mu, sd = load_windows(windows)
    dl = load_dlinear(dp, o, val, test, y, mu, sd)
    daily, vec = read_news(mem, meta, vectors)
    clip = optional_clip(root)
    print("CLIP reference included from V5.4." if clip else
          "No matching V5.4 CLIP cache. Running all CrudeBERT comparisons.")
    price = market_features(x)
    evaluate = val | test
    all_rows, audits = [], []
    with threadpool_limits(limits=2):
        for route, assets in (("oil", ("WTI","Brent")), ("gas", ("HenryHub",))):
            counts, branches, active, audit = news_features(
                daily[route], vec, clip, route, o, d, train)
            audit["split"] = np.where(train, "train", np.where(val, "validation", "retrospective_test"))
            audit["target_end_21"] = e
            audits.append(audit)
            print(f"{route} active news windows | validation {sum(active & val)}/{sum(val)} "
                  f"| retrospective {sum(active & test)}/{sum(test)}")
            for asset in assets:
                j = ASSETS.index(asset)
                for h in H:
                    actual = y[:, :h, j].sum(1)
                    preds, lam = fit_task(price, counts, branches, active, actual,
                                          o, e, train, evaluate)
                    if dl is not None:
                        preds["dlinear"] = dl[evaluate, :h, j].sum(1)
                    all_rows.append(pd.DataFrame(dict(
                        origin=o[evaluate], split=audit.split.to_numpy()[evaluate],
                        asset=asset, horizon=h, news_active=active[evaluate],
                        penalty=lam, actual=actual[evaluate], **preds)))
                print(f"Finished {asset} at 1, 5 and 21 sessions", flush=True)
        forecast = pd.concat(all_rows, ignore_index=True)
        metrics, paired = summarize(forecast)
    out = root/"fusion_v6/crudebert_ablation_v1"/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True, exist_ok=False)
    pd.concat(audits, ignore_index=True).to_csv(out/"alignment.csv", index=False)
    forecast.to_csv(out/"forecasts.csv", index=False)
    metrics.to_csv(out/"metrics.csv", index=False)
    paired.to_csv(out/"paired_gains.csv", index=False)
    files = [windows, meta, vectors, mem] + ([dp] if dl is not None else []) + ([clip] if clip else [])
    protocol = dict(
        question="Does CrudeBERT improve cumulative-return RMSE over the matched price and count model?",
        inputs={p.relative_to(root).as_posix():file_digest(p) for p in files},
        channel_order=ASSETS, horizons=H, train_n=int(train.sum()),
        train_span=[str(o[train].min().date()),str(o[train].max().date())],
        train_last_target=str(e[train].max().date()), validation_n=int(val.sum()), test_n=int(test.sum()),
        evaluation="2023 validation. 2024-25 already inspected. Exploratory, noncausal.",
        returns="Undo V6 standardization and sum future daily returns over each horizon.",
        controls="zero predicts no change. price uses sums and volatilities of past returns. counts adds log article and unique-title counts.",
        branches="All text models include price and counts. crudebert adds six sentiment summaries and eight PCs at each timescale. clip uses uniform V5.4 pooling when matched.",
        dlinear="Separate raw comparator with its original longer training period and validation early stopping. No ensemble.",
        timing="Assume origin returns known. UTC days t-7 through t-1 only, latest day and 7-day mean. Any missing or partial day forces price fallback in all news arms.",
        fit="Direct ridge on same post-coverage training origins. Center features, scale to training SD, bound at +/-6. Zero intercept. PCA fits only training news. No test selection.",
        penalty_grid=GRID, tuning="Minimum pooled count-control squared error on expanding 2021 and 2022 folds. Purge at 21 sessions. Reuse its penalty times n for every matched arm per asset and horizon.",
        uncertainty=f"Pointwise 95% paired circular bootstrap intervals, {DRAWS} resamples of {BLOCK} consecutive origins. Conditional on fitted models. No multiplicity adjustment.",
        seed=SEED)
    (out/"protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    if "__file__" in globals() and Path(__file__).is_file():
        (out/"run.py").write_bytes(Path(__file__).read_bytes())
    primary = paired[(paired.model=="crudebert") & (paired.control=="counts")]
    check(len(primary)==18, "Incomplete matched comparison")
    for split, group in primary.groupby("split", sort=False):
        print(f"\n{split.upper()} | CrudeBERT vs price + counts | positive gain_pct favors text")
        columns = ["asset","horizon","n","news_n","ref_rmse","rmse","gain_pct","low95","high95",
                   "vs_zero_pct","direction_gain_pp"]
        print(group[columns].round(6).to_string(index=False))
    print("\nRETROSPECTIVE TEST | RMSE gains (%) over price + counts")
    ab = paired[(paired.split=="retrospective_test") & (paired.control=="counts")]
    print(ab.pivot(index=["asset","horizon"], columns="model", values="gain_pct").round(4).to_string())
    print(f"\nSaved {len(forecast):,} forecast rows in {time.monotonic()-start:.1f}s to {out}")
    print("gain_pct > 0 means lower RMSE than the counts control. vs_zero_pct > 0 beats no change.")
    print("Intervals are exploratory. DLinear is a separate reference when available.")
    return out


if __name__ == "__main__":
    main()
