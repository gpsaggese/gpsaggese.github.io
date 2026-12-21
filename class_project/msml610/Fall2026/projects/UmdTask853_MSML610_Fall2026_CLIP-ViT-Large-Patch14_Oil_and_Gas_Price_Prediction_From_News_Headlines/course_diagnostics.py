"""Additional course controls and diagnostics for the bounded tutorial."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone


def shuffled_semantics(train: pd.DataFrame, *, seed: int = 610) -> pd.DataFrame:
    """Shuffle semantics jointly among covered training rows, retaining counts.

    This is an offline negative control, not a deployable forecasting policy.
    It preserves all labels, dates, prices and the missing-news pattern.
    """
    cols = [c for c in train if c.startswith(("clip_", "event_"))]
    if not cols or "has_news" not in train:
        raise ValueError("Expected semantic columns and coverage indicator")
    positions = np.flatnonzero(train["has_news"].to_numpy() > 0)
    out = train.copy()
    if len(positions) > 1:
        source = np.random.default_rng(seed).permutation(positions)
        locs = [train.columns.get_loc(c) for c in cols]
        out.iloc[positions, locs] = train.iloc[source, locs].to_numpy()
    return out


def shuffled_predictions(train, test, selected_pipeline, *, seed=610):
    """Refit the chosen CLIP pipeline after permuting training semantics.

    Reuse the unshuffled model's training-CV-selected hyperparameters.
    This avoids using permutation information across CV fold boundaries.
    The test data and test labels are never shuffled or used for fitting.
    """
    shuffled = shuffled_semantics(train, seed=seed)
    model = clone(selected_pipeline)
    model.fit(shuffled, train["target_next_return"])
    return model.predict(test)


def cumulative_squared_errors(predictions):
    """Return cumulative squared errors at identical chronological origins."""
    p = predictions.sort_values("date")
    cols = [c for c in p if c not in ("date", "target_date", "target_next_return")]
    return p.set_index("date")[cols].sub(
        p.set_index("date")["target_next_return"], axis=0
    ).pow(2).cumsum()


def headline_examples(predictions, mapped_news, *, n=5):
    """Report available headlines for the largest absolute news-model returns.

    This is a contextual example table, not an individual-headline attribution.
    """
    cols = ["date", "target_date", "price_ridge", "clip_events_ridge",
            "target_next_return"]
    news = mapped_news[["date", "published_date", "headline_text"]].copy()
    if not (news["published_date"] < news["date"]).all():
        raise ValueError("News must precede origin")
    chosen = predictions.loc[predictions["date"].isin(news["date"]), cols].copy()
    chosen["abs_prediction"] = chosen["clip_events_ridge"].abs()
    chosen = chosen.nlargest(n, "abs_prediction")
    chosen["news_model_minus_price"] = (
        chosen["clip_events_ridge"] - chosen["price_ridge"]
    )
    return chosen.drop(columns="abs_prediction").merge(
        news, on="date", how="left", validate="one_to_many", sort=False
    )
