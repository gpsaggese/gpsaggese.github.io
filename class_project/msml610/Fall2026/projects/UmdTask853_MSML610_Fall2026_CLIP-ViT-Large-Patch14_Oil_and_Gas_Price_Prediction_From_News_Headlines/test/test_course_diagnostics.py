"""Offline checks of course diagnostics and their temporal controls."""
import numpy as np
import pandas as pd

from course_diagnostics import (
    cumulative_squared_errors, headline_examples, shuffled_predictions,
    shuffled_semantics,
)
from forecast_utils import PRICE_FEATURES, _build_model


def fixture():
    rng = np.random.default_rng(610)
    dates = pd.bdate_range("2018-01-01", periods=100)
    covered = np.arange(100) % 2 == 0
    frame = pd.DataFrame(rng.normal(size=(100, len(PRICE_FEATURES))),
                         columns=PRICE_FEATURES)
    frame["date"] = dates
    frame["target_date"] = dates + pd.Timedelta(days=1)
    frame["target_next_return"] = rng.normal(size=100)
    frame["has_news"] = covered.astype(float)
    frame["news_count"] = frame.has_news
    frame["clip_0"] = np.arange(100) * covered
    frame["event_0"] = frame.clip_0 * 2
    return frame


def test_shuffle_only_training_semantics():
    f = fixture()
    out = shuffled_semantics(f)
    cols = ["clip_0", "event_0"]
    pd.testing.assert_frame_equal(f.drop(columns=cols), out.drop(columns=cols))
    pd.testing.assert_frame_equal(out, shuffled_semantics(f))
    assert sorted(f.clip_0) == sorted(out.clip_0)
    assert (out.event_0 == 2 * out.clip_0).all()
    assert (out.loc[out.has_news == 0, cols] == 0).all().all()
    assert not out.clip_0.equals(f.clip_0)


def test_control_uses_original_test_rows():
    f = fixture()
    train, test = f.iloc[:80], f.iloc[80:]
    orig_train, orig_test = train.copy(), test.copy()
    selected = _build_model(clip_cols=["clip_0", "event_0", "news_count", "has_news"])
    selected.set_params(ridge__alpha=10)
    selected.fit(train, train.target_next_return)
    a = shuffled_predictions(train, test, selected)
    altered = test.copy()
    altered["target_next_return"] += 999
    np.testing.assert_allclose(a, shuffled_predictions(train, altered, selected))
    pd.testing.assert_frame_equal(train, orig_train)
    pd.testing.assert_frame_equal(test, orig_test)
    assert a.shape == (20,) and np.isfinite(a).all()


def test_cumulative_and_strict_headline_dates():
    p = pd.DataFrame({
        "date": pd.date_range("2020-01-03", periods=2),
        "target_date": pd.date_range("2020-01-04", periods=2),
        "target_next_return": [1., 1.],
        "price_ridge": [0., 0.],
        "clip_events_ridge": [1., 2.],
    })
    news = pd.DataFrame({"date": p.date, "published_date": p.date - pd.Timedelta(days=1),
                         "headline_text": ["A", "B"]})
    errors = cumulative_squared_errors(p)
    np.testing.assert_allclose(errors.price_ridge, [1, 2])
    np.testing.assert_allclose(errors.clip_events_ridge, [0, 1])
    assert headline_examples(p, news, n=1).headline_text.tolist() == ["B"]
    news["published_date"] = news.date
    try:
        headline_examples(p, news)
    except ValueError:
        pass
    else:
        raise AssertionError("Same-day news should be rejected")


def test_seven_model_tutorial_with_shuffle():
    from clip_utils import build_forecast_frame, evaluate_forecasts
    from forecast_utils import EVENT_PROMPTS

    rng = np.random.default_rng(610)
    dates = pd.bdate_range("2018-01-01", periods=240)
    prices = pd.DataFrame({
        "date": dates,
        "price": 50 * np.exp(rng.normal(0, .01, len(dates)).cumsum()),
    })
    news = pd.DataFrame({"published_date": dates[::2],
                         "headline_text": "Synthetic test fixture"})
    v = rng.normal(size=(len(news), 4))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    prompts = np.tile([1., 0., 0., 0.], (len(EVENT_PROMPTS), 1))
    frame = build_forecast_frame(prices, news, v, prompts)
    scores, preds = evaluate_forecasts(frame, include_shuffle=True)
    assert len(scores) == 7
    assert scores.n.eq(len(preds)).all()
    assert np.isfinite(scores.rmse).all()
    assert preds.date.is_monotonic_increasing
