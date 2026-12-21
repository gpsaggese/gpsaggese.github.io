"""Offline tests of the public tutorial interface."""
import numpy as np
import pandas as pd
import pytest

from clip_utils import build_forecast_frame, cosine_similarity, evaluate_forecasts
from forecast_utils import EVENT_PROMPTS


def test_cosine_similarity():
    np.testing.assert_allclose(cosine_similarity([[2, 0], [0, 3]], [[1, 0]]), [[1], [0]])
    with pytest.raises(ValueError):
        cosine_similarity([[0, 0]], [[1, 0]])


def test_public_forecasting_pipeline():
    rng = np.random.default_rng(610)
    dates = pd.bdate_range('2020-01-01', periods=240)
    prices = pd.DataFrame({'date': dates, 'price': 50 * np.exp(rng.normal(0, .01, len(dates)).cumsum())})
    news = pd.DataFrame({'published_date': dates, 'headline_text': 'Synthetic fixture'})
    vectors = rng.normal(size=(len(news), 4))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    prompts = np.tile([1., 0., 0., 0.], (len(EVENT_PROMPTS), 1))
    frame = build_forecast_frame(prices, news, vectors, prompts)
    assert frame.date.is_unique
    assert (frame.target_date > frame.date).all()
    scores, predictions = evaluate_forecasts(frame)
    assert len(scores) == 6
    assert scores.n.eq(len(predictions)).all()
    assert np.isfinite(scores.rmse).all()
    assert predictions.date.is_monotonic_increasing
