import numpy as np
import pytest

import tsshift.detect as tdetect

RNG = np.random.default_rng(0)
REFERENCE = RNG.normal(size=90)


@pytest.mark.parametrize("name", list(tdetect.DETECTORS))
def test_score_rises_after_a_change(name):
    stream = RNG.normal(size=60)
    stream[20:] *= 4
    scores = tdetect.DETECTORS[name](REFERENCE, stream)
    assert len(scores) == 60
    assert np.isfinite(scores).all()
    assert scores[20:].max() > 1.3 * max(scores[:20].max(), 0.01)


@pytest.mark.parametrize("name", list(tdetect.DETECTORS))
def test_score_is_causal(name):
    stream = RNG.normal(size=60)
    other = stream.copy()
    other[30:] += 10
    a = tdetect.DETECTORS[name](REFERENCE, stream)[:30]
    b = tdetect.DETECTORS[name](REFERENCE, other)[:30]
    np.testing.assert_allclose(a, b)


def test_adwin_default_rarely_alarms_without_drift():
    rng = np.random.default_rng(1)
    alarms = [
        tdetect.adwin_score(rng.normal(size=90), rng.normal(size=60)).max() > 1
        for _ in range(100)
    ]
    assert np.mean(alarms) <= 0.05


def test_calibrate_controls_the_false_alarms():
    rng = np.random.default_rng(2)
    rates = []
    for _ in range(300):
        threshold = tdetect.calibrate(rng.normal(size=60), 0.05)
        rates.append((rng.normal(size=200) > threshold).mean())
    assert np.mean(rates) <= 0.055


def test_first_alarm():
    assert tdetect.first_alarm(np.array([0, 1, 3, 2]), 1.5) == 2
    assert tdetect.first_alarm(np.array([0, 1]), 1.5) is None
