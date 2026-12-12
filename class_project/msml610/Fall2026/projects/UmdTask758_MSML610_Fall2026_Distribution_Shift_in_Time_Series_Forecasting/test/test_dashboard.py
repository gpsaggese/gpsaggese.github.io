import pytest

import tsshift.backtest as tbackte
import tsshift.config as tconfig


@pytest.mark.skipif(
    not tbackte.cache_path("energy", "snaive").exists(),
    reason="It needs the stored forecasts",
)
def test_dashboard_runs_and_alarms():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(
        str(tconfig.ROOT / "dashboard_app.py"), default_timeout=120
    ).run()
    assert not app.exception
    # The default is a covariate shift of energy data.
    assert len(app.metric) == 3
    app.selectbox[3].select("none").run()
    assert not app.exception
    app.selectbox[0].select("weather").run()
    assert not app.exception


def test_dashboard_demo(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Run the dashboard on the demo files only, as in a fresh clone.
    """
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("TSSHIFT_DASHBOARD_DEMO", "1")
    app = AppTest.from_file(
        str(tconfig.ROOT / "dashboard_app.py"), default_timeout=120
    ).run()
    assert not app.exception
    assert app.selectbox[0].options == ["synthetic"]
    assert app.selectbox[1].options == ["ARIMA", "Chronos-Bolt"]
    assert len(app.metric) == 3
    app.selectbox[3].select("concept").run()
    assert not app.exception
