"""
Seven forecasters with one interface.

Each model is fit once on data before the shift, and then sees only the last
`context` values before each forecast, as a deployed model does.

Import as:

import tsshift.models as tmodels
"""

import logging
import warnings
from typing import Any, List, Optional

import numpy as np
import pandas as pd

import tsshift.config as tconfig

_LOG = logging.getLogger(__name__)

# Pin the weights, so that a new upload can't change the results.
REVISIONS = {
    "amazon/chronos-bolt-small": "772f3d25d38aec6d914c8949dab4462e2d46f5d8",
    "google/timesfm-2.5-200m-pytorch": (
        "1d952420fba87f3c6dee4f240de0f1a0fbc790e3"
    ),
    "Salesforce/moirai-1.1-R-small": "0c24ab99db2c1a70ea2a0fc03bf113329772ac64",
}


class Forecaster:
    """
    Base class of the forecasters.
    """

    name = ""

    def fit(self, train: pd.Series, period: int) -> "Forecaster":
        """
        Fit on the data before the shift.

        :param train: values indexed by date
        :param period: main seasonal period
        """
        self.period = period
        return self

    def predict(
        self, history: np.ndarray, horizon: int, dates: np.ndarray
    ) -> np.ndarray:
        """
        Forecast each window.

        :param history: past values (n, context)
        :param horizon: number of steps
        :param dates: dates of the targets (n, horizon)
        :return: forecasts (n, horizon)
        """
        raise NotImplementedError


class SeasonalNaive(Forecaster):
    """
    Repeat the last observed season.
    """

    name = "snaive"

    def predict(self, history, horizon, dates):
        steps = np.arange(horizon) % self.period
        return history[:, -self.period :][:, steps]


class Arima(Forecaster):
    """
    AutoARIMA: the order and the coefficients are fixed after the training.
    """

    name = "arima"

    def fit(self, train, period):
        from statsforecast.models import AutoARIMA

        self.period = period
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model = AutoARIMA(
                season_length=period, max_p=3, max_q=3, max_P=1, max_Q=1
            ).fit(train.to_numpy(dtype=float)[-730:])
        return self

    def predict(self, history, horizon, dates):
        out = np.empty((len(history), horizon))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for i, window in enumerate(history):
                out[i] = self.model.forward(y=window.astype(float), h=horizon)[
                    "mean"
                ]
        return out


class ProphetModel(Forecaster):
    """
    Prophet: a function of the date only, so it ignores the history.
    """

    name = "prophet"

    def __init__(self, yearly: bool = True) -> None:
        self.yearly = yearly

    def fit(self, train, period):
        from prophet import Prophet

        logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
        logging.getLogger("prophet").setLevel(logging.ERROR)
        self.period = period
        self.model = Prophet(
            # A yearly pattern can't be estimated from less than two years.
            yearly_seasonality=self.yearly and len(train) >= 500,
            weekly_seasonality=True,
            daily_seasonality=False,
            uncertainty_samples=0,
        )
        df = pd.DataFrame({"ds": train.index, "y": train.to_numpy(dtype=float)})
        self.model.fit(df.iloc[-1460:], seed=tconfig.SEED)
        return self

    def predict(self, history, horizon, dates):
        unique, inverse = np.unique(dates, return_inverse=True)
        yhat = self.model.predict(pd.DataFrame({"ds": unique}))[
            "yhat"
        ].to_numpy()
        return yhat[inverse.reshape(dates.shape)]


class EchoStateNetwork(Forecaster):
    """
    Echo state network: a fixed random recurrent layer and a trained ridge
    output.

    The inputs are the last value and the value one season before the target.
    """

    name = "esn"

    def __init__(
        self, n_units: int = 150, radius: float = 0.9, seed: int = tconfig.SEED
    ) -> None:
        """
        :param seed: seed of the random weights; the study uses `tconfig.SEED`,
            and `experiments/run_checks.py` measures the effect of other seeds
        """
        self.n_units = n_units
        rng = np.random.default_rng(seed)
        weights = rng.standard_normal((n_units, n_units))
        # Keep 10% of the connections.
        weights *= rng.random((n_units, n_units)) < 0.1
        self.w = weights * radius / np.max(np.abs(np.linalg.eigvals(weights)))
        self.w_in = rng.uniform(-0.5, 0.5, (n_units, 3))

    def _step(self, state: np.ndarray, last: np.ndarray, lagged: np.ndarray):
        inputs = np.stack([last, lagged, np.ones_like(last)], axis=-1)
        update = np.tanh(state @ self.w.T + inputs @ self.w_in.T)
        state = (1 - self.leak) * state + self.leak * update
        return state, np.concatenate([state, inputs], axis=-1)

    def _train(self, x: np.ndarray, ridge: float) -> None:
        state = np.zeros((1, self.n_units))
        features = []
        for t in range(self.period - 1, len(x) - 1):
            state, feature = self._step(
                state, x[t : t + 1], x[t + 1 - self.period : t + 2 - self.period]
            )
            features.append(feature[0])
        washout = 50
        a = np.array(features)[washout:]
        b = x[self.period :][washout:]
        gram = a.T @ a + ridge * np.eye(a.shape[1])
        self.w_out = np.linalg.solve(gram, a.T @ b)

    def _run(self, x: np.ndarray, horizon: int) -> np.ndarray:
        state = np.zeros((len(x), self.n_units))
        values = [x[:, i] for i in range(x.shape[1])]
        start = self.period - 1
        for t in range(start, len(values)):
            state, feature = self._step(
                state, values[t], values[t + 1 - self.period]
            )
        out = []
        for h in range(horizon):
            # Bound the value so that a closed loop can't diverge.
            y = np.clip(feature @ self.w_out, -20, 20)
            out.append(y)
            values.append(y)
            if h < horizon - 1:
                state, feature = self._step(
                    state, y, values[len(values) - self.period]
                )
        return np.stack(out, axis=1)

    def fit(self, train, period):
        self.period = period
        y = train.to_numpy(dtype=float)[-1460:]
        self.mean, self.std = y.mean(), y.std()
        x = (y - self.mean) / self.std
        # Choose the parameters on the end of the training data.
        n_valid, horizon = min(140, len(x) // 4), 7
        # A short history uses what is available before each origin.
        origins = np.arange(len(x) - n_valid, len(x) - horizon)
        context = min(tconfig.CONTEXT, len(x) - n_valid)
        history = x[origins[:, None] + np.arange(-context, 0)]
        target = x[origins[:, None] + np.arange(horizon)]
        best = (np.inf, 0.0, 0.0)
        for leak in (0.3, 1.0):
            for ridge in (0.1, 1.0, 10.0, 100.0):
                self.leak = leak
                self._train(x[: len(x) - n_valid], ridge)
                error = np.abs(self._run(history, horizon) - target).mean()
                best = min(best, (error, leak, ridge))
        _, self.leak, ridge = best
        self._train(x, ridge)
        return self

    def predict(self, history, horizon, dates):
        x = (history - self.mean) / self.std
        return self._run(x, horizon) * self.std + self.mean


class ScaledEsn(EchoStateNetwork):
    """
    The same network, with each window standardized by its own statistics.

    This is the ablation for the role of the normalization: it differs from
    `EchoStateNetwork` only in where the mean and the std dev come from.

    The output layer is trained as in `EchoStateNetwork`, with one mean and std
    dev for the whole training data, while the forecasts use the statistics of
    each window. Training and prediction are not normalized in the same way.
    """

    name = "esn_scaled"

    def predict(self, history, horizon, dates):
        mean = history.mean(axis=1, keepdims=True)
        std = history.std(axis=1, keepdims=True)
        return self._run((history - mean) / std, horizon) * std + mean


class ScaledArima(Arima):
    """
    ARIMA on values divided by the mean absolute value of each window.

    It is the scaling of the original Chronos. Chronos-Bolt, which the study
    uses,
    instead subtracts the mean of each window and divides by its std dev
    (instance
    normalization). With `ScaledEsn` it separates the role of the normalization
    from that of the model.
    """

    name = "arima_scaled"

    def fit(self, train, period):
        recent = train.iloc[-730:]
        return super().fit(recent / np.abs(recent).mean(), period)

    def predict(self, history, horizon, dates):
        scale = np.abs(history).mean(axis=1, keepdims=True)
        return super().predict(history / scale, horizon, dates) * scale


class ChronosBolt(Forecaster):
    """
    Chronos-Bolt, zero-shot median.
    """

    name = "chronos_bolt"
    _pipeline: Optional[Any] = None

    def fit(self, train, period):
        from chronos import BaseChronosPipeline

        if ChronosBolt._pipeline is None:
            repo = "amazon/chronos-bolt-small"
            ChronosBolt._pipeline = BaseChronosPipeline.from_pretrained(
                repo, device_map="cpu", revision=REVISIONS[repo]
            )
        return self

    def predict(self, history, horizon, dates):
        import torch

        out = []
        for batch in _batches(history, 256):
            quantiles, _ = self._pipeline.predict_quantiles(
                torch.tensor(batch, dtype=torch.float32),
                prediction_length=horizon,
                quantile_levels=[0.5],
            )
            out.append(quantiles[:, :, 0].numpy())
        return np.concatenate(out)


class TimesFm(Forecaster):
    """
    TimesFM 2.5, zero-shot point forecast.
    """

    name = "timesfm"
    _model: Optional[Any] = None

    def fit(self, train, period):
        import timesfm
        from huggingface_hub import snapshot_download

        if TimesFm._model is None:
            repo = "google/timesfm-2.5-200m-pytorch"
            path = snapshot_download(repo, revision=REVISIONS[repo])
            model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
                path, torch_compile=False
            )
            model.compile(
                timesfm.ForecastConfig(
                    max_context=tconfig.CONTEXT,
                    max_horizon=128,
                    normalize_inputs=True,
                    per_core_batch_size=256,
                )
            )
            TimesFm._model = model
        return self

    def predict(self, history, horizon, dates):
        inputs = [h.astype(np.float32) for h in history]
        point, _ = self._model.forecast(horizon=horizon, inputs=inputs)
        return np.asarray(point)[:, :horizon]


class Moirai(Forecaster):
    """
    Moirai 1.1, zero-shot median of the samples.
    """

    name = "moirai"
    _module: Optional[Any] = None

    def __init__(self, patch_size: int = 16, n_samples: int = 100) -> None:
        self.patch_size = patch_size
        self.n_samples = n_samples

    def fit(self, train, period):
        from uni2ts.model.moirai import MoiraiModule

        if Moirai._module is None:
            repo = "Salesforce/moirai-1.1-R-small"
            Moirai._module = MoiraiModule.from_pretrained(
                repo, revision=REVISIONS[repo]
            ).eval()
        return self

    def predict(self, history, horizon, dates):
        import torch
        from uni2ts.model.moirai import MoiraiForecast

        model = MoiraiForecast(
            module=self._module,
            prediction_length=horizon,
            context_length=history.shape[1],
            patch_size=self.patch_size,
            num_samples=self.n_samples,
            target_dim=1,
            feat_dynamic_real_dim=0,
            past_feat_dynamic_real_dim=0,
        ).eval()
        torch.manual_seed(tconfig.SEED)
        out = []
        for batch in _batches(history, 256):
            x = torch.tensor(batch, dtype=torch.float32)[:, :, None]
            with torch.no_grad():
                samples = model(
                    past_target=x,
                    past_observed_target=torch.ones_like(x, dtype=torch.bool),
                    past_is_pad=torch.zeros(x.shape[:2], dtype=torch.bool),
                )
            out.append(samples.median(dim=1).values.numpy().reshape(len(x), -1))
        return np.concatenate(out)


def _batches(x: np.ndarray, size: int) -> List[np.ndarray]:
    return [x[i : i + size] for i in range(0, len(x), size)]


_CLASSES = (
    SeasonalNaive,
    Arima,
    ProphetModel,
    EchoStateNetwork,
    ScaledArima,
    ScaledEsn,
    ChronosBolt,
    TimesFm,
    Moirai,
)
REGISTRY = {cls.name: cls for cls in _CLASSES}
