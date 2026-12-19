
"""Tests for housing dataset validation and preprocessing."""

import types

import numpy as np
import pandas as pd
import pytest

import housing_data
from housing_data import (
    check_duplicates,
    check_missing_values,
    preprocess_housing_data,
    validate_housing_data,
)


@pytest.fixture
def sample_data():
    X = pd.DataFrame({
        "X1": [1.0, 2.0, 3.0, 4.0],
        "X2": [10.0, 20.0, 30.0, 40.0],
    })
    y = pd.Series([100.0, 200.0, 300.0, 400.0], name="price")
    return X, y


def test_valid_data(sample_data):
    X, y = sample_data

    report = validate_housing_data(X, y)

    assert report["valid"] is True
    assert report["rows"] == 4
    assert report["features"] == 2


def test_missing_required_column(sample_data):
    X, y = sample_data

    with pytest.raises(ValueError, match="Missing required features"):
        validate_housing_data(
            X, y, required_features=["X1", "X2", "X3"]
        )


def test_missing_values(sample_data):
    X, y = sample_data
    X.loc[1, "X1"] = np.nan

    report = check_missing_values(X, y)

    assert report["total_feature_missing"] == 1

    with pytest.raises(ValueError, match="Missing values"):
        validate_housing_data(X, y)


def test_duplicate_detection():
    X = pd.DataFrame({
        "X1": [1.0, 1.0, 2.0],
    })
    y = pd.Series([100.0, 100.0, 200.0])

    report = check_duplicates(X, y)

    assert report["duplicate_feature_rows"] == 1
    assert report["duplicate_records"] == 1


def test_preprocessing_drops_missing_rows(sample_data):
    X, y = sample_data
    X.loc[1, "X1"] = np.nan

    clean_X, clean_y = preprocess_housing_data(
        X, y, missing_strategy="drop"
    )

    assert len(clean_X) == 3
    assert len(clean_y) == 3
    assert not clean_X.isna().any().any()


def test_preprocessing_drops_duplicates():
    X = pd.DataFrame({
        "X1": [1.0, 1.0, 2.0],
    })
    y = pd.Series([100.0, 100.0, 200.0])

    clean_X, clean_y = preprocess_housing_data(
        X, y, duplicate_strategy="drop"
    )

    assert len(clean_X) == 2
    assert len(clean_y) == 2


def test_invalid_feature_values(sample_data):
    X, y = sample_data
    X.loc[0, "X1"] = np.inf

    with pytest.raises(ValueError, match="infinite"):
        validate_housing_data(X, y)


def test_invalid_target_type(sample_data):
    X, y = sample_data
    y = y.astype(str)

    with pytest.raises(ValueError, match="Target must be numeric"):
        validate_housing_data(X, y)


def test_mismatched_rows(sample_data):
    X, y = sample_data

    with pytest.raises(ValueError, match="row counts"):
        validate_housing_data(X, y.iloc[:-1])


def test_invalid_preprocessing_strategy(sample_data):
    X, y = sample_data

    with pytest.raises(ValueError, match="Invalid missing_strategy"):
        preprocess_housing_data(
            X, y, missing_strategy="impute"
        )


# #############################################################################
# Loading and caching, with a fake UCI download (no network access).
# #############################################################################


class _FakeDownload:
    """Stand-in for `fetch_ucirepo` that counts the downloads."""

    def __init__(self, features, targets, error=None):
        self.calls = 0
        self._features = features
        self._targets = targets
        self._error = error

    def __call__(self, id):
        self.calls += 1
        assert id == housing_data.DATASET_ID
        if self._error is not None:
            raise self._error
        data = types.SimpleNamespace(
            features=self._features, targets=self._targets
        )
        return types.SimpleNamespace(data=data)


@pytest.fixture
def fake_download(monkeypatch, sample_data):
    X, y = sample_data
    features = X.assign(No=[1, 2, 3, 4])
    targets = y.rename("Y house price of unit area").to_frame()
    fake = _FakeDownload(features, targets)
    monkeypatch.setattr(housing_data, "fetch_ucirepo", fake)
    monkeypatch.delenv(housing_data.CACHE_ENV_VAR, raising=False)
    return fake


def test_load_writes_and_reuses_cache(fake_download, tmp_path):
    cache = tmp_path / "data" / "housing.csv"

    X1, y1 = housing_data.load_housing_data(cache)
    X2, y2 = housing_data.load_housing_data(cache)

    assert fake_download.calls == 1
    assert cache.is_file()
    assert "No" not in X1.columns
    pd.testing.assert_frame_equal(X1, X2)
    pd.testing.assert_series_equal(y1, y2)
    assert y2.name == "Y house price of unit area"


def test_load_without_cache_always_downloads(fake_download, tmp_path):
    cache = tmp_path / "housing.csv"

    housing_data.load_housing_data(cache, use_cache=False)
    housing_data.load_housing_data(cache, use_cache=False)

    assert fake_download.calls == 2
    assert not cache.exists()


def test_cache_location_from_environment(fake_download, tmp_path, monkeypatch):
    cache = tmp_path / "env.csv"
    monkeypatch.setenv(housing_data.CACHE_ENV_VAR, str(cache))

    housing_data.load_housing_data()

    assert cache.is_file()


def test_load_applies_preprocessing_strategy(fake_download, tmp_path):
    fake_download._features.iloc[1] = fake_download._features.iloc[0]
    fake_download._targets.iloc[1] = fake_download._targets.iloc[0]

    X, y = housing_data.load_housing_data(
        tmp_path / "housing.csv", duplicate_strategy="drop"
    )

    assert len(X) == len(y) == 3


def test_download_failure_has_clear_error(monkeypatch, tmp_path):
    fake = _FakeDownload(None, None, error=ConnectionError("offline"))
    monkeypatch.setattr(housing_data, "fetch_ucirepo", fake)

    with pytest.raises(RuntimeError, match="Could not download"):
        housing_data.load_housing_data(tmp_path / "missing.csv")
