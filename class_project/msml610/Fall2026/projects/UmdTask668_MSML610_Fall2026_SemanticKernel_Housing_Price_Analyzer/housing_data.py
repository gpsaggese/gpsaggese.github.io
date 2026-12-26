
"""Dataset loading, validation, and preprocessing for Housing Price Analyzer."""

import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
from ucimlrepo import fetch_ucirepo

_LOG = logging.getLogger(__name__)

DATASET_ID = 477
# Local copy of the UCI dataset, so that only the first run needs network
# access. Override the location with the `HOUSING_DATA_CACHE` environment
# variable. The `data/` directory is ignored by Git.
DEFAULT_CACHE_PATH = (
    Path(__file__).resolve().parent / "data" / "real_estate_valuation.csv"
)
CACHE_ENV_VAR = "HOUSING_DATA_CACHE"
TARGET_NAME = "Y house price of unit area"


def check_missing_values(X: pd.DataFrame, y: pd.Series) -> dict:
    """Report missing values in features and target."""
    return {
        "feature_missing": X.isna().sum().to_dict(),
        "target_missing": int(y.isna().sum()),
        "total_feature_missing": int(X.isna().sum().sum()),
    }


def check_duplicates(X: pd.DataFrame, y: pd.Series) -> dict:
    """Report duplicate feature rows and complete duplicate records."""
    combined = pd.concat(
        [X.reset_index(drop=True), y.reset_index(drop=True)],
        axis=1,
    )

    return {
        "duplicate_feature_rows": int(X.duplicated().sum()),
        "duplicate_records": int(combined.duplicated().sum()),
    }


def validate_housing_data(
    X: pd.DataFrame,
    y: pd.Series,
    required_features=None,
) -> dict:
    """
    Validate housing features and target.

    Raises:
        TypeError: If inputs have incorrect types.
        ValueError: If data is empty, invalid, or inconsistent.

    Returns:
        Dictionary containing validation results.
    """
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a pandas DataFrame.")

    if not isinstance(y, pd.Series):
        raise TypeError("y must be a pandas Series.")

    if X.empty or y.empty:
        raise ValueError("Housing features and target cannot be empty.")

    if len(X) != len(y):
        raise ValueError("Feature and target row counts do not match.")

    if not X.columns.is_unique:
        raise ValueError("Feature column names must be unique.")

    if not X.index.equals(y.index):
        raise ValueError("Feature and target indexes must match.")

    if required_features is not None:
        missing_columns = set(required_features) - set(X.columns)
        if missing_columns:
            raise ValueError(
                f"Missing required features: {sorted(missing_columns)}"
            )

    if not all(pd.api.types.is_numeric_dtype(dtype)
               for dtype in X.dtypes):
        raise ValueError("All feature columns must be numeric.")

    if not pd.api.types.is_numeric_dtype(y.dtype):
        raise ValueError("Target must be numeric.")

    if X.isna().any().any() or y.isna().any():
        raise ValueError("Missing values detected in housing data.")

    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Features contain infinite or invalid values.")

    if not np.isfinite(y.to_numpy(dtype=float)).all():
        raise ValueError("Target contains infinite or invalid values.")

    return {
        "valid": True,
        "rows": len(X),
        "features": X.shape[1],
        "target": y.name,
        "missing_values": check_missing_values(X, y),
        "duplicates": check_duplicates(X, y),
    }


def preprocess_housing_data(
    X: pd.DataFrame,
    y: pd.Series,
    missing_strategy: str = "error",
    duplicate_strategy: str = "keep",
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Prepare housing data using explicit missing-value and
    duplicate-handling strategies.

    missing_strategy: 'error' or 'drop'
    duplicate_strategy: 'keep' or 'drop'
    """
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a pandas DataFrame.")

    if not isinstance(y, pd.Series):
        raise TypeError("y must be a pandas Series.")

    if len(X) != len(y) or not X.index.equals(y.index):
        raise ValueError("Feature and target rows must align.")

    if missing_strategy not in {"error", "drop"}:
        raise ValueError("Invalid missing_strategy.")

    if duplicate_strategy not in {"keep", "drop"}:
        raise ValueError("Invalid duplicate_strategy.")

    # Validate structure and numeric values, allowing missing values
    # temporarily when the explicit drop strategy is selected.
    X = X.copy()
    y = y.copy()

    if X.empty or y.empty:
        raise ValueError("Housing data cannot be empty.")

    if not X.columns.is_unique:
        raise ValueError("Feature column names must be unique.")

    if not all(pd.api.types.is_numeric_dtype(dtype)
               for dtype in X.dtypes):
        raise ValueError("All feature columns must be numeric.")

    if not pd.api.types.is_numeric_dtype(y.dtype):
        raise ValueError("Target must be numeric.")

    combined = pd.concat(
        [X.reset_index(drop=True), y.reset_index(drop=True)],
        axis=1,
    )

    if not np.isfinite(
        X.dropna().to_numpy(dtype=float)
    ).all() or not np.isfinite(
        y.dropna().to_numpy(dtype=float)
    ).all():
        raise ValueError("Data contains infinite values.")

    if missing_strategy == "error":
        validate_housing_data(X, y)
    else:
        valid_rows = combined.notna().all(axis=1)
        X = X.loc[valid_rows.to_numpy()].copy()
        y = y.loc[valid_rows.to_numpy()].copy()

    if duplicate_strategy == "drop":
        combined = pd.concat(
            [X.reset_index(drop=True), y.reset_index(drop=True)],
            axis=1,
        )
        keep = ~combined.duplicated()
        X = X.iloc[np.flatnonzero(keep.to_numpy())].copy()
        y = y.iloc[np.flatnonzero(keep.to_numpy())].copy()

    validate_housing_data(X, y)

    return X, y


def _resolve_cache_path(
    cache_path: str | os.PathLike | None,
) -> Path | None:
    """Return the cache file to use, or None when caching is disabled."""
    if cache_path is not None:
        return Path(cache_path)
    env_value = os.environ.get(CACHE_ENV_VAR)
    if env_value is not None:
        # An empty value disables the cache.
        return Path(env_value) if env_value.strip() else None
    return DEFAULT_CACHE_PATH


def _download_housing_data() -> tuple[pd.DataFrame, pd.Series]:
    """Download the dataset from the UCI repository."""
    try:
        dataset = fetch_ucirepo(id=DATASET_ID)
    except Exception as exc:  # ucimlrepo raises several exception types.
        raise RuntimeError(
            f"Could not download UCI dataset {DATASET_ID}: {exc}. Check the "
            "network connection, or place a cached copy at "
            f"{DEFAULT_CACHE_PATH} (or set {CACHE_ENV_VAR})."
        ) from exc
    X = dataset.data.features.copy()
    y = dataset.data.targets.iloc[:, 0].copy()
    return X, y


def _read_cache(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Read features and target from a cached CSV file."""
    frame = pd.read_csv(path)
    if frame.shape[1] < 2:
        raise ValueError(f"Cached dataset {path} has fewer than 2 columns.")
    # The target is always stored as the last column.
    return frame.iloc[:, :-1].copy(), frame.iloc[:, -1].copy()


def _write_cache(path: Path, X: pd.DataFrame, y: pd.Series) -> None:
    """Write features and target to a CSV file, target last."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.concat([X, y], axis=1).to_csv(path, index=False)
    except OSError as exc:
        # A read-only location must not prevent the analysis from running.
        _LOG.warning("Could not write dataset cache %s: %s", path, exc)


def load_housing_data(
    cache_path: str | os.PathLike | None = None,
    *,
    use_cache: bool = True,
    missing_strategy: str = "error",
    duplicate_strategy: str = "keep",
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Load, preprocess, and validate the UCI Real Estate Valuation dataset.

    The first call downloads the dataset and stores a CSV copy; later calls
    read the copy, so tests and notebooks do not depend on the UCI server.
    The defaults keep all 414 rows unchanged.

    :param cache_path: CSV cache file; defaults to `HOUSING_DATA_CACHE` or
        `DEFAULT_CACHE_PATH`
    :param use_cache: read and write the cache; False always downloads
    :param missing_strategy: passed to `preprocess_housing_data()`
    :param duplicate_strategy: passed to `preprocess_housing_data()`
    :return: features `X` (without the `No` identifier) and target `y`
    :raises RuntimeError: if the dataset cannot be downloaded and no cache
        exists
    """
    path = _resolve_cache_path(cache_path) if use_cache else None
    if path is not None and path.is_file():
        _LOG.info("Loading housing data from cache %s", path)
        X, y = _read_cache(path)
    else:
        _LOG.info("Downloading UCI dataset %s", DATASET_ID)
        X, y = _download_housing_data()
        # Remove transaction identifier if present.
        X = X.drop(columns=["No"], errors="ignore")
        if path is not None:
            _write_cache(path, X, y)
    # Remove transaction identifier if present (e.g., in an older cache).
    X = X.drop(columns=["No"], errors="ignore")

    X, y = preprocess_housing_data(
        X,
        y,
        missing_strategy=missing_strategy,
        duplicate_strategy=duplicate_strategy,
    )
    validate_housing_data(X, y)

    return X, y


if __name__ == "__main__":
    features, target = load_housing_data()

    report = validate_housing_data(features, target)

    print("Dataset loaded and validated successfully!")
    print(f"Rows: {report['rows']}")
    print(f"Features: {report['features']}")
    print(f"Target: {report['target']}")
    print(f"Missing values: {report['missing_values']}")
    print(f"Duplicates: {report['duplicates']}")
