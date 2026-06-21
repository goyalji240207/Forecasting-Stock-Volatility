from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.config import LOOKBACK_DAYS, TRADING_DAYS


FEATURE_COLUMNS = ["log_return", "squared_return", "volume_change", "rolling_volatility"]
TARGET_COLUMN = "target_volatility"


def build_feature_frame(df: pd.DataFrame, window: int = LOOKBACK_DAYS) -> pd.DataFrame:
    """Create the feature set described in the project PDF."""
    return build_model_frame(df, window=window, include_target=True)


def build_model_frame(
    df: pd.DataFrame,
    window: int = LOOKBACK_DAYS,
    include_target: bool = True,
) -> pd.DataFrame:
    """Create feature data, optionally including the next-day volatility target."""
    features = df.copy()
    features["log_return"] = np.log(features["Close"] / features["Close"].shift(1))
    features["squared_return"] = features["log_return"] ** 2
    features["volume_change"] = features["Volume"].pct_change()
    features["rolling_volatility"] = (
        features["log_return"].rolling(window).std() * np.sqrt(TRADING_DAYS)
    )
    if include_target:
        features[TARGET_COLUMN] = features["rolling_volatility"].shift(-1)
    return features.replace([np.inf, -np.inf], np.nan).dropna()


def scale_sequences_with_existing_scaler(
    x: np.ndarray,
    scaler: StandardScaler,
) -> np.ndarray:
    """Transform LSTM sequences using an already fitted scaler."""
    n_samples, lookback, n_features = x.shape
    x_2d = x.reshape(-1, n_features)
    return scaler.transform(x_2d).reshape(n_samples, lookback, n_features)


def make_sequences(
    frame: pd.DataFrame,
    lookback: int = LOOKBACK_DAYS,
    feature_columns: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    """Convert a 2D feature frame into 3D LSTM tensors."""
    cols = feature_columns or FEATURE_COLUMNS
    values = frame[cols].to_numpy(dtype="float32")
    targets = frame[TARGET_COLUMN].to_numpy(dtype="float32")
    dates = frame.index

    x, y, y_dates = [], [], []
    for idx in range(lookback, len(frame)):
        x.append(values[idx - lookback : idx])
        y.append(targets[idx])
        y_dates.append(dates[idx])

    return np.asarray(x), np.asarray(y), pd.DatetimeIndex(y_dates)


def train_test_split_time_series(
    x: np.ndarray,
    y: np.ndarray,
    dates: pd.DatetimeIndex,
    test_size: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.DatetimeIndex, pd.DatetimeIndex]:
    split_idx = int(len(x) * (1 - test_size))
    return (
        x[:split_idx],
        x[split_idx:],
        y[:split_idx],
        y[split_idx:],
        dates[:split_idx],
        dates[split_idx:],
    )


def scale_sequences(
    x_train: np.ndarray,
    x_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, StandardScaler]:
    """Fit a scaler on the training period only, then transform both sets."""
    scaler = StandardScaler()
    n_train, lookback, n_features = x_train.shape
    n_test = x_test.shape[0]

    train_2d = x_train.reshape(-1, n_features)
    test_2d = x_test.reshape(-1, n_features)

    x_train_scaled = scaler.fit_transform(train_2d).reshape(n_train, lookback, n_features)
    x_test_scaled = scaler.transform(test_2d).reshape(n_test, lookback, n_features)
    return x_train_scaled, x_test_scaled, scaler
