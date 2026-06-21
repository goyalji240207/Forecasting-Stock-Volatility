from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import TRADING_DAYS


def garch_forecast_series(
    feature_frame: pd.DataFrame,
    forecast_dates: pd.DatetimeIndex,
    min_train_size: int = 252,
) -> pd.Series:
    """Create a simple rolling GARCH(1, 1) one-step volatility forecast."""
    try:
        from arch import arch_model
    except ImportError as exc:
        raise RuntimeError("Install the 'arch' package to run the GARCH baseline.") from exc

    returns = feature_frame["log_return"] * 100
    forecasts: list[float] = []

    for date in forecast_dates:
        train = returns.loc[:date].iloc[:-1].dropna()
        if len(train) < min_train_size:
            forecasts.append(np.nan)
            continue

        model = arch_model(train, mean="Zero", vol="GARCH", p=1, q=1, rescale=False)
        fitted = model.fit(disp="off")
        variance = fitted.forecast(horizon=1).variance.iloc[-1, 0]
        annualized_vol = np.sqrt(variance) / 100 * np.sqrt(TRADING_DAYS)
        forecasts.append(float(annualized_vol))

    return pd.Series(forecasts, index=forecast_dates, name="garch_volatility")
