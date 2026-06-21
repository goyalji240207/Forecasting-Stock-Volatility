from __future__ import annotations

from pathlib import Path

import pandas as pd
import yfinance as yf


def load_stock_data(
    ticker: str | None = None,
    start: str | None = None,
    end: str | None = None,
    csv_path: str | Path | None = None,
) -> pd.DataFrame:
    """Load OHLCV stock data from a CSV file or Yahoo Finance."""
    if csv_path:
        df = pd.read_csv(csv_path)
        if "Date" in df.columns:
            df["Date"] = pd.to_datetime(df["Date"])
            df = df.set_index("Date")
        df.index = pd.to_datetime(df.index)
        return _normalize_columns(df)

    if not ticker:
        raise ValueError("Provide either --ticker or --csv.")

    df = yf.download(ticker, start=start, end=end, auto_adjust=False, progress=False)
    if df.empty:
        raise ValueError(f"No data returned for ticker {ticker!r}.")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    return _normalize_columns(df)


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(col).strip() for col in df.columns]

    required = {"Close", "Volume"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df
