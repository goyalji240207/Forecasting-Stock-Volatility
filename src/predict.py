from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from keras.models import load_model

from src.config import LOOKBACK_DAYS, OUTPUT_DIR
from src.data_loader import load_stock_data
from src.features import (
    FEATURE_COLUMNS,
    build_model_frame,
    scale_sequences_with_existing_scaler,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict latest stock volatility.")
    parser.add_argument("--ticker", default="AAPL", help="Ticker symbol for Yahoo Finance.")
    parser.add_argument("--start", default="2015-01-01", help="Start date for Yahoo Finance.")
    parser.add_argument("--end", default=None, help="End date for Yahoo Finance.")
    parser.add_argument("--csv", default=None, help="Optional local CSV path.")
    parser.add_argument("--model", default=OUTPUT_DIR / "lstm_volatility_model.keras")
    parser.add_argument("--scaler", default=OUTPUT_DIR / "feature_scaler.joblib")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_path = Path(args.model)
    scaler_path = Path(args.scaler)

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}. Train the model first.")
    if not scaler_path.exists():
        raise FileNotFoundError(f"Scaler not found: {scaler_path}. Train the model first.")

    raw = load_stock_data(
        ticker=args.ticker,
        start=args.start,
        end=args.end,
        csv_path=args.csv,
    )
    frame = build_model_frame(raw, window=LOOKBACK_DAYS, include_target=False)

    if len(frame) < LOOKBACK_DAYS:
        raise ValueError("Not enough data to create the latest prediction window.")

    latest_window = frame[FEATURE_COLUMNS].tail(LOOKBACK_DAYS).to_numpy(dtype="float32")
    x = np.expand_dims(latest_window, axis=0)
    scaler = joblib.load(scaler_path)
    x_scaled = scale_sequences_with_existing_scaler(x, scaler)

    model = load_model(model_path)
    forecast = float(model.predict(x_scaled, verbose=0).reshape(-1)[0])

    result = pd.DataFrame(
        [
            {
                "ticker": args.ticker if not args.csv else "CSV",
                "last_data_date": frame.index[-1],
                "forecast_for": "next trading day",
                "predicted_annualized_volatility": forecast,
                "predicted_annualized_volatility_percent": forecast * 100,
            }
        ]
    )
    output_path = OUTPUT_DIR / "latest_prediction.csv"
    result.to_csv(output_path, index=False)

    print("Latest volatility forecast")
    print(result.to_string(index=False))
    print(f"Saved prediction to {output_path}")


if __name__ == "__main__":
    main()
