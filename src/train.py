from __future__ import annotations

import argparse
import json

import joblib
import numpy as np
import pandas as pd
from keras.callbacks import EarlyStopping

from src.config import DEFAULT_TEST_SIZE, LOOKBACK_DAYS, OUTPUT_DIR, RANDOM_SEED
from src.data_loader import load_stock_data
from src.evaluation import regression_metrics, save_metrics
from src.features import (
    FEATURE_COLUMNS,
    build_feature_frame,
    make_sequences,
    scale_sequences,
    train_test_split_time_series,
)
from src.garch_baseline import garch_forecast_series
from src.model import build_lstm_model
from src.plotting import plot_forecast, plot_garch_comparison, plot_training_loss


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an LSTM volatility forecaster.")
    parser.add_argument("--ticker", default="AAPL", help="Ticker symbol for Yahoo Finance.")
    parser.add_argument("--start", default="2015-01-01", help="Start date for Yahoo Finance.")
    parser.add_argument("--end", default=None, help="End date for Yahoo Finance.")
    parser.add_argument("--csv", default=None, help="Optional local CSV path.")
    parser.add_argument("--epochs", type=int, default=40, help="Maximum training epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Training batch size.")
    parser.add_argument("--test-size", type=float, default=DEFAULT_TEST_SIZE)
    parser.add_argument("--skip-garch", action="store_true", help="Skip GARCH comparison.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    np.random.seed(RANDOM_SEED)
    OUTPUT_DIR.mkdir(exist_ok=True)

    raw = load_stock_data(
        ticker=args.ticker,
        start=args.start,
        end=args.end,
        csv_path=args.csv,
    )
    feature_frame = build_feature_frame(raw, window=LOOKBACK_DAYS)
    x, y, dates = make_sequences(feature_frame, lookback=LOOKBACK_DAYS)

    if len(x) < 100:
        raise ValueError("Not enough observations after feature engineering.")

    x_train, x_test, y_train, y_test, _, test_dates = train_test_split_time_series(
        x, y, dates, args.test_size
    )
    x_train, x_test, scaler = scale_sequences(x_train, x_test)

    model = build_lstm_model(input_shape=(x_train.shape[1], x_train.shape[2]))
    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=8,
        restore_best_weights=True,
    )

    history = model.fit(
        x_train,
        y_train,
        validation_split=0.15,
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=[early_stop],
        verbose=1,
        shuffle=False,
    )

    predictions = model.predict(x_test).reshape(-1)
    metrics = regression_metrics(y_test, predictions)

    results = pd.DataFrame(
        {
            "Date": test_dates,
            "actual_volatility": y_test,
            "predicted_volatility": predictions,
        }
    )

    if not args.skip_garch:
        try:
            garch = garch_forecast_series(feature_frame, test_dates)
            results["garch_volatility"] = garch.to_numpy()
            plot_garch_comparison(results.dropna(), OUTPUT_DIR / "garch_comparison.png")
        except Exception as exc:
            print(f"Skipping GARCH comparison: {exc}")

    model.save(OUTPUT_DIR / "lstm_volatility_model.keras")
    joblib.dump(scaler, OUTPUT_DIR / "feature_scaler.joblib")
    save_metrics(metrics, OUTPUT_DIR / "metrics.json")
    (OUTPUT_DIR / "model_metadata.json").write_text(
        json.dumps(
            {
                "ticker": args.ticker if not args.csv else None,
                "csv": args.csv,
                "start": args.start,
                "end": args.end,
                "lookback_days": LOOKBACK_DAYS,
                "feature_columns": FEATURE_COLUMNS,
                "target": "next_day_annualized_rolling_volatility",
                "metrics": metrics,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    results.to_csv(OUTPUT_DIR / "predictions.csv", index=False)
    plot_forecast(results, OUTPUT_DIR / "volatility_forecast.png")
    plot_training_loss(history, OUTPUT_DIR / "training_loss.png")

    print("Training complete.")
    print(metrics)


if __name__ == "__main__":
    main()
