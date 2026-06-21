# Forecasting Stock Volatility

This project builds a pipeline for forecasting stock volatility with a stacked
LSTM model.

## Project idea

The PDF focuses on:

- Daily log returns
- 21-day rolling historical volatility
- Feature engineering from price and volume
- Sliding-window tensors with 21 days of history
- A two-layer stacked LSTM with regularization
- Evaluation using RMSE, MAE, and R-squared
- Optional comparison with GARCH(1, 1)

## Folder structure

```text
.
├── data/                  # Raw and processed stock data
├── notebooks/             # Optional exploration notebooks
├── outputs/               # Trained model, plots, metrics, predictions
├── reports/               # Project notes and methodology
├── src/                   # Python source code
├── Forecasting Stock Volatility.pdf
├── requirements.txt
└── README.md
```

## Setup

Python 3.11 or 3.12 is recommended for the deep learning dependencies. If
TensorFlow does not install on your current Python version, create the virtual
environment with one of those versions.

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run the project

Train the LSTM using Yahoo Finance data:

```powershell
python -m src.train --ticker AAPL --start 2015-01-01 --end 2025-01-01
```

For a faster run without GARCH comparison:

```powershell
python -m src.train --ticker AAPL --start 2015-01-01 --skip-garch
```

Run with a different stock:

```powershell
python -m src.train --ticker MSFT --start 2015-01-01 --end 2025-01-01
```

Use a local CSV instead of downloading data:

```powershell
python -m src.train --csv data/my_stock.csv
```

The CSV should contain at least these columns:

- `Date`
- `Close`
- `Volume`

Yahoo Finance exports with `Open`, `High`, `Low`, `Close`, `Adj Close`, and
`Volume` also work.

## Predict latest volatility

After training, use the saved model and scaler to forecast the next trading day's
volatility:

```powershell
python -m src.predict --ticker AAPL --start 2015-01-01
```

## Outputs

After training, the project writes:

- `outputs/lstm_volatility_model.keras`
- `outputs/feature_scaler.joblib`
- `outputs/model_metadata.json`
- `outputs/metrics.json`
- `outputs/predictions.csv`
- `outputs/latest_prediction.csv`
- `outputs/volatility_forecast.png`
- `outputs/training_loss.png`

## Notes

The model forecasts next-day annualized 21-day rolling volatility from a 21-day
lookback window. It uses the PDF's feature set:

- Log return
- Squared return
- Volume change
- Rolling volatility

GARCH comparison is optional because it requires the `arch` package. If installed,
the training script will attempt to produce `outputs/garch_comparison.png`.
