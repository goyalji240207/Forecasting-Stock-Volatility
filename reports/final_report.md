# Forecasting Stock Volatility Using LSTM

## Introduction

Stock volatility measures how much a stock price fluctuates over time. It is an
important risk indicator for traders and investors because high volatility means
larger uncertainty and potentially larger price movements. This project builds an
end-to-end deep learning pipeline to forecast next-day stock volatility from
historical price and volume data.

## Objective

The objective is to use the previous 21 trading days of stock behavior to predict
the next day's annualized rolling volatility. The project follows the supplied
presentation's workflow: calculate log returns, estimate rolling volatility,
convert the data into time-series tensors, train a stacked LSTM model, and
evaluate the forecast.

## Dataset

The project uses daily stock market data from Yahoo Finance through the
`yfinance` package. The default experiment uses Apple Inc. (`AAPL`) from
`2015-01-01`. The pipeline can also train on any CSV file containing at least
`Date`, `Close`, and `Volume` columns.

## Feature Engineering

The model uses four features:

- `log_return`: log of today's close divided by yesterday's close
- `squared_return`: squared log return, used as a proxy for return magnitude
- `volume_change`: percentage change in trading volume
- `rolling_volatility`: 21-day rolling standard deviation of log returns,
  annualized with `sqrt(252)`

The target variable is the next day's 21-day annualized rolling volatility.

## Model Architecture

The forecasting model is a stacked LSTM network:

- Input layer with shape `(21, 4)`
- LSTM layer with 64 units
- Dropout regularization
- LSTM layer with 32 units
- Dropout regularization
- Dense hidden layer
- Dense output layer for volatility regression

LSTM is suitable because volatility forecasting is a time-series problem. The
model can learn patterns across a rolling 21-day sequence instead of treating
each day independently.

## Evaluation

The model is evaluated on a chronological test split using:

- Root Mean Squared Error (RMSE)
- Mean Absolute Error (MAE)
- R-squared score

Latest recorded result:

```text
RMSE: 0.0339
MAE:  0.0226
R2:   0.9143
```

The high R-squared score shows that the LSTM captures most of the variation in
the test-period volatility series.

## Outputs

Training produces:

- `outputs/lstm_volatility_model.keras`
- `outputs/feature_scaler.joblib`
- `outputs/model_metadata.json`
- `outputs/metrics.json`
- `outputs/predictions.csv`
- `outputs/volatility_forecast.png`
- `outputs/training_loss.png`

The prediction script produces:

- `outputs/latest_prediction.csv`

## Limitations

The model only uses historical price and volume. It does not include news,
macroeconomic events, interest rates, earnings announcements, or market-wide
sentiment. Financial markets are also non-stationary, so the model should be
retrained periodically when market behavior changes.

## Conclusion

The project successfully implements a complete volatility forecasting pipeline
using feature engineering, sliding-window sequence creation, and a stacked LSTM
model. The trained model produces strong test performance and can now be reused
for latest-day volatility prediction through the saved model and scaler.
