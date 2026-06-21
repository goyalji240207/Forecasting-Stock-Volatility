# Methodology

This project follows the workflow from the PDF presentation.

## 1. Data

The pipeline uses daily stock prices and volume. It can download data from Yahoo
Finance or read a local CSV file.

## 2. Feature engineering

The model converts raw prices into stationary and volatility-related features:

- Log return: `log(Close_t / Close_t-1)`
- Squared return: proxy for return magnitude
- Volume change: proxy for trading activity
- Rolling volatility: 21-day standard deviation of log returns, annualized by
  `sqrt(252)`

The target is the next day's annualized 21-day rolling volatility.

## 3. Sequence creation

The feature frame is converted into LSTM-ready tensors:

```text
(samples, 21 days, 4 features)
```

Each sample uses the previous 21 trading days to forecast next-day volatility.

## 4. Model

The model is a stacked LSTM:

- LSTM with 64 units
- Dropout
- LSTM with 32 units
- Dropout
- Dense regression head

The model is trained with MSE loss and evaluated using RMSE, MAE, and R-squared.

## 5. Comparison

The optional GARCH(1, 1) baseline provides a traditional finance comparison.
The expected behavior is similar to the PDF: GARCH is smoother and mean-reverting,
while the LSTM can adapt better to nonlinear volatility spikes.
