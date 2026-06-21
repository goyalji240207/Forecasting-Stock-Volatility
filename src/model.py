from __future__ import annotations

from keras import Sequential
from keras.layers import Dense, Dropout, Input, LSTM
from keras.optimizers import Adam


def build_lstm_model(input_shape: tuple[int, int]) -> Sequential:
    """Build a two-layer stacked LSTM for volatility forecasting."""
    model = Sequential(
        [
            Input(shape=input_shape),
            LSTM(64, return_sequences=True),
            Dropout(0.2),
            LSTM(32),
            Dropout(0.2),
            Dense(16, activation="relu"),
            Dense(1),
        ]
    )
    model.compile(optimizer=Adam(learning_rate=0.001), loss="mse", metrics=["mae"])
    return model
