from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_forecast(results: pd.DataFrame, path: str | Path) -> None:
    plt.figure(figsize=(12, 6))
    plt.plot(results["Date"], results["actual_volatility"], label="Actual volatility")
    plt.plot(results["Date"], results["predicted_volatility"], label="LSTM forecast")
    plt.title("Forecasting Stock Volatility")
    plt.xlabel("Date")
    plt.ylabel("Annualized volatility")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_training_loss(history, path: str | Path) -> None:
    plt.figure(figsize=(10, 5))
    plt.plot(history.history["loss"], label="Training loss")
    if "val_loss" in history.history:
        plt.plot(history.history["val_loss"], label="Validation loss")
    plt.title("LSTM Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_garch_comparison(results: pd.DataFrame, path: str | Path) -> None:
    plt.figure(figsize=(12, 6))
    plt.plot(results["Date"], results["actual_volatility"], label="Actual volatility")
    plt.plot(results["Date"], results["predicted_volatility"], label="LSTM forecast")
    plt.plot(results["Date"], results["garch_volatility"], label="GARCH forecast")
    plt.title("LSTM vs GARCH Volatility Forecast")
    plt.xlabel("Date")
    plt.ylabel("Annualized volatility")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
