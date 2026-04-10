from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from tensorflow.keras import Sequential
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import set_random_seed

from backend.data_loader import (
    LinearRegressionDataset,
    LSTMDataset,
    build_forecast_dates,
    clean_stock_data,
    fetch_stock_history,
    fetch_ticker_profile,
    prepare_linear_regression_dataset,
    prepare_lstm_dataset,
    serialize_candlestick_data,
)
from backend.sentiment import get_stock_sentiment

LOGGER = logging.getLogger(__name__)


def _directional_accuracy(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Measure whether the predicted direction of movement matches the actual one."""
    if len(actual) < 2 or len(predicted) < 2:
        return 0.0

    actual_direction = np.sign(np.diff(actual))
    predicted_direction = np.sign(np.diff(predicted))
    return float(np.mean(actual_direction == predicted_direction) * 100.0)


class StockPredictor:
    """Train, cache, load, evaluate, and serve stock forecasting models."""

    def __init__(self, models_dir: str | Path, lookback: int = 60) -> None:
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.lookback = lookback
        set_random_seed(42)

    def _artifact_paths(self, ticker: str) -> dict[str, Path]:
        return {
            "linear": self.models_dir / f"{ticker}_linear.joblib",
            "lstm": self.models_dir / f"{ticker}_lstm.h5",
            "metadata": self.models_dir / f"{ticker}_metadata.joblib",
        }

    def _build_lstm_model(self, input_shape: tuple[int, int]) -> Sequential:
        """Create the main LSTM architecture used for time-series forecasting."""
        model = Sequential(
            [
                LSTM(64, return_sequences=True, input_shape=input_shape),
                Dropout(0.2),
                LSTM(32),
                Dropout(0.2),
                Dense(16, activation="relu"),
                Dense(1),
            ]
        )
        model.compile(optimizer=Adam(learning_rate=0.001), loss="mse", metrics=["mae"])
        return model

    def _train_linear_model(self, dataset: LinearRegressionDataset) -> Pipeline:
        """Train the baseline regression model with feature scaling."""
        model = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("regressor", LinearRegression()),
            ]
        )
        model.fit(dataset.train_features, dataset.train_targets)
        return model

    def _train_lstm_model(self, dataset: LSTMDataset) -> Sequential:
        """Train the sequence model with conservative callbacks for stability."""
        model = self._build_lstm_model((dataset.train_sequences.shape[1], dataset.train_sequences.shape[2]))

        callbacks = [
            EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
            ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5),
        ]

        validation_split = 0.1 if len(dataset.train_sequences) >= 40 else 0.0
        fit_kwargs: dict[str, Any] = {
            "x": dataset.train_sequences,
            "y": dataset.train_targets,
            "epochs": 25,
            "batch_size": 32,
            "verbose": 0,
            "shuffle": False,
        }

        if validation_split > 0:
            fit_kwargs["validation_split"] = validation_split
            fit_kwargs["callbacks"] = callbacks

        model.fit(**fit_kwargs)
        return model

    def _evaluate_linear_model(self, model: Pipeline, dataset: LinearRegressionDataset) -> dict[str, Any]:
        """Evaluate the baseline model and prepare chart-friendly arrays."""
        predicted = model.predict(dataset.test_features)
        actual = dataset.test_targets

        return {
            "rmse": round(float(mean_squared_error(actual, predicted, squared=False)), 4),
            "mae": round(float(mean_absolute_error(actual, predicted)), 4),
            "directional_accuracy": round(_directional_accuracy(actual, predicted), 2),
            "dates": dataset.test_dates,
            "actual": np.round(actual, 4).tolist(),
            "predicted": np.round(predicted, 4).tolist(),
        }

    def _evaluate_lstm_model(self, model: Sequential, dataset: LSTMDataset) -> dict[str, Any]:
        """Evaluate the LSTM model using inverse-transformed prices."""
        predicted_scaled = model.predict(dataset.test_sequences, verbose=0)
        actual_scaled = dataset.test_targets.reshape(-1, 1)

        predicted = dataset.scaler.inverse_transform(predicted_scaled).reshape(-1)
        actual = dataset.scaler.inverse_transform(actual_scaled).reshape(-1)

        return {
            "rmse": round(float(mean_squared_error(actual, predicted, squared=False)), 4),
            "mae": round(float(mean_absolute_error(actual, predicted)), 4),
            "directional_accuracy": round(_directional_accuracy(actual, predicted), 2),
            "dates": dataset.test_dates,
            "actual": np.round(actual, 4).tolist(),
            "predicted": np.round(predicted, 4).tolist(),
        }

    def _forecast_future_prices(self, model: Sequential, dataset: LSTMDataset, last_date: pd.Timestamp, days: int) -> dict[str, Any]:
        """Roll the LSTM forward recursively to produce a short forecast horizon."""
        rolling_window = dataset.latest_window.reshape(self.lookback, 1).copy()
        scaled_predictions: list[float] = []

        for _ in range(days):
            next_scaled = float(model.predict(rolling_window.reshape(1, self.lookback, 1), verbose=0)[0, 0])
            scaled_predictions.append(next_scaled)
            rolling_window = np.vstack([rolling_window[1:], [[next_scaled]]])

        predicted_prices = dataset.scaler.inverse_transform(np.array(scaled_predictions).reshape(-1, 1)).reshape(-1)
        return {
            "dates": build_forecast_dates(last_date, days),
            "predicted_close": np.round(predicted_prices, 4).tolist(),
        }

    def _load_models(self, ticker: str) -> tuple[Pipeline, Sequential, dict[str, Any]]:
        """Load persisted artifacts if they exist."""
        paths = self._artifact_paths(ticker)
        linear_model = joblib.load(paths["linear"])
        lstm_model = load_model(paths["lstm"])
        metadata = joblib.load(paths["metadata"])
        return linear_model, lstm_model, metadata

    def _save_models(self, ticker: str, linear_model: Pipeline, lstm_model: Sequential, metadata: dict[str, Any]) -> None:
        """Persist trained models and metadata for future reuse."""
        paths = self._artifact_paths(ticker)
        joblib.dump(linear_model, paths["linear"])
        lstm_model.save(paths["lstm"], include_optimizer=True)
        joblib.dump(metadata, paths["metadata"])

    def _should_retrain(self, metadata: dict[str, Any] | None, latest_date: str) -> bool:
        """Decide whether cached artifacts are stale."""
        if metadata is None:
            return True

        return bool(
            metadata.get("lookback") != self.lookback
            or metadata.get("trained_until") != latest_date
        )

    def _train_or_load_models(
        self,
        ticker: str,
        linear_dataset: LinearRegressionDataset,
        lstm_dataset: LSTMDataset,
        latest_date: pd.Timestamp,
        refresh: bool = False,
    ) -> tuple[Pipeline, Sequential, dict[str, Any]]:
        """Load fresh models from disk or train them on demand if needed."""
        latest_date_str = latest_date.strftime("%Y-%m-%d")
        metadata: dict[str, Any] | None = None

        paths = self._artifact_paths(ticker)
        artifacts_exist = all(path.exists() for path in paths.values())

        if artifacts_exist and not refresh:
            try:
                linear_model, lstm_model, metadata = self._load_models(ticker)
                if not self._should_retrain(metadata, latest_date_str):
                    LOGGER.info("Loaded cached models for %s", ticker)
                    return linear_model, lstm_model, metadata
            except Exception as exc:
                LOGGER.warning("Unable to load cached artifacts for %s: %s", ticker, exc)

        LOGGER.info("Training fresh models for %s", ticker)
        linear_model = self._train_linear_model(linear_dataset)
        lstm_model = self._train_lstm_model(lstm_dataset)
        metadata = {
            "ticker": ticker,
            "lookback": self.lookback,
            "trained_until": latest_date_str,
            "trained_at": datetime.now(timezone.utc).isoformat(),
        }
        self._save_models(ticker, linear_model, lstm_model, metadata)
        return linear_model, lstm_model, metadata

    def generate_report(
        self,
        ticker: str,
        period: str = "10y",
        interval: str = "1d",
        forecast_days: int = 7,
        refresh: bool = False,
    ) -> dict[str, Any]:
        """Create the complete response payload consumed by the frontend."""
        history = clean_stock_data(fetch_stock_history(ticker, period=period, interval=interval))
        linear_dataset = prepare_linear_regression_dataset(history)
        lstm_dataset = prepare_lstm_dataset(history, lookback=self.lookback)
        linear_model, lstm_model, metadata = self._train_or_load_models(
            ticker=ticker,
            linear_dataset=linear_dataset,
            lstm_dataset=lstm_dataset,
            latest_date=history.index[-1],
            refresh=refresh,
        )

        linear_metrics = self._evaluate_linear_model(linear_model, linear_dataset)
        lstm_metrics = self._evaluate_lstm_model(lstm_model, lstm_dataset)

        next_day_scaled = lstm_model.predict(lstm_dataset.latest_window.reshape(1, self.lookback, 1), verbose=0)
        next_day_prediction = float(lstm_dataset.scaler.inverse_transform(next_day_scaled)[0, 0])
        baseline_prediction = float(linear_model.predict(linear_dataset.latest_features)[0])

        latest_close = float(history["Close"].iloc[-1])
        move_amount = next_day_prediction - latest_close
        move_percent = (move_amount / latest_close) * 100 if latest_close else 0.0

        forecast = self._forecast_future_prices(lstm_model, lstm_dataset, history.index[-1], max(1, forecast_days))
        profile = fetch_ticker_profile(ticker)
        sentiment = get_stock_sentiment(ticker)

        return {
            "ticker": ticker,
            "profile": profile,
            "history_period": period,
            "interval": interval,
            "latest_market_date": history.index[-1].strftime("%Y-%m-%d"),
            "latest_close": round(latest_close, 4),
            "baseline_prediction": round(baseline_prediction, 4),
            "next_day_prediction": round(next_day_prediction, 4),
            "trend": "Up" if next_day_prediction > latest_close else "Down" if next_day_prediction < latest_close else "Flat",
            "predicted_move": {
                "absolute": round(move_amount, 4),
                "percent": round(move_percent, 2),
            },
            "forecast": forecast,
            "metrics": {
                "linear_regression": {
                    "rmse": linear_metrics["rmse"],
                    "mae": linear_metrics["mae"],
                    "directional_accuracy": linear_metrics["directional_accuracy"],
                },
                "lstm": {
                    "rmse": lstm_metrics["rmse"],
                    "mae": lstm_metrics["mae"],
                    "directional_accuracy": lstm_metrics["directional_accuracy"],
                },
            },
            "charts": {
                "prediction": {
                    "lstm": {
                        "dates": lstm_metrics["dates"],
                        "actual": lstm_metrics["actual"],
                        "predicted": lstm_metrics["predicted"],
                    },
                    "linear_regression": {
                        "dates": linear_metrics["dates"],
                        "actual": linear_metrics["actual"],
                        "predicted": linear_metrics["predicted"],
                    },
                },
                "candlestick": serialize_candlestick_data(history),
                "forecast": forecast,
            },
            "sentiment": sentiment,
            "model_artifacts": {
                "linear_regression": str(self._artifact_paths(ticker)["linear"]),
                "lstm": str(self._artifact_paths(ticker)["lstm"]),
                "metadata": metadata,
            },
        }
