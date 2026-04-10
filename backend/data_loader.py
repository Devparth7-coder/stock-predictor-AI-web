from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf
from pandas.tseries.offsets import BDay
from sklearn.preprocessing import MinMaxScaler

LOGGER = logging.getLogger(__name__)

EXPECTED_COLUMNS = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
TICKER_PATTERN = re.compile(r"^[A-Z0-9.\-]{1,10}$")


@dataclass
class LinearRegressionDataset:
    feature_columns: list[str]
    train_features: np.ndarray
    test_features: np.ndarray
    train_targets: np.ndarray
    test_targets: np.ndarray
    test_dates: list[str]
    latest_features: np.ndarray


@dataclass
class LSTMDataset:
    scaler: MinMaxScaler
    train_sequences: np.ndarray
    test_sequences: np.ndarray
    train_targets: np.ndarray
    test_targets: np.ndarray
    test_dates: list[str]
    latest_window: np.ndarray
    latest_close: float


def normalize_ticker(ticker: str) -> str:
    """Validate and normalize a ticker symbol before it hits the model layer."""
    normalized = (ticker or "").strip().upper()
    if not normalized:
        raise ValueError("Ticker is required.")
    if not TICKER_PATTERN.fullmatch(normalized):
        raise ValueError("Ticker format is invalid. Use values like AAPL, TSLA, or BRK-B.")
    return normalized


def parse_tickers(raw_tickers: str | list[str]) -> list[str]:
    """Turn a comma-separated string into a de-duplicated, validated ticker list."""
    if isinstance(raw_tickers, list):
        candidates = raw_tickers
    else:
        candidates = [item.strip() for item in str(raw_tickers or "").split(",")]

    unique_tickers: list[str] = []
    for ticker in candidates:
        if not ticker:
            continue
        normalized = normalize_ticker(ticker)
        if normalized not in unique_tickers:
            unique_tickers.append(normalized)

    if not unique_tickers:
        raise ValueError("At least one valid ticker is required.")

    return unique_tickers


def fetch_stock_history(ticker: str, period: str = "10y", interval: str = "1d") -> pd.DataFrame:
    """Download historical OHLCV data for a single ticker from Yahoo Finance."""
    normalized_ticker = normalize_ticker(ticker)
    LOGGER.info("Fetching history for %s with period=%s interval=%s", normalized_ticker, period, interval)

    history = yf.download(
        normalized_ticker,
        period=period,
        interval=interval,
        auto_adjust=False,
        progress=False,
        threads=False,
    )

    if history.empty:
        raise ValueError(f"No historical market data was returned for ticker '{normalized_ticker}'.")

    if isinstance(history.columns, pd.MultiIndex):
        history.columns = history.columns.get_level_values(0)

    missing_columns = [column for column in EXPECTED_COLUMNS if column not in history.columns]
    for column in missing_columns:
        if column == "Adj Close" and "Close" in history.columns:
            history[column] = history["Close"]
        elif column == "Volume":
            history[column] = 0.0
        else:
            history[column] = np.nan

    history = history[EXPECTED_COLUMNS].copy()

    parsed_index = pd.to_datetime(history.index)
    if getattr(parsed_index, "tz", None) is not None:
        parsed_index = parsed_index.tz_localize(None)

    history.index = parsed_index
    history.index.name = "Date"
    return history


def clean_stock_data(history: pd.DataFrame) -> pd.DataFrame:
    """Clean common market data issues before feature engineering or model training."""
    if history.empty:
        raise ValueError("Historical data is empty after download.")

    cleaned = history.copy().sort_index()
    cleaned = cleaned[~cleaned.index.duplicated(keep="last")]
    cleaned = cleaned.replace([np.inf, -np.inf], np.nan)

    numeric_columns = cleaned.select_dtypes(include=[np.number]).columns
    cleaned[numeric_columns] = cleaned[numeric_columns].ffill().bfill()

    if "Volume" in cleaned.columns:
        cleaned["Volume"] = cleaned["Volume"].clip(lower=0)

    if "Adj Close" in cleaned.columns:
        cleaned["Adj Close"] = cleaned["Adj Close"].fillna(cleaned["Close"])

    cleaned = cleaned.dropna(subset=["Open", "High", "Low", "Close", "Volume"])
    if len(cleaned) < 180:
        raise ValueError("Not enough clean rows were available. Try a ticker with more history.")

    return cleaned


def prepare_linear_regression_dataset(history: pd.DataFrame, split_ratio: float = 0.8) -> LinearRegressionDataset:
    """Build a baseline supervised learning dataset using engineered tabular features."""
    enriched = history.copy()
    enriched["return_1d"] = enriched["Close"].pct_change()
    enriched["ma_7"] = enriched["Close"].rolling(window=7).mean()
    enriched["ma_21"] = enriched["Close"].rolling(window=21).mean()
    enriched["volatility_7"] = enriched["Close"].rolling(window=7).std()
    enriched["price_range"] = enriched["High"] - enriched["Low"]
    enriched["volume_change"] = enriched["Volume"].pct_change()

    feature_columns = [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
        "return_1d",
        "ma_7",
        "ma_21",
        "volatility_7",
        "price_range",
        "volume_change",
    ]

    latest_features_frame = enriched[feature_columns].replace([np.inf, -np.inf], np.nan).dropna()
    if latest_features_frame.empty:
        raise ValueError("Unable to create the latest feature row for the linear regression model.")

    latest_features = latest_features_frame.iloc[[-1]].to_numpy(dtype=np.float64)

    supervised = enriched.copy()
    supervised["target_close"] = supervised["Close"].shift(-1)
    supervised = supervised.replace([np.inf, -np.inf], np.nan).dropna(subset=feature_columns + ["target_close"])

    if len(supervised) < 40:
        raise ValueError("Not enough rows remain to train the baseline regression model.")

    split_index = int(len(supervised) * split_ratio)
    split_index = min(max(split_index, 20), len(supervised) - 1)

    train_frame = supervised.iloc[:split_index]
    test_frame = supervised.iloc[split_index:]

    return LinearRegressionDataset(
        feature_columns=feature_columns,
        train_features=train_frame[feature_columns].to_numpy(dtype=np.float64),
        test_features=test_frame[feature_columns].to_numpy(dtype=np.float64),
        train_targets=train_frame["target_close"].to_numpy(dtype=np.float64),
        test_targets=test_frame["target_close"].to_numpy(dtype=np.float64),
        test_dates=[date.strftime("%Y-%m-%d") for date in test_frame.index],
        latest_features=latest_features,
    )


def prepare_lstm_dataset(history: pd.DataFrame, lookback: int = 60, split_ratio: float = 0.8) -> LSTMDataset:
    """Create normalized sliding windows for the sequence model."""
    if len(history) <= lookback + 30:
        raise ValueError(f"At least {lookback + 31} rows are needed to build LSTM sequences.")

    close_prices = history[["Close"]].astype(np.float32)
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_close = scaler.fit_transform(close_prices)

    sequences: list[np.ndarray] = []
    targets: list[float] = []
    test_dates: list[str] = []

    for index in range(lookback, len(scaled_close)):
        sequences.append(scaled_close[index - lookback : index])
        targets.append(float(scaled_close[index, 0]))
        test_dates.append(history.index[index].strftime("%Y-%m-%d"))

    sequence_array = np.array(sequences, dtype=np.float32)
    target_array = np.array(targets, dtype=np.float32)

    if len(sequence_array) < 30:
        raise ValueError("Not enough sequences were generated for the LSTM model.")

    split_index = int(len(sequence_array) * split_ratio)
    split_index = min(max(split_index, 20), len(sequence_array) - 1)

    return LSTMDataset(
        scaler=scaler,
        train_sequences=sequence_array[:split_index],
        test_sequences=sequence_array[split_index:],
        train_targets=target_array[:split_index],
        test_targets=target_array[split_index:],
        test_dates=test_dates[split_index:],
        latest_window=scaled_close[-lookback:].reshape(lookback, 1).astype(np.float32),
        latest_close=float(history["Close"].iloc[-1]),
    )


def build_forecast_dates(last_date: pd.Timestamp, periods: int) -> list[str]:
    """Return the next n market business dates."""
    future_dates = pd.bdate_range(start=last_date + BDay(1), periods=periods)
    return [date.strftime("%Y-%m-%d") for date in future_dates]


def serialize_candlestick_data(history: pd.DataFrame, points: int = 180) -> dict[str, list[Any]]:
    """Prepare compact chart payloads for Plotly candlesticks on the client."""
    frame = history.tail(points).copy()
    return {
        "dates": [date.strftime("%Y-%m-%d") for date in frame.index],
        "open": frame["Open"].round(4).tolist(),
        "high": frame["High"].round(4).tolist(),
        "low": frame["Low"].round(4).tolist(),
        "close": frame["Close"].round(4).tolist(),
        "volume": frame["Volume"].round(0).tolist(),
    }


def prepare_comparison_dataset(tickers: list[str], period: str = "2y") -> dict[str, Any]:
    """Fetch multiple tickers and normalize them to a common baseline for comparison."""
    normalized_tickers = parse_tickers(tickers)
    if len(normalized_tickers) < 2:
        raise ValueError("Comparison mode requires at least two tickers.")

    series: list[dict[str, Any]] = []
    for ticker in normalized_tickers:
        history = clean_stock_data(fetch_stock_history(ticker, period=period))
        closes = history["Close"].astype(float)
        normalized = (closes / closes.iloc[0]) * 100.0

        series.append(
            {
                "ticker": ticker,
                "dates": [date.strftime("%Y-%m-%d") for date in history.index],
                "close": closes.round(4).tolist(),
                "normalized_close": normalized.round(4).tolist(),
                "latest_close": round(float(closes.iloc[-1]), 4),
                "change_percent": round(float(((closes.iloc[-1] / closes.iloc[0]) - 1) * 100), 2),
            }
        )

    return {
        "period": period,
        "tickers": normalized_tickers,
        "series": series,
    }


def fetch_ticker_profile(ticker: str) -> dict[str, Any]:
    """Fetch lightweight company metadata for the dashboard header and cards."""
    normalized_ticker = normalize_ticker(ticker)
    client = yf.Ticker(normalized_ticker)

    profile: dict[str, Any] = {
        "ticker": normalized_ticker,
        "name": normalized_ticker,
        "currency": "USD",
        "exchange": "Unknown",
        "sector": "Unknown",
    }

    try:
        fast_info = getattr(client, "fast_info", {}) or {}
        profile["currency"] = fast_info.get("currency") or profile["currency"]
        profile["exchange"] = fast_info.get("exchange") or profile["exchange"]
    except Exception as exc:  # pragma: no cover - network/provider variability
        LOGGER.warning("Unable to fetch fast_info for %s: %s", normalized_ticker, exc)

    try:
        info = client.info or {}
        profile["name"] = info.get("shortName") or info.get("longName") or profile["name"]
        profile["currency"] = info.get("currency") or profile["currency"]
        profile["exchange"] = info.get("exchange") or profile["exchange"]
        profile["sector"] = info.get("sector") or profile["sector"]
    except Exception as exc:  # pragma: no cover - network/provider variability
        LOGGER.warning("Unable to fetch info for %s: %s", normalized_ticker, exc)

    return profile
