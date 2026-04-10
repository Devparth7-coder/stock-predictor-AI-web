from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, request, send_from_directory

from backend.data_loader import normalize_ticker, parse_tickers, prepare_comparison_dataset
from backend.model import StockPredictor
from backend.sentiment import get_stock_sentiment

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIR = PROJECT_ROOT / "frontend"
STATIC_DIR = PROJECT_ROOT / "static"
MODELS_DIR = PROJECT_ROOT / "models"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

LOGGER = logging.getLogger(__name__)
predictor = StockPredictor(MODELS_DIR)

app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="/static")


@app.after_request
def add_security_headers(response):
    """Apply a small set of production-friendly default headers."""
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "SAMEORIGIN"
    return response


@app.errorhandler(ValueError)
def handle_value_error(error: ValueError):
    LOGGER.warning("Validation error: %s", error)
    return jsonify({"error": str(error)}), 400


@app.errorhandler(Exception)
def handle_unexpected_error(error: Exception):
    LOGGER.exception("Unexpected server error: %s", error)
    return jsonify({"error": "An unexpected server error occurred. Please check the backend logs."}), 500


@app.get("/")
def dashboard():
    """Serve the single-page dashboard."""
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.get("/api/health")
def healthcheck():
    return jsonify(
        {
            "status": "ok",
            "service": "stock-price-predictor",
            "models_dir": str(MODELS_DIR),
        }
    )


@app.post("/api/predict")
def predict():
    """Train or load models and return a chart-ready prediction response."""
    payload: dict[str, Any] = request.get_json(silent=True) or {}
    ticker = normalize_ticker(payload.get("ticker", ""))
    period = str(payload.get("period", os.getenv("DEFAULT_HISTORY_PERIOD", "10y")))
    interval = str(payload.get("interval", "1d"))
    forecast_days = max(1, min(int(payload.get("forecast_days", 7)), 30))
    refresh = bool(payload.get("refresh", False))

    result = predictor.generate_report(
        ticker=ticker,
        period=period,
        interval=interval,
        forecast_days=forecast_days,
        refresh=refresh,
    )
    return jsonify(result)


@app.get("/api/compare")
def compare():
    """Compare multiple stocks on a common normalized price scale."""
    tickers = parse_tickers(request.args.get("tickers", ""))
    period = str(request.args.get("period", "2y"))
    result = prepare_comparison_dataset(tickers, period=period)
    return jsonify(result)


@app.get("/api/sentiment")
def sentiment():
    """Return standalone sentiment data for a single ticker."""
    ticker = normalize_ticker(request.args.get("ticker", ""))
    return jsonify(get_stock_sentiment(ticker))


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    debug = os.getenv("FLASK_DEBUG", "0") == "1"
    app.run(host="0.0.0.0", port=port, debug=debug)
