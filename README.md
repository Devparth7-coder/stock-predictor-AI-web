# MarketPulse AI: Stock Price Prediction Web App

MarketPulse AI is a production-ready stock prediction dashboard that combines a classical machine learning baseline with a deep learning time-series model.

## What This Project Includes

- Historical stock data loading with `yfinance`
- Data cleaning and missing value handling
- `MinMaxScaler` normalization for LSTM inputs
- 60-day sliding window sequence generation
- Linear Regression baseline model
- LSTM model for next-day and short-horizon forecasting
- Metrics: RMSE, MAE, and directional accuracy
- Saved model artifacts in `models/`
- Interactive dashboard with Plotly charts
- Candlestick chart and actual-vs-predicted chart
- Multiple stock comparison view
- News sentiment analysis powered by Yahoo Finance RSS + VADER
- Auto-refresh support for near real-time dashboard updates
- Render deployment files

## Project Structure

```text
stock predi/
├── backend/
│   ├── __init__.py
│   ├── app.py
│   ├── data_loader.py
│   ├── model.py
│   └── sentiment.py
├── frontend/
│   └── index.html
├── models/
├── static/
│   ├── app.js
│   └── styles.css
├── .env.example
├── .gitignore
├── Procfile
├── README.md
├── render.yaml
└── requirements.txt
```

## System Design

### Backend

- `backend/data_loader.py`
  - Fetches 5 to 10 years of stock data from Yahoo Finance
  - Cleans nulls and duplicate rows
  - Builds regression features and LSTM sequences
  - Prepares comparison datasets and candlestick payloads
- `backend/model.py`
  - Trains and caches the Linear Regression and LSTM models
  - Computes metrics
  - Generates next-day and multi-day forecasts
  - Persists artifacts to the `models/` directory
- `backend/sentiment.py`
  - Pulls finance headlines from Yahoo Finance RSS
  - Computes sentiment scores with VADER
- `backend/app.py`
  - Serves the web app
  - Exposes REST API endpoints for prediction, comparison, sentiment, and health checks

### Frontend

- `frontend/index.html`
  - Single-page dashboard shell
- `static/styles.css`
  - Modern responsive layout with glassmorphism panels and custom typography
- `static/app.js`
  - Fetches API data and renders Plotly charts
  - Supports auto-refresh and comparison mode

## API Endpoints

- `GET /api/health`
  - Backend health probe
- `POST /api/predict`
  - Train or load cached models and return predictions
- `GET /api/compare?tickers=AAPL,TSLA,MSFT&period=2y`
  - Compare multiple stocks on a normalized chart
- `GET /api/sentiment?ticker=AAPL`
  - Fetch headline sentiment for one ticker

## Step-By-Step Setup

### 1. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Start the Flask app

```bash
python -m backend.app
```

The dashboard will be available at:

```text
http://127.0.0.1:5000
```

### 4. Run a prediction

1. Enter a stock ticker such as `AAPL` or `TSLA`
2. Choose the historical window and forecast horizon
3. Click `Run forecast`
4. Review:
   - Latest close
   - Next-day LSTM prediction
   - Baseline Linear Regression prediction
   - RMSE and MAE
   - Forecast chart
   - Candlestick chart
   - News sentiment
   - Multi-stock comparison

## How The ML Pipeline Works

### Data preparation

1. Download daily OHLCV data from Yahoo Finance
2. Forward-fill and backward-fill missing numeric values
3. Engineer baseline regression features:
   - daily return
   - moving averages
   - rolling volatility
   - price range
   - volume change
4. Normalize `Close` prices using `MinMaxScaler`
5. Create 60-step sliding windows for the LSTM

### Training

1. Train a `LinearRegression` baseline on engineered tabular features
2. Train an LSTM model on 60-day `Close` sequences
3. Evaluate both models on the holdout set using RMSE and MAE
4. Save artifacts to `models/`

### Forecasting

1. Predict the next trading-day close
2. Compare the predicted close against the latest close to determine trend
3. Roll the LSTM forward recursively for multi-day forecasting

## Example JSON Request

```json
{
  "ticker": "AAPL",
  "period": "10y",
  "forecast_days": 7,
  "refresh": false
}
```

## Deployment

### Render

1. Push this project to GitHub
2. Create a new Render Web Service
3. Set the root directory to `stock predi`
4. Render will detect `render.yaml`
5. Deploy

### Gunicorn

Production entrypoint:

```bash
gunicorn backend.app:app
```

## Resume-Friendly Bonus Features Included

- Sentiment analysis from finance headlines
- Multiple stock comparison chart
- Auto-refresh for live dashboard updates
- Production deployment files for Render

## Suggested Next Upgrades

- Add JWT-based authentication with Flask-JWT-Extended
- Store prediction requests and user portfolios in PostgreSQL
- Schedule daily retraining jobs with APScheduler or Celery
- Add technical indicators such as RSI, MACD, and Bollinger Bands
- Export forecasts as CSV or PDF reports

## Screenshots

Add your own screenshots after running locally:

- `static/dashboard-overview.png`
- `static/prediction-chart.png`
- `static/comparison-chart.png`

## Notes

- The first request for a ticker will take longer because the models must be trained.
- Subsequent requests will reuse the saved artifacts in the `models/` directory until newer market data is available.
- LSTM predictions are probabilistic approximations and should not be used as financial advice.
