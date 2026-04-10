const state = {
  autoRefreshHandle: null,
  currentRequest: null,
};

const elements = {
  predictionForm: document.getElementById("prediction-form"),
  comparisonForm: document.getElementById("comparison-form"),
  retrainButton: document.getElementById("retrain-button"),
  healthIndicator: document.getElementById("health-indicator"),
  requestStatus: document.getElementById("request-status"),
  tickerInput: document.getElementById("ticker-input"),
  periodSelect: document.getElementById("period-select"),
  forecastSelect: document.getElementById("forecast-select"),
  autoRefreshToggle: document.getElementById("auto-refresh-toggle"),
  comparisonInput: document.getElementById("comparison-input"),
  comparisonPeriod: document.getElementById("comparison-period"),
  latestClose: document.getElementById("latest-close"),
  marketDate: document.getElementById("market-date"),
  nextDayPrediction: document.getElementById("next-day-prediction"),
  baselinePrediction: document.getElementById("baseline-prediction"),
  predictedMove: document.getElementById("predicted-move"),
  trendBadge: document.getElementById("trend-badge"),
  sentimentLabel: document.getElementById("sentiment-label"),
  sentimentScore: document.getElementById("sentiment-score"),
  sentimentSource: document.getElementById("sentiment-source"),
  sentimentFeed: document.getElementById("sentiment-feed"),
  tickerTitle: document.getElementById("ticker-title"),
  artifactOutput: document.getElementById("artifact-output"),
  linearMetrics: document.getElementById("linear-metrics"),
  lstmMetrics: document.getElementById("lstm-metrics"),
  comparisonSummary: document.getElementById("comparison-summary"),
};

const plotLayout = {
  paper_bgcolor: "rgba(0,0,0,0)",
  plot_bgcolor: "rgba(0,0,0,0)",
  font: {
    family: "IBM Plex Sans, sans-serif",
    color: "#d7e8f1",
  },
  margin: { l: 48, r: 24, t: 24, b: 42 },
  xaxis: {
    gridcolor: "rgba(255,255,255,0.08)",
    zerolinecolor: "rgba(255,255,255,0.08)",
  },
  yaxis: {
    gridcolor: "rgba(255,255,255,0.08)",
    zerolinecolor: "rgba(255,255,255,0.08)",
  },
  legend: {
    orientation: "h",
    y: 1.12,
  },
};

function formatCurrency(value, currency = "USD") {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return "--";
  }

  try {
    return new Intl.NumberFormat("en-US", {
      style: "currency",
      currency,
      maximumFractionDigits: 2,
    }).format(Number(value));
  } catch (error) {
    return `$${Number(value).toFixed(2)}`;
  }
}

function formatPercent(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return "--";
  }

  return `${Number(value).toFixed(2)}%`;
}

function formatDate(value) {
  if (!value) {
    return "Unknown date";
  }

  const plainDateMatch = /^\d{4}-\d{2}-\d{2}$/.test(value);
  const parsedDate = plainDateMatch
    ? new Date(`${value}T00:00:00`)
    : new Date(value);

  return parsedDate.toLocaleString("en-US", {
    year: "numeric",
    month: "short",
    day: "numeric",
  });
}

function setRequestStatus(message, isError = false) {
  elements.requestStatus.textContent = message;
  elements.requestStatus.style.color = isError ? "#ff7d7d" : "#ebf7ff";
}

async function fetchJson(url, options = {}) {
  const response = await fetch(url, options);
  const payload = await response.json();

  if (!response.ok) {
    throw new Error(payload.error || "Request failed.");
  }

  return payload;
}

function renderMetricBlock(target, metrics) {
  target.innerHTML = `
    <dt>RMSE</dt><dd>${metrics.rmse.toFixed(4)}</dd>
    <dt>MAE</dt><dd>${metrics.mae.toFixed(4)}</dd>
    <dt>Directional accuracy</dt><dd>${metrics.directional_accuracy.toFixed(2)}%</dd>
  `;
}

function updateTrendBadge(trend, movePercent) {
  const normalizedTrend = (trend || "Flat").toLowerCase();
  elements.trendBadge.className = "badge neutral";
  if (normalizedTrend === "up") {
    elements.trendBadge.className = "badge positive";
  } else if (normalizedTrend === "down") {
    elements.trendBadge.className = "badge negative";
  }

  elements.trendBadge.textContent = `${trend} | ${formatPercent(movePercent)}`;
}

function renderPredictionChart(predictionChart) {
  const traces = [
    {
      x: predictionChart.lstm.dates,
      y: predictionChart.lstm.actual,
      type: "scatter",
      mode: "lines",
      name: "Actual close",
      line: { color: "#d9f4ff", width: 2.5 },
    },
    {
      x: predictionChart.lstm.dates,
      y: predictionChart.lstm.predicted,
      type: "scatter",
      mode: "lines",
      name: "LSTM prediction",
      line: { color: "#40d6c8", width: 2.5 },
    },
    {
      x: predictionChart.linear_regression.dates,
      y: predictionChart.linear_regression.predicted,
      type: "scatter",
      mode: "lines",
      name: "Linear baseline",
      line: { color: "#ffbb55", width: 2, dash: "dot" },
    },
  ];

  Plotly.newPlot(
    "prediction-chart",
    traces,
    {
      ...plotLayout,
      yaxis: { ...plotLayout.yaxis, title: "Price" },
    },
    { responsive: true, displayModeBar: false }
  );
}

function renderCandlestickChart(candlestickChart) {
  const data = [
    {
      x: candlestickChart.dates,
      close: candlestickChart.close,
      high: candlestickChart.high,
      low: candlestickChart.low,
      open: candlestickChart.open,
      type: "candlestick",
      increasing: { line: { color: "#6ae48d" } },
      decreasing: { line: { color: "#ff7d7d" } },
      name: "OHLC",
    },
  ];

  Plotly.newPlot(
    "candlestick-chart",
    data,
    {
      ...plotLayout,
      xaxis: { ...plotLayout.xaxis, rangeslider: { visible: false } },
      yaxis: { ...plotLayout.yaxis, title: "Price" },
    },
    { responsive: true, displayModeBar: false }
  );
}

function renderForecastChart(forecastChart) {
  const data = [
    {
      x: forecastChart.dates,
      y: forecastChart.predicted_close,
      type: "scatter",
      mode: "lines+markers",
      name: "Forecast close",
      line: { color: "#ff7f66", width: 3 },
      marker: { color: "#ffbb55", size: 8 },
    },
  ];

  Plotly.newPlot(
    "forecast-chart",
    data,
    {
      ...plotLayout,
      yaxis: { ...plotLayout.yaxis, title: "Predicted price" },
    },
    { responsive: true, displayModeBar: false }
  );
}

function renderComparisonChart(comparisonPayload) {
  const traces = comparisonPayload.series.map((entry) => ({
    x: entry.dates,
    y: entry.normalized_close,
    type: "scatter",
    mode: "lines",
    name: entry.ticker,
    line: { width: 2.5 },
  }));

  Plotly.newPlot(
    "comparison-chart",
    traces,
    {
      ...plotLayout,
      yaxis: { ...plotLayout.yaxis, title: "Normalized price (base=100)" },
    },
    { responsive: true, displayModeBar: false }
  );

  elements.comparisonSummary.innerHTML = comparisonPayload.series
    .map(
      (entry) => `
        <div class="comparison-pill">
          <strong>${entry.ticker}</strong>
          <span>${formatCurrency(entry.latest_close)} | ${formatPercent(entry.change_percent)}</span>
        </div>
      `
    )
    .join("");
}

function renderSentiment(sentimentPayload) {
  elements.sentimentLabel.textContent = sentimentPayload.label;
  elements.sentimentScore.textContent = `Sentiment score: ${Number(sentimentPayload.score).toFixed(4)}`;
  elements.sentimentSource.textContent = sentimentPayload.source || "Yahoo Finance RSS";

  if (!sentimentPayload.articles.length) {
    elements.sentimentFeed.innerHTML = `<li>No recent finance headlines were available for this ticker.</li>`;
    return;
  }

  elements.sentimentFeed.innerHTML = sentimentPayload.articles
    .map(
      (article) => `
        <li>
          <a href="${article.link}" target="_blank" rel="noreferrer">${article.title}</a>
          <div class="news-meta">
            <span>${article.sentiment} (${article.score.toFixed(4)})</span>
            <span>${formatDate(article.published)}</span>
          </div>
        </li>
      `
    )
    .join("");
}

function renderArtifacts(responsePayload) {
  elements.artifactOutput.textContent = JSON.stringify(
    {
      ticker: responsePayload.ticker,
      profile: responsePayload.profile,
      latest_market_date: responsePayload.latest_market_date,
      saved_paths: responsePayload.model_artifacts,
    },
    null,
    2
  );
}

function renderPrediction(responsePayload) {
  const currency = responsePayload.profile.currency || "USD";
  elements.tickerTitle.textContent = `${responsePayload.profile.name} (${responsePayload.ticker})`;
  elements.latestClose.textContent = formatCurrency(responsePayload.latest_close, currency);
  elements.marketDate.textContent = `Latest session: ${formatDate(responsePayload.latest_market_date)}`;
  elements.nextDayPrediction.textContent = formatCurrency(responsePayload.next_day_prediction, currency);
  elements.baselinePrediction.textContent = `Baseline: ${formatCurrency(responsePayload.baseline_prediction, currency)}`;
  elements.predictedMove.textContent = `${formatCurrency(responsePayload.predicted_move.absolute, currency)} | ${formatPercent(responsePayload.predicted_move.percent)}`;

  updateTrendBadge(responsePayload.trend, responsePayload.predicted_move.percent);
  renderMetricBlock(elements.linearMetrics, responsePayload.metrics.linear_regression);
  renderMetricBlock(elements.lstmMetrics, responsePayload.metrics.lstm);
  renderSentiment(responsePayload.sentiment);
  renderArtifacts(responsePayload);
  renderPredictionChart(responsePayload.charts.prediction);
  renderCandlestickChart(responsePayload.charts.candlestick);
  renderForecastChart(responsePayload.charts.forecast);
}

async function loadPrediction(refresh = false) {
  const ticker = elements.tickerInput.value.trim().toUpperCase();
  const payload = {
    ticker,
    period: elements.periodSelect.value,
    forecast_days: Number(elements.forecastSelect.value),
    refresh,
  };

  setRequestStatus(refresh ? "Retraining model..." : `Fetching ${ticker} market data...`);
  elements.retrainButton.disabled = true;

  try {
    const response = await fetchJson("/api/predict", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify(payload),
    });

    renderPrediction(response);
    setRequestStatus(`Last updated for ${response.ticker}`);
    state.currentRequest = payload;
  } catch (error) {
    setRequestStatus(error.message, true);
  } finally {
    elements.retrainButton.disabled = false;
  }
}

async function loadComparison() {
  const tickers = elements.comparisonInput.value.trim();
  const period = elements.comparisonPeriod.value;

  try {
    const response = await fetchJson(
      `/api/compare?tickers=${encodeURIComponent(tickers)}&period=${encodeURIComponent(period)}`
    );
    renderComparisonChart(response);
  } catch (error) {
    elements.comparisonSummary.innerHTML = `<div class="comparison-pill">${error.message}</div>`;
  }
}

async function checkHealth() {
  try {
    const response = await fetchJson("/api/health");
    elements.healthIndicator.textContent = response.status.toUpperCase();
    elements.healthIndicator.style.color = "#6ae48d";
  } catch (error) {
    elements.healthIndicator.textContent = "UNREACHABLE";
    elements.healthIndicator.style.color = "#ff7d7d";
  }
}

function configureAutoRefresh() {
  if (state.autoRefreshHandle) {
    clearInterval(state.autoRefreshHandle);
    state.autoRefreshHandle = null;
  }

  if (!elements.autoRefreshToggle.checked) {
    return;
  }

  state.autoRefreshHandle = setInterval(() => {
    loadPrediction(false);
  }, 60000);
}

elements.predictionForm.addEventListener("submit", (event) => {
  event.preventDefault();
  loadPrediction(false);
});

elements.retrainButton.addEventListener("click", () => {
  loadPrediction(true);
});

elements.comparisonForm.addEventListener("submit", (event) => {
  event.preventDefault();
  loadComparison();
});

elements.autoRefreshToggle.addEventListener("change", configureAutoRefresh);

window.addEventListener("DOMContentLoaded", async () => {
  await checkHealth();
  await loadPrediction(false);
  await loadComparison();
  configureAutoRefresh();
});
