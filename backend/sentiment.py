from __future__ import annotations

import logging
from datetime import datetime, timezone
from statistics import fmean
from typing import Any

import feedparser
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

LOGGER = logging.getLogger(__name__)
SENTIMENT_ANALYZER = SentimentIntensityAnalyzer()


def _label_from_score(score: float) -> str:
    if score >= 0.2:
        return "Bullish"
    if score >= 0.05:
        return "Slightly Bullish"
    if score <= -0.2:
        return "Bearish"
    if score <= -0.05:
        return "Slightly Bearish"
    return "Neutral"


def _parse_published(entry: dict[str, Any]) -> str | None:
    published_struct = entry.get("published_parsed")
    if not published_struct:
        return None

    try:
        published = datetime(*published_struct[:6], tzinfo=timezone.utc)
        return published.isoformat()
    except Exception:  # pragma: no cover - defensive formatting guard
        return None


def get_stock_sentiment(ticker: str, limit: int = 8) -> dict[str, Any]:
    """Fetch Yahoo Finance RSS headlines and compute a lightweight sentiment score."""
    feed_url = f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={ticker}&region=US&lang=en-US"
    LOGGER.info("Fetching news sentiment for %s", ticker)

    try:
        feed = feedparser.parse(feed_url)
    except Exception as exc:  # pragma: no cover - network/provider variability
        LOGGER.warning("Unable to fetch sentiment feed for %s: %s", ticker, exc)
        return {
            "score": 0.0,
            "label": "Unavailable",
            "articles": [],
            "source": "Yahoo Finance RSS",
        }

    articles: list[dict[str, Any]] = []
    for entry in feed.entries[:limit]:
        title = entry.get("title", "").strip()
        summary = entry.get("summary", "").strip()
        combined_text = f"{title}. {summary}".strip(". ")
        score = SENTIMENT_ANALYZER.polarity_scores(combined_text).get("compound", 0.0)

        articles.append(
            {
                "title": title or "Untitled article",
                "link": entry.get("link") or "#",
                "published": _parse_published(entry),
                "score": round(float(score), 4),
                "sentiment": _label_from_score(float(score)),
            }
        )

    if not articles:
        return {
            "score": 0.0,
            "label": "Neutral",
            "articles": [],
            "source": "Yahoo Finance RSS",
        }

    average_score = float(fmean(article["score"] for article in articles))
    return {
        "score": round(average_score, 4),
        "label": _label_from_score(average_score),
        "articles": articles,
        "source": "Yahoo Finance RSS",
    }
