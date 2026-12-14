import re
import html
from datetime import datetime, timezone
from urllib.parse import quote_plus
from email.utils import parsedate_to_datetime
from typing import List, Dict
import feedparser
import requests


HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) PoliticalSentimentBot/1.0"
}

REGION_CONFIG = {
    "IN (English)": {"hl": "en-IN", "gl": "IN", "ceid": "IN:en", "label": "News (English)"},
    "IN (Hindi - हिंदी)": {"hl": "hi", "gl": "IN", "ceid": "IN:hi", "label": "News (Hindi)"},
    "IN (Marathi - मराठी)": {"hl": "mr", "gl": "IN", "ceid": "IN:mr", "label": "News (Marathi)"},
    "US (English)": {"hl": "en-US", "gl": "US", "ceid": "US:en", "label": "News (US)"},
}


def clean_text(raw: str) -> str:
    if not raw:
        return ""
    text = html.unescape(raw)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"http\S+|www\.\S+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def parse_timestamp(entry) -> str:
    if getattr(entry, "published", None):
        try:
            dt = parsedate_to_datetime(entry.published)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc).isoformat()
        except Exception:
            pass
    if getattr(entry, "updated", None):
        try:
            dt = datetime.fromisoformat(entry.updated.replace("Z", "+00:00"))
            return dt.astimezone(timezone.utc).isoformat()
        except Exception:
            pass
    return datetime.now(timezone.utc).isoformat()


def fetch_google_news_rss(topic: str, region: str = "IN (English)", max_items: int = 35) -> List[Dict]:
    """Fetches real-time political news headlines via Google News RSS across English, Hindi, and Marathi."""
    cfg = REGION_CONFIG.get(region)
    if not cfg:
        cfg = REGION_CONFIG["IN (English)"] if region == "IN" else REGION_CONFIG["US (English)"]

    encoded = quote_plus(topic)
    url = f"https://news.google.com/rss/search?q={encoded}&hl={cfg['hl']}&gl={cfg['gl']}&ceid={cfg['ceid']}"

    records = []
    try:
        resp = requests.get(url, headers=HEADERS, timeout=12)
        feed = feedparser.parse(resp.content)
        for entry in feed.entries[:max_items]:
            title = clean_text(getattr(entry, "title", ""))
            summary = clean_text(getattr(entry, "summary", ""))
            link = getattr(entry, "link", "")
            source_obj = getattr(entry, "source", None)
            source_name = source_obj.get("title", "Google News") if isinstance(source_obj, dict) else "Google News"

            combined = f"{title}. {summary}" if summary and summary.lower() not in title.lower() else title
            if not title or not link:
                continue

            records.append(
                {
                    "topic": topic.strip(),
                    "source_type": cfg["label"],
                    "source_name": source_name,
                    "title": title,
                    "text_clean": combined,
                    "url": link,
                    "published_at": parse_timestamp(entry),
                    "collected_at": datetime.now(timezone.utc).isoformat(),
                }
            )
    except Exception:
        pass
    return records


def fetch_reddit_rss(topic: str, max_items: int = 35) -> List[Dict]:
    """Fetches real-time public Reddit posts via Reddit public search RSS (no API key needed)."""
    encoded = quote_plus(topic)
    url = f"https://www.reddit.com/search.rss?q={encoded}&sort=new&limit={max_items}"

    records = []
    try:
        resp = requests.get(url, headers=HEADERS, timeout=12)
        feed = feedparser.parse(resp.content)
        for entry in feed.entries[:max_items]:
            title = clean_text(getattr(entry, "title", ""))
            summary = clean_text(getattr(entry, "summary", ""))
            link = getattr(entry, "link", "")
            subreddit = "Reddit"
            if "/r/" in link:
                parts = link.split("/r/")
                if len(parts) > 1:
                    subreddit = "r/" + parts[1].split("/")[0]

            combined = f"{title}. {summary[:280]}" if summary else title
            if not title or not link:
                continue

            records.append(
                {
                    "topic": topic.strip(),
                    "source_type": "Social Media (Reddit)",
                    "source_name": subreddit,
                    "title": title,
                    "text_clean": combined,
                    "url": link,
                    "published_at": parse_timestamp(entry),
                    "collected_at": datetime.now(timezone.utc).isoformat(),
                }
            )
    except Exception:
        pass
    return records


def collect_live_data(topic: str, region: str = "IN (English)", max_per_source: int = 35) -> List[Dict]:
    news = fetch_google_news_rss(topic=topic, region=region, max_items=max_per_source)
    social = fetch_reddit_rss(topic=topic, max_items=max_per_source)
    return news + social
