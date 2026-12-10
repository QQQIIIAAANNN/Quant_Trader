"""新聞：Google 新聞 RSS（免金鑰；依其條款限個人、非商業用途）。

RSS 只提供近期新聞，無法回補歷史；每日收集並存檔，累積後才能回測。
"""

import time
import xml.etree.ElementTree as ElementTree
from datetime import date, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from quant_trader.config import market_of
from quant_trader.models import Market, NewsItem

GOOGLE_NEWS_RSS = "https://news.google.com/rss/search"
EDITIONS = {
    Market.TW: {"hl": "zh-TW", "gl": "TW", "ceid": "TW:zh-Hant"},
    Market.US: {"hl": "en-US", "gl": "US", "ceid": "US:en"},
}
TAIPEI = ZoneInfo("Asia/Taipei")
RETRIES = 3  # Google 偶爾回 503
NEWS_COLUMNS = ["ticker", "published_at", "title", "source", "url"]


def news_query(ticker: str, universe: dict) -> str:
    """設定檔 news_queries 有指定就用，否則用去掉市場後綴的代號。"""
    return universe.get("news_queries", {}).get(ticker, ticker.split(".")[0])


def fetch_news(ticker: str, query: str, days: int = 7) -> list[NewsItem]:
    params = {"q": f"{query} when:{days}d", **EDITIONS[market_of(ticker)]}
    for attempt in range(RETRIES):
        response = requests.get(GOOGLE_NEWS_RSS, params=params, timeout=30)
        if response.status_code < 500 or attempt == RETRIES - 1:
            break
        time.sleep(2 * (attempt + 1))
    response.raise_for_status()
    return parse_rss(response.text, ticker)


def parse_rss(xml_text: str, ticker: str) -> list[NewsItem]:
    """時間戳統一轉成台北時間。"""
    root = ElementTree.fromstring(xml_text)
    items = []
    for node in root.iter("item"):
        published = node.findtext("pubDate")
        if not published:
            continue
        source = (node.findtext("source") or "").strip()
        items.append(
            NewsItem(
                ticker=ticker,
                published_at=parsedate_to_datetime(published).astimezone(TAIPEI),
                title=_strip_source(node.findtext("title") or "", source),
                source=source,
                url=(node.findtext("link") or "").strip(),
            )
        )
    return items


def _strip_source(title: str, source: str) -> str:
    """Google 會在標題後加上「 - 來源」。"""
    title = title.strip()
    suffix = f" - {source}"
    return title.removesuffix(suffix) if source else title


def save_news(items: list[NewsItem], news_dir: Path, day: date) -> Path:
    """存進 news_dir/<day>.csv；同一天重複執行時與既有內容合併（以 ticker + 網址去重）。"""
    news_dir.mkdir(parents=True, exist_ok=True)
    path = news_dir / f"{day}.csv"
    frame = pd.DataFrame([vars(item) for item in items], columns=NEWS_COLUMNS)
    if path.exists():
        frame = pd.concat([pd.read_csv(path), frame]).drop_duplicates(subset=["ticker", "url"], keep="first")
    frame.to_csv(path, index=False)
    return path


def load_news(news_dir: Path) -> list[NewsItem]:
    """讀取全部收集紀錄，以網址去重。"""
    if not news_dir.exists():
        return []
    frames = [pd.read_csv(path) for path in sorted(news_dir.glob("*.csv"))]
    frames = [f for f in frames if not f.empty]
    if not frames:
        return []
    table = pd.concat(frames).drop_duplicates(subset=["ticker", "url"], keep="first")
    return [
        NewsItem(
            ticker=row.ticker,
            published_at=datetime.fromisoformat(row.published_at),
            title=row.title,
            source="" if pd.isna(row.source) else row.source,
            url=row.url,
        )
        for row in table.itertuples()
    ]
