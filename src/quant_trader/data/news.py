"""新聞與公告：公開資訊觀測站、SEC 8-K、RSS。"""

from datetime import date

from quant_trader.models import NewsItem


def fetch_news(ticker: str, start: date, end: date) -> list[NewsItem]:
    """時間戳統一轉成台北時間。"""
    raise NotImplementedError("T15")
