"""日 K 行情（台股、美股、指數、匯率皆用 yfinance 代號）。"""

from datetime import date

import pandas as pd


def fetch_ohlcv(ticker: str, start: date, end: date) -> pd.DataFrame:
    """還原權值日 K。

    回傳：DatetimeIndex，欄位 open, high, low, close, volume。
    """
    raise NotImplementedError("T02")


def fetch_many(tickers: list[str], start: date, end: date) -> dict[str, pd.DataFrame]:
    """批次抓取，經由 store.cached 快取。"""
    raise NotImplementedError("T02")
