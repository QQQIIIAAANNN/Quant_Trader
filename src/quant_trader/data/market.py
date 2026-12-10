"""日 K 行情（台股、美股、指數、匯率皆用 yfinance 代號）。"""

from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import yfinance as yf

from quant_trader.data.store import cached

COLUMNS = ["open", "high", "low", "close", "volume"]
PRICE_COLUMNS = ["open", "high", "low", "close"]

# 單日漲跌超過此幅度，且比例接近整數倍時，視為資料源漏調的拆股／合股
SPLIT_GAP = 0.4
SPLIT_TOLERANCE = 0.05


def fetch_ohlcv(ticker: str, start: date, end: date) -> pd.DataFrame:
    """還原權值日 K（含 end 當日）。

    回傳：DatetimeIndex（無時區），欄位 open, high, low, close, volume。
    """
    raw = yf.Ticker(ticker).history(start=start, end=end + timedelta(days=1), auto_adjust=True)
    if raw.empty:
        raise ValueError(f"查無行情：{ticker}")
    return normalize_ohlcv(raw)


def normalize_ohlcv(raw: pd.DataFrame) -> pd.DataFrame:
    frame = raw.rename(columns=str.lower)[COLUMNS].astype(float)
    index = pd.DatetimeIndex(raw.index)
    if index.tz is not None:
        index = index.tz_localize(None)
    frame.index = index.normalize().rename("date")
    return frame[~frame.index.duplicated(keep="last")].sort_index()


def repair_invalid_prices(ohlcv: pd.DataFrame) -> pd.DataFrame:
    """開、高、低價非正數時以收盤價代替，並讓高低價包住開收盤。

    例：Yahoo 的 0050.TW 在 2010～2017 年間有開盤價為 0 的日子。
    """
    frame = ohlcv[ohlcv["close"] > 0].copy()
    for column in ("open", "high", "low"):
        frame[column] = frame[column].where(frame[column] > 0, frame["close"])
    frame["high"] = frame[["open", "high", "close"]].max(axis=1)
    frame["low"] = frame[["open", "low", "close"]].min(axis=1)
    return frame


def clean_ohlcv(ohlcv: pd.DataFrame) -> pd.DataFrame:
    return repair_split_gaps(repair_invalid_prices(ohlcv))


def repair_split_gaps(ohlcv: pd.DataFrame) -> pd.DataFrame:
    """把漏調拆股造成的跳空之前的價格按倍數還原。

    例：Yahoo 的 0050.TW 在 2014 年以前未套用 2025 年 1 拆 4，2014-01-02 出現 -75% 跳空。
    """
    frame = ohlcv.copy()
    ratios = frame["close"] / frame["close"].shift(1)
    for day, ratio in ratios[(ratios < 1 - SPLIT_GAP) | (ratios > 1 / (1 - SPLIT_GAP))].items():
        factor = 1 / ratio if ratio < 1 else ratio
        multiple = round(factor)
        if multiple < 2 or abs(factor - multiple) / multiple > SPLIT_TOLERANCE:
            continue
        before = frame.index < day
        scale = 1 / multiple if ratio < 1 else multiple
        frame.loc[before, PRICE_COLUMNS] *= scale
        frame.loc[before, "volume"] /= scale
    return frame


def fetch_many(tickers: list[str], start: date, end: date, cache_dir: Path | None) -> dict[str, pd.DataFrame]:
    """批次抓取，經由 store.cached 快取原始資料，讀出時清理異常價格與漏調的拆股。"""
    return {
        ticker: clean_ohlcv(
            cached(f"ohlcv_{ticker}_{start}_{end}", lambda t=ticker: fetch_ohlcv(t, start, end), cache_dir)
        )
        for ticker in dict.fromkeys(tickers)
    }
