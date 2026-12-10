"""L3 技術指標與進場型態。"""

import pandas as pd


def add_indicators(ohlcv: pd.DataFrame, params: dict) -> pd.DataFrame:
    """加上 ma_short, ma_long, atr, rsi, volume_ma, prior_high 欄位。"""
    raise NotImplementedError("T04")


def trend_ok(df: pd.DataFrame, params: dict) -> pd.Series:
    """收盤 > MA60、MA20 > MA60、MA60 斜率 > 0。"""
    raise NotImplementedError("T04")


def pullback_setup(df: pd.DataFrame, params: dict) -> pd.Series:
    """RSI 曾跌破門檻、觸及 MA20 ± ATR，且今日收盤 > 昨日最高。"""
    raise NotImplementedError("T04")


def breakout_setup(df: pd.DataFrame, params: dict) -> pd.Series:
    """收盤創 N 日新高且量能放大。"""
    raise NotImplementedError("T04")
