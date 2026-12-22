"""K 線型態。只看當日與前一日，回傳布林序列。"""

import pandas as pd

from quant_trader.signals.prices import PRICE_TOLERANCE, above


def bullish_candle(df: pd.DataFrame, params: dict) -> pd.Series:
    """多方型態：吞噬、錘子、長紅（需 atr 欄）。"""
    return bullish_engulfing(df) | hammer(df, params["shadow_ratio"]) | long_body(df, params["long_body_atr"], up=True)


def bearish_candle(df: pd.DataFrame, params: dict) -> pd.Series:
    """空方型態：吞噬、流星、長黑（需 atr 欄）。"""
    return (
        bearish_engulfing(df)
        | shooting_star(df, params["shadow_ratio"])
        | long_body(df, params["long_body_atr"], up=False)
    )


def bullish_engulfing(df: pd.DataFrame) -> pd.Series:
    """昨黑今紅，今日實體包住昨日實體。"""
    prev_open, prev_close = df["open"].shift(1), df["close"].shift(1)
    return above(prev_open, prev_close) & above(df["close"], df["open"]) & ~above(df["open"], prev_close) & ~above(prev_open, df["close"])


def bearish_engulfing(df: pd.DataFrame) -> pd.Series:
    """昨紅今黑，今日實體包住昨日實體。"""
    prev_open, prev_close = df["open"].shift(1), df["close"].shift(1)
    return above(prev_close, prev_open) & above(df["open"], df["close"]) & ~above(prev_close, df["open"]) & ~above(df["close"], prev_open)


def hammer(df: pd.DataFrame, shadow_ratio: float) -> pd.Series:
    """下影線 ≥ ratio × 實體，上影線不超過實體。"""
    body, upper, lower = _parts(df)
    return (body > 0) & (lower >= shadow_ratio * body) & (upper <= body)


def shooting_star(df: pd.DataFrame, shadow_ratio: float) -> pd.Series:
    """上影線 ≥ ratio × 實體，下影線不超過實體。"""
    body, upper, lower = _parts(df)
    return (body > 0) & (upper >= shadow_ratio * body) & (lower <= body)


def long_body(df: pd.DataFrame, atr_multiple: float, up: bool) -> pd.Series:
    """長紅（up）或長黑：實體 ≥ atr_multiple × ATR。"""
    move = df["close"] - df["open"] if up else df["open"] - df["close"]
    return move >= atr_multiple * df["atr"]


def _parts(df: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
    """(實體, 上影線, 下影線)；小於容許誤差的部分視為 0（十字線不因下載誤差變成小實體）。"""
    top = df[["open", "close"]].max(axis=1)
    bottom = df[["open", "close"]].min(axis=1)
    noise = PRICE_TOLERANCE * df["close"]
    return tuple(part.where(part > noise, 0.0) for part in (top - bottom, df["high"] - top, bottom - df["low"]))
